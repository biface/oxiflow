//! # Module `solver::vtk`
//!
//! Writes a state to the XML files of VTK, read by ParaView and VisIt
//! ([DT-027](https://github.com/biface/oxiflow/issues/75)): the body of
//! [`SimulationResult::write_vtk`](crate::solver::SimulationResult::write_vtk)
//! and of
//! [`SimulationResult::write_vtk_fields`](crate::solver::SimulationResult::write_vtk_fields),
//! where the choices of layout are explained.
//!
//! Both build [`Dataset`]s, whatever the state comes from, then write them:
//! nothing is written when a field is refused.
//!
//! The files are UTF-8 XML. Data arrays use the inline `binary` format, so
//! that every `f64` is stored bit for bit, NaN and infinities included
//! ([#191](https://github.com/biface/oxiflow/issues/191)).

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nalgebra::DMatrix;

use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::discretization::{Discretization, FieldSupport};
use crate::mesh::{Mesh, SPACING_TOLERANCE};
use crate::model::{FieldDefinition, FieldRank};
use crate::solver::scenario::Domain;

/// Writes `last_state`, the final state of a run, on the nodes of `mesh`.
/// See [`SimulationResult::write_vtk`](crate::solver::SimulationResult::write_vtk)
/// for the arrays and the errors.
pub(super) fn write_nodal_state(
    last_state: Option<&ContextValue>,
    mesh: &dyn Mesh,
    path: &Path,
) -> Result<(), OxiflowError> {
    let state = last_state.ok_or_else(|| refusal("the result has no saved state"))?;
    let mut dataset = Dataset::of_mesh(mesh)?;
    dataset.point_data = nodal_arrays(state, mesh.n_dof())?;
    write_file(path, |w| dataset.write(w))
}

/// Writes `last_state`, the final state of a run of `domain`, each field on its
/// support, and returns the file to open. See
/// [`SimulationResult::write_vtk_fields`](crate::solver::SimulationResult::write_vtk_fields)
/// for the layout and the errors.
pub(super) fn write_domain_state(
    last_state: Option<&ContextValue>,
    domain: &Domain,
    path: &Path,
) -> Result<PathBuf, OxiflowError> {
    let state = last_state.ok_or_else(|| refusal("the result has no saved state"))?;
    let datasets = domain_datasets(state, domain)?;
    for dataset in &datasets {
        dataset.check_names()?;
    }

    let base = match path.extension() {
        Some(e) if e == "vtu" || e == "vtm" => path.with_extension(""),
        _ => path.to_path_buf(),
    };
    let Some(stem) = base.file_name().and_then(|name| name.to_str()) else {
        return Err(refusal(format!(
            "'{}' does not end with a file name in UTF-8",
            path.display()
        )));
    };

    let with = |extension: &str| base.with_file_name(format!("{stem}{extension}"));

    if let [dataset] = datasets.as_slice() {
        let file = with(".vtu");
        write_file(&file, |w| dataset.write(w))?;
        return Ok(file);
    }
    std::fs::create_dir_all(&base).map_err(io_failure)?;
    let block = |k: usize| format!("{stem}_{k}.vtu");
    for (k, dataset) in datasets.iter().enumerate() {
        write_file(&base.join(block(k)), |w| dataset.write(w))?;
    }
    // The index last: it never names a block that is not written.
    let file = with(".vtm");
    write_file(&file, |w| {
        writeln!(w, r#"<?xml version="1.0" encoding="UTF-8"?>"#)?;
        writeln!(
            w,
            r#"<VTKFile type="vtkMultiBlockDataSet" version="1.0" byte_order="LittleEndian" header_type="UInt64">"#
        )?;
        writeln!(w, "  <vtkMultiBlockDataSet>")?;
        for (k, dataset) in datasets.iter().enumerate() {
            let (name, block) = (escaped(&dataset.name), block(k));
            let block = escaped(&format!("{stem}/{block}"));
            writeln!(
                w,
                r#"    <DataSet index="{k}" name="{name}" file="{block}"/>"#
            )?;
        }
        writeln!(w, "  </vtkMultiBlockDataSet>")?;
        writeln!(w, "</VTKFile>")
    })?;
    Ok(file)
}

/// The datasets that hold `state`: the mesh of `domain` with the fields on its
/// nodes and at the centres of its cells, if there are any, then one dataset
/// per field placed elsewhere.
fn domain_datasets<'a>(
    state: &'a ContextValue,
    domain: &Domain,
) -> Result<Vec<Dataset<'a>>, OxiflowError> {
    let mesh = &domain.mesh;
    let definitions = domain.model.fields();
    if definitions.is_empty() {
        let mut dataset = Dataset::of_mesh(mesh.as_ref())?;
        dataset.point_data = nodal_arrays(state, mesh.n_dof())?;
        return Ok(vec![dataset]);
    }
    let values = match state {
        ContextValue::Fields(values) => values.as_slice(),
        field => std::slice::from_ref(field),
    };
    if values.len() != definitions.len() {
        return Err(refusal(format!(
            "the state holds {} field(s), the model of domain '{}' defines {}",
            values.len(),
            domain.id,
            definitions.len()
        )));
    }

    let supports = domain.supports();
    let tolerance = SPACING_TOLERANCE * mesh.characteristic_length();
    let (mut nodes, mut centres) = (None, None);
    let (mut on_nodes, mut on_cells, mut elsewhere) = (vec![], vec![], vec![]);
    for (definition, value) in definitions.iter().zip(values) {
        let support = supports.of(&definition.name);
        let arrays = field_arrays(definition, value, &support)?;
        if matches!(&support, FieldSupport::Mesh(own) if Arc::ptr_eq(own, mesh)) {
            on_nodes.extend(arrays);
            continue;
        }
        let positions = positions(&support).map_err(|_| {
            refusal(format!(
                "the unknowns of field '{}' have no position: there is no point to write it at",
                definition.name
            ))
        })?;
        let nodes = nodes.get_or_insert_with(|| node_positions(mesh.as_ref()));
        if same_points(&positions, nodes, tolerance) {
            on_nodes.extend(arrays);
            continue;
        }
        let centres = centres.get_or_insert_with(|| cell_centres(mesh.as_ref()));
        if same_points(&positions, centres, tolerance) {
            on_cells.extend(arrays);
            continue;
        }
        let mut dataset = match &support {
            FieldSupport::Mesh(own) => Dataset::of_mesh(own.as_ref())?,
            _ => Dataset::of_points(&positions, support.spatial_dimension()),
        };
        dataset.name = definition.name.to_string();
        dataset.point_data = arrays;
        elsewhere.push(dataset);
    }

    let mut datasets = Vec::new();
    if !(on_nodes.is_empty() && on_cells.is_empty()) {
        let mut dataset = Dataset::of_mesh(mesh.as_ref())?;
        dataset.point_data = on_nodes;
        dataset.cell_data = on_cells;
        datasets.push(dataset);
    }
    datasets.append(&mut elsewhere);
    Ok(datasets)
}

fn refusal(message: impl std::fmt::Display) -> OxiflowError {
    OxiflowError::Persistence(format!("VTK export: {message}"))
}

/// Creates the file `path` and fills it with `write`.
fn write_file(
    path: &Path,
    write: impl FnOnce(&mut io::BufWriter<std::fs::File>) -> io::Result<()>,
) -> Result<(), OxiflowError> {
    std::fs::File::create(path)
        .map(io::BufWriter::new)
        .and_then(|mut w| write(&mut w).and_then(|()| w.flush()))
        .map_err(io_failure)
}

fn io_failure(error: io::Error) -> OxiflowError {
    OxiflowError::Persistence(format!("VTK export failed: {error}"))
}

// ── Arrays ────────────────────────────────────────────────────────────────────

/// A named array of a dataset, one entry per point or per cell.
struct Array<'a> {
    name: String,
    values: Values<'a>,
}

enum Values<'a> {
    /// One value per entry.
    Component(&'a [f64]),
    /// One vector per entry, a row of the matrix. VTK vectors have three
    /// components: the missing ones are written as zeros, and are not in the
    /// state.
    Vector(&'a DMatrix<f64>),
}

/// The arrays of a field, named after its definition: one for a scalar or a
/// vector of space, one per component for [`FieldRank::Components`].
fn field_arrays<'a>(
    definition: &FieldDefinition,
    value: &'a ContextValue,
    support: &FieldSupport,
) -> Result<Vec<Array<'a>>, OxiflowError> {
    let name = &definition.name;
    let arrays = component_arrays(name, value, support.n_dof())?;
    let expected = definition.rank.components(support.spatial_dimension());
    if arrays.len() != expected {
        return Err(refusal(format!(
            "'{name}' has {} component(s), its definition gives {expected}",
            arrays.len()
        )));
    }
    match (definition.rank, value) {
        (FieldRank::Scalar, ContextValue::ScalarField(_)) | (FieldRank::Components(_), _) => {
            Ok(arrays)
        }
        (FieldRank::Vector, ContextValue::VectorField(m)) if expected <= 3 => Ok(vec![Array {
            name: name.to_string(),
            values: Values::Vector(m),
        }]),
        (rank, value) => Err(refusal(format!(
            "'{name}' of rank {rank:?} is a {} with {expected} component(s)",
            value.variant_name()
        ))),
    }
}

/// The arrays of a state whose fields are all on the `n` nodes of a mesh:
/// `field` for a state of one field, `field_k` for the field `k` of several,
/// with the suffix `_c` for the component `c` of a vector field.
fn nodal_arrays(state: &ContextValue, n: usize) -> Result<Vec<Array<'_>>, OxiflowError> {
    match state {
        ContextValue::Fields(fields) if fields.is_empty() => Err(refusal("the state has no field")),
        ContextValue::Fields(fields) => {
            let arrays: Result<Vec<_>, _> = fields
                .iter()
                .enumerate()
                .map(|(k, field)| component_arrays(&format!("field_{k}"), field, n))
                .collect();
            Ok(arrays?.into_iter().flatten().collect())
        }
        field => component_arrays("field", field, n),
    }
}

/// One array per component of `field`, which must have `n` rows, one per
/// unknown of its support.
fn component_arrays<'a>(
    name: &str,
    field: &'a ContextValue,
    n: usize,
) -> Result<Vec<Array<'a>>, OxiflowError> {
    let (rows, arrays) = match field {
        ContextValue::ScalarField(v) => {
            let array = Array {
                name: name.to_string(),
                values: Values::Component(v.as_slice()),
            };
            (v.len(), vec![array])
        }
        ContextValue::VectorField(m) if m.ncols() == 0 => {
            return Err(refusal(format!("'{name}' has no component")));
        }
        // Column-major: a component is a contiguous slice.
        ContextValue::VectorField(m) => {
            let columns = m.as_slice().chunks_exact(m.nrows().max(1)).enumerate();
            let arrays = columns.map(|(c, values)| Array {
                name: format!("{name}_{c}"),
                values: Values::Component(values),
            });
            (m.nrows(), arrays.collect())
        }
        other => {
            return Err(refusal(format!(
                "'{name}' is a {}, expected a ScalarField or a VectorField",
                other.variant_name()
            )));
        }
    };
    if rows != n {
        return Err(refusal(format!("'{name}' has {rows} rows, expected {n}")));
    }
    Ok(arrays)
}

// ── Geometry ──────────────────────────────────────────────────────────────────

/// Types of VTK cells.
const VERTEX: u8 = 1;
const LINE: u8 = 3;
const TRIANGLE: u8 = 5;
const TETRAHEDRON: u8 = 10;

/// An `UnstructuredGrid`: points, cells, and the arrays on them.
struct Dataset<'a> {
    /// Name of its block, when there are several.
    name: String,
    n_points: usize,
    /// Three components per point, in the byte order of the file, as the
    /// arrays that follow.
    points: Vec<u8>,
    connectivity: Vec<u8>,
    offsets: Vec<u8>,
    types: Vec<u8>,
    /// Arrays with one entry per point.
    point_data: Vec<Array<'a>>,
    /// Arrays with one entry per cell.
    cell_data: Vec<Array<'a>>,
}

impl<'a> Dataset<'a> {
    /// The nodes and the cells of `mesh`, without any array.
    fn of_mesh(mesh: &dyn Mesh) -> Result<Self, OxiflowError> {
        let n_points = mesh.n_dof();
        if n_points == 0 {
            return Err(refusal("the mesh has zero degrees of freedom"));
        }
        let positions = (0..n_points).flat_map(|i| three_components(mesh.coordinates(i)));
        let mut dataset = Self::of_positions(positions, n_points);
        let mut end = 0i64;
        for_each_cell(mesh, |cell_type, nodes| {
            for &node in nodes {
                dataset.connectivity.extend((node as i64).to_le_bytes());
            }
            end += nodes.len() as i64;
            dataset.offsets.extend(end.to_le_bytes());
            dataset.types.push(cell_type);
        })?;
        Ok(dataset)
    }

    /// Points on their own, each a cell: a point that belongs to no cell is
    /// not drawn. `positions` holds `dimension` coordinates per point.
    fn of_points(positions: &[f64], dimension: usize) -> Self {
        let points = positions.chunks_exact(dimension);
        let n = points.len();
        let mut dataset = Self::of_positions(points.flat_map(three_components), n);
        let bytes = |from: i64| (from..from + n as i64).flat_map(i64::to_le_bytes);
        dataset.connectivity = bytes(0).collect();
        dataset.offsets = bytes(1).collect();
        dataset.types = vec![VERTEX; n];
        dataset
    }

    /// `n_points` points, without any cell or array.
    fn of_positions(components: impl Iterator<Item = f64>, n_points: usize) -> Self {
        let mut points = Vec::with_capacity(24 * n_points);
        points.extend(components.flat_map(f64::to_le_bytes));
        Self {
            name: "mesh".to_string(),
            n_points,
            points,
            connectivity: Vec::new(),
            offsets: Vec::new(),
            types: Vec::new(),
            point_data: Vec::new(),
            cell_data: Vec::new(),
        }
    }

    /// Refuses two arrays of the same name on the points, or on the cells:
    /// a reader keeps one of them only.
    fn check_names(&self) -> Result<(), OxiflowError> {
        for arrays in [&self.point_data, &self.cell_data] {
            for (i, array) in arrays.iter().enumerate() {
                if arrays[..i].iter().any(|other| other.name == array.name) {
                    return Err(refusal(format!(
                        "two arrays would have the name '{}'",
                        array.name
                    )));
                }
            }
        }
        Ok(())
    }

    fn write(&self, w: &mut impl Write) -> io::Result<()> {
        writeln!(w, r#"<?xml version="1.0" encoding="UTF-8"?>"#)?;
        writeln!(
            w,
            r#"<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">"#
        )?;
        writeln!(w, "  <UnstructuredGrid>")?;
        writeln!(
            w,
            r#"    <Piece NumberOfPoints="{}" NumberOfCells="{}">"#,
            self.n_points,
            self.types.len()
        )?;
        write_arrays(w, "PointData", &self.point_data)?;
        write_arrays(w, "CellData", &self.cell_data)?;
        writeln!(w, "      <Points>")?;
        write_data_array(w, "Float64", "Points", 3, &self.points)?;
        writeln!(w, "      </Points>")?;
        writeln!(w, "      <Cells>")?;
        write_data_array(w, "Int64", "connectivity", 1, &self.connectivity)?;
        write_data_array(w, "Int64", "offsets", 1, &self.offsets)?;
        write_data_array(w, "UInt8", "types", 1, &self.types)?;
        writeln!(w, "      </Cells>")?;
        writeln!(w, "    </Piece>")?;
        writeln!(w, "  </UnstructuredGrid>")?;
        writeln!(w, "</VTKFile>")
    }
}

/// A position in the three components of a VTK point, zeros below 3D.
fn three_components(x: &[f64]) -> [f64; 3] {
    std::array::from_fn(|axis| x.get(axis).copied().unwrap_or(0.0))
}

/// The positions of the unknowns of `support`, one after the other.
fn positions(support: &FieldSupport) -> Result<Vec<f64>, OxiflowError> {
    let mut positions = Vec::with_capacity(support.n_dof() * support.spatial_dimension());
    support.for_each_position(|_, x| positions.extend_from_slice(x))?;
    Ok(positions)
}

fn node_positions(mesh: &dyn Mesh) -> Vec<f64> {
    let nodes = (0..mesh.n_dof()).flat_map(|i| mesh.coordinates(i));
    nodes.copied().collect()
}

/// The mean of the vertices of each cell of `mesh`; none if its cells are not
/// known.
fn cell_centres(mesh: &dyn Mesh) -> Vec<f64> {
    let mut centres = Vec::new();
    let known = for_each_cell(mesh, |_, nodes| {
        centres.extend((0..mesh.spatial_dimension()).map(|axis| {
            let sum: f64 = nodes.iter().map(|&i| mesh.coordinates(i)[axis]).sum();
            sum / nodes.len() as f64
        }));
    });
    known.map_or(Vec::new(), |()| centres)
}

/// Whether two lists of positions are the same points in the same order, up to
/// `tolerance` on each coordinate.
fn same_points(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
}

/// Calls `f` with the VTK type and the nodes of every cell of `mesh`, in
/// order: its elements, or the segments between consecutive nodes of a 1D
/// mesh that lists none, a single node being a cell of its own.
///
/// The segment that closes a periodic grid is not a cell: its two ends are
/// drawn a whole period apart.
fn for_each_cell(mesh: &dyn Mesh, mut f: impl FnMut(u8, &[usize])) -> Result<(), OxiflowError> {
    let (dimension, n) = (mesh.spatial_dimension(), mesh.n_dof());
    if let Some(mesh) = mesh.as_finite_elements() {
        for e in 0..mesh.n_elements() {
            let nodes = mesh.element_nodes(e);
            let cell_type = match (dimension, nodes.len()) {
                (1, 2) => LINE,
                (2, 3) => TRIANGLE,
                (3, 4) => TETRAHEDRON,
                (_, vertices) => {
                    return Err(refusal(format!(
                        "element {e} has {vertices} vertices in {dimension}D; segments, \
                         triangles and tetrahedra are written"
                    )));
                }
            };
            if let Some(node) = nodes.iter().find(|&&node| node >= n) {
                return Err(refusal(format!(
                    "element {e} names node {node}, the mesh has {n}"
                )));
            }
            f(cell_type, nodes);
        }
        return Ok(());
    }
    match (dimension, n) {
        (1, 1) => f(VERTEX, &[0]),
        (1, _) => (1..n).for_each(|i| f(LINE, &[i - 1, i])),
        _ => {
            return Err(refusal(format!(
                "the cells of this {dimension}D mesh are not known: it lists no element \
                 (Mesh::as_finite_elements)"
            )));
        }
    }
    Ok(())
}

// ── Encoding ──────────────────────────────────────────────────────────────────

/// Writes the element `tag`, `PointData` or `CellData`, with its arrays, and
/// nothing without any. The first component and the first vector are the
/// active ones, which ParaView shows first.
fn write_arrays(w: &mut impl Write, tag: &str, arrays: &[Array]) -> io::Result<()> {
    if arrays.is_empty() {
        return Ok(());
    }
    write!(w, "      <{tag}")?;
    let is_vector = |array: &&Array| matches!(array.values, Values::Vector(_));
    if let Some(first) = arrays.iter().find(|array| !is_vector(array)) {
        write!(w, r#" Scalars="{}""#, escaped(&first.name))?;
    }
    if let Some(first) = arrays.iter().find(is_vector) {
        write!(w, r#" Vectors="{}""#, escaped(&first.name))?;
    }
    writeln!(w, ">")?;
    for array in arrays {
        let name = escaped(&array.name);
        match array.values {
            Values::Component(values) => {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                write_data_array(w, "Float64", &name, 1, &bytes)?;
            }
            Values::Vector(m) => {
                let component = |i, c| if c < m.ncols() { m[(i, c)] } else { 0.0 };
                let bytes: Vec<u8> = (0..m.nrows())
                    .flat_map(|i| (0..3).flat_map(move |c| component(i, c).to_le_bytes()))
                    .collect();
                write_data_array(w, "Float64", &name, 3, &bytes)?;
            }
        }
    }
    writeln!(w, "      </{tag}>")
}

/// `text` as the value of an XML attribute.
fn escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Écrit un `DataArray` au format `binary` en ligne : en-tête `UInt64`
/// (taille des données en octets, petit-boutiste) suivi des données, encodés
/// ensemble en base64 — la forme non compressée que VTK lit, et celle que
/// produisait `vtkio`.
fn write_data_array<W: Write>(
    w: &mut W,
    scalar_type: &str,
    name: &str,
    components: usize,
    bytes: &[u8],
) -> io::Result<()> {
    let mut payload = Vec::with_capacity(8 + bytes.len());
    payload.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    payload.extend_from_slice(bytes);
    writeln!(
        w,
        r#"        <DataArray type="{scalar_type}" Name="{name}" NumberOfComponents="{components}" format="binary">"#
    )?;
    writeln!(w, "          {}", base64_encode(&payload))?;
    writeln!(w, "        </DataArray>")
}

/// Encodage base64 standard (RFC 4648 §4, alphabet `A–Z a–z 0–9 + /`, avec
/// remplissage `=`), seul encodage requis par le format `binary` de VTK.
fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let triple = u32::from(b[0]) << 16 | u32::from(b[1]) << 8 | u32::from(b[2]);
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(ALPHABET[(triple >> (18 - 6 * k) & 0x3f) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{ComputeContext, ContextVariable, PhysicalQuantity};
    use crate::discretization::NodalSupport;
    use crate::mesh::structured::UniformGrid1D;
    use crate::mesh::unstructured::ElementCloud;
    use crate::mesh::{NodeCloud, NodeCoordinates, TetrahedralMesh3D, UnstructuredMesh2D};
    use crate::model::{PhysicalModel, RequiresContext};
    use crate::solver::SimulationResult;
    use nalgebra::{dmatrix, dvector, DVector};

    /// The result of a run that ended on `state`.
    fn ended_on(state: ContextValue) -> SimulationResult {
        SimulationResult {
            states: vec![state],
            times: vec![0.0],
            n_steps: 0,
            metadata: std::collections::HashMap::new(),
        }
    }

    /// A directory of its own, removed with what it holds.
    struct Scratch(std::path::PathBuf);

    impl Scratch {
        fn new() -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let (process, next) = (std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
            let directory = std::env::temp_dir().join(format!("oxiflow_vtk_{process}_{next}"));
            std::fs::create_dir_all(&directory).unwrap();
            Self(directory)
        }

        fn join(&self, file: &str) -> std::path::PathBuf {
            self.0.join(file)
        }

        fn is_empty(&self) -> bool {
            std::fs::read_dir(&self.0).unwrap().next().is_none()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).ok();
        }
    }

    /// The text `write_vtk` writes for `state` on `mesh`.
    fn written(state: ContextValue, mesh: &dyn Mesh) -> String {
        let scratch = Scratch::new();
        let path = scratch.join("state.vtu");
        ended_on(state).write_vtk(mesh, &path).unwrap();
        std::fs::read_to_string(&path).unwrap()
    }

    fn refused(state: ContextValue, mesh: &dyn Mesh, reason: &str) {
        let scratch = Scratch::new();
        match ended_on(state).write_vtk(mesh, &scratch.join("refused.vtu")) {
            Err(OxiflowError::Persistence(m)) => assert!(m.contains(reason), "{m}"),
            other => panic!("expected a refusal, got {other:?}"),
        }
        assert!(scratch.is_empty());
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn write_vtk_round_trip() {
        let mesh = UniformGrid1D::new(5, 0.0, 4.0).unwrap();
        let result = SimulationResult {
            states: vec![ContextValue::ScalarField(DVector::from_vec(vec![
                0.0, 1.0, 2.0, 1.0, 0.0,
            ]))],
            times: vec![0.4],
            n_steps: 4,
            metadata: std::collections::HashMap::new(),
        };

        let path = std::env::temp_dir().join("oxiflow_test_write_vtk_round_trip.vtu");
        result.write_vtk(&mesh, &path).unwrap();

        // Aller-retour : relecture par un parseur XML (quick-xml, dev-dependency),
        // décodage base64 indépendant et contrôle de chaque `DataArray` et des
        // attributs de `Piece`.
        let text = std::fs::read_to_string(&path).unwrap();
        let (piece, arrays) = parse_vtu(&text);
        assert_eq!(piece, (5, 4)); // NumberOfPoints, NumberOfCells

        assert_eq!(arrays["field"], vec![0.0, 1.0, 2.0, 1.0, 0.0]);
        let points = &arrays["Points"];
        assert_eq!(points.len(), 5 * 3); // n_dof * 3 components
        let x: Vec<f64> = points.chunks(3).map(|p| p[0]).collect();
        assert_eq!(x, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        assert!(points.chunks(3).all(|p| p[1] == 0.0 && p[2] == 0.0));
        assert_eq!(
            arrays["connectivity"],
            vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0]
        );
        assert_eq!(arrays["offsets"], vec![2.0, 4.0, 6.0, 8.0]);
        assert_eq!(arrays["types"], vec![3.0; 4]); // VTK_LINE

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn write_vtk_rejects_2d_mesh() {
        struct FakeMesh2D;
        impl crate::mesh::Discretization for FakeMesh2D {
            fn n_dof(&self) -> usize {
                1
            }
            fn spatial_dimension(&self) -> usize {
                2
            }
        }

        impl crate::mesh::Mesh for FakeMesh2D {
            fn coordinates(&self, _i: usize) -> &[f64] {
                &[0.0, 0.0]
            }
            fn characteristic_length(&self) -> f64 {
                1.0
            }
        }

        let result = SimulationResult {
            states: vec![ContextValue::ScalarField(DVector::from_element(1, 0.0))],
            times: vec![0.0],
            n_steps: 0,
            metadata: std::collections::HashMap::new(),
        };
        let path = std::env::temp_dir().join("oxiflow_test_write_vtk_rejects_2d.vtu");
        let result = result.write_vtk(&FakeMesh2D, &path);
        assert!(matches!(result, Err(OxiflowError::Persistence(_))));
    }

    #[test]
    fn write_vtk_rejects_empty_states() {
        let mesh = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let result = SimulationResult {
            states: vec![],
            times: vec![],
            n_steps: 0,
            metadata: std::collections::HashMap::new(),
        };
        let path = std::env::temp_dir().join("oxiflow_test_write_vtk_rejects_empty.vtu");
        let outcome = result.write_vtk(&mesh, &path);
        assert!(matches!(outcome, Err(OxiflowError::Persistence(_))));
    }

    /// Relit un `.vtu` écrit par `write_vtk` : renvoie `(NumberOfPoints,
    /// NumberOfCells)` de la `Piece` et, pour chaque `DataArray`, ses valeurs
    /// (converties en `f64`) indexées par l'attribut `Name`. Vérifie au passage
    /// le format `binary`, l'en-tête de taille `UInt64` et la longueur des
    /// données selon le type déclaré. Échoue si le XML est mal formé.
    fn parse_vtu(text: &str) -> ((usize, usize), std::collections::HashMap<String, Vec<f64>>) {
        use quick_xml::events::Event;
        use quick_xml::Reader;

        let attr = |e: &quick_xml::events::BytesStart, key: &str| -> String {
            let a = e
                .try_get_attribute(key)
                .unwrap()
                .expect("missing attribute");
            String::from_utf8(a.value.into_owned()).unwrap()
        };

        let mut reader = Reader::from_str(text);
        let mut piece = (0, 0);
        let mut arrays = std::collections::HashMap::new();
        let mut current: Option<(String, String)> = None; // (Name, type)
        loop {
            match reader.read_event().expect("malformed XML") {
                Event::Start(e) if e.name().as_ref() == b"Piece" => {
                    piece = (
                        attr(&e, "NumberOfPoints").parse().unwrap(),
                        attr(&e, "NumberOfCells").parse().unwrap(),
                    );
                }
                Event::Start(e) if e.name().as_ref() == b"DataArray" => {
                    assert_eq!(attr(&e, "format"), "binary");
                    current = Some((attr(&e, "Name"), attr(&e, "type")));
                }
                Event::Text(t) => {
                    if let Some((name, scalar_type)) = current.take() {
                        let raw = base64_decode(t.decode().unwrap().trim());
                        let (header, data) = raw.split_at(8);
                        let size = u64::from_le_bytes(header.try_into().unwrap());
                        assert_eq!(size as usize, data.len(), "size header of {name}");
                        let values: Vec<f64> = match scalar_type.as_str() {
                            "Float64" => data
                                .chunks_exact(8)
                                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                                .collect(),
                            "Int64" => data
                                .chunks_exact(8)
                                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64)
                                .collect(),
                            "UInt8" => data.iter().map(|&b| f64::from(b)).collect(),
                            other => panic!("unexpected DataArray type {other}"),
                        };
                        arrays.insert(name, values);
                    }
                }
                Event::Eof => break,
                _ => {}
            }
        }
        (piece, arrays)
    }

    /// Décodeur base64 indépendant de `base64_encode`, pour que les tests ne
    /// valident pas l'encodeur par lui-même.
    fn base64_decode(text: &str) -> Vec<u8> {
        let sextet = |c: u8| -> u32 {
            match c {
                b'A'..=b'Z' => u32::from(c - b'A'),
                b'a'..=b'z' => u32::from(c - b'a') + 26,
                b'0'..=b'9' => u32::from(c - b'0') + 52,
                b'+' => 62,
                b'/' => 63,
                _ => panic!("invalid base64 character {:?}", c as char),
            }
        };
        let bytes = text.as_bytes();
        assert_eq!(bytes.len() % 4, 0, "base64 length must be a multiple of 4");
        let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
        for quad in bytes.chunks(4) {
            let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
            let n = quad[..4 - pad]
                .iter()
                .fold(0u32, |acc, &c| acc << 6 | sextet(c))
                << (6 * pad);
            out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
        }
        out
    }

    #[test]
    fn base64_encode_matches_rfc4648_vectors() {
        // RFC 4648 §10.
        for (input, expected) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(super::base64_encode(input.as_bytes()), expected);
            assert_eq!(base64_decode(expected), input.as_bytes());
        }
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(base64_decode(&super::base64_encode(&all)), all);
    }

    #[test]
    fn write_vtk_values_round_trip_bit_for_bit() {
        // Valeurs non finies comprises : un état divergé doit rester
        // inspectable dans ParaView. Comparaison bit à bit (NaN != NaN).
        let values = vec![
            1.0 / 3.0,
            -2.0e-300,
            f64::MIN_POSITIVE,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let mesh = UniformGrid1D::new(values.len(), 0.0, 1.0).unwrap();
        let result = SimulationResult {
            states: vec![ContextValue::ScalarField(DVector::from_vec(values.clone()))],
            times: vec![1.0],
            n_steps: 1,
            metadata: std::collections::HashMap::new(),
        };
        let path = std::env::temp_dir().join("oxiflow_test_write_vtk_bits.vtu");
        result.write_vtk(&mesh, &path).unwrap();
        let (_, arrays) = parse_vtu(&std::fs::read_to_string(&path).unwrap());
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&arrays["field"]), bits(&values));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn write_vtk_vector_field_one_array_per_component_bit_for_bit() {
        // Deux composantes, valeurs non finies dans chacune : comparaison bit
        // à bit composante par composante (NaN != NaN).
        let c0 = vec![1.0 / 3.0, f64::NAN, -0.0, 4.0];
        let c1 = vec![f64::INFINITY, 2.0e-300, f64::NEG_INFINITY, -1.5];
        let state =
            DMatrix::from_columns(&[DVector::from_vec(c0.clone()), DVector::from_vec(c1.clone())]);
        let mesh = UniformGrid1D::new(4, 0.0, 3.0).unwrap();
        let result = SimulationResult {
            states: vec![ContextValue::VectorField(state)],
            times: vec![1.0],
            n_steps: 1,
            metadata: std::collections::HashMap::new(),
        };
        let path = std::env::temp_dir().join("oxiflow_test_write_vtk_vector_field.vtu");
        result.write_vtk(&mesh, &path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let (piece, arrays) = parse_vtu(&text);
        assert_eq!(piece, (4, 3));
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&arrays["field_0"]), bits(&c0));
        assert_eq!(bits(&arrays["field_1"]), bits(&c1));
        assert!(!arrays.contains_key("field"));
        assert!(text.contains(r#"<PointData Scalars="field_0">"#));
        for c in 0..2 {
            assert!(text.contains(&format!(r#"Name="field_{c}" NumberOfComponents="1""#)));
        }
    }

    #[test]
    fn write_vtk_rejects_vector_field_row_mismatch() {
        let mesh = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let result = SimulationResult {
            states: vec![ContextValue::VectorField(DMatrix::zeros(4, 2))],
            times: vec![0.0],
            n_steps: 0,
            metadata: std::collections::HashMap::new(),
        };
        let path = std::env::temp_dir().join("oxiflow_test_write_vtk_vector_rows.vtu");
        let outcome = result.write_vtk(&mesh, &path);
        assert!(matches!(outcome, Err(OxiflowError::Persistence(m)) if m.contains("4 rows")));
    }

    #[test]
    fn write_vtk_rejects_vector_field_without_component() {
        let mesh = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let result = SimulationResult {
            states: vec![ContextValue::VectorField(DMatrix::zeros(3, 0))],
            times: vec![0.0],
            n_steps: 0,
            metadata: std::collections::HashMap::new(),
        };
        let path = std::env::temp_dir().join("oxiflow_test_write_vtk_vector_empty.vtu");
        let outcome = result.write_vtk(&mesh, &path);
        assert!(matches!(outcome, Err(OxiflowError::Persistence(m)) if m.contains("no component")));
    }

    #[test]
    fn write_vtk_rejects_scalar_field_length_mismatch_and_other_variants() {
        let mesh = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let path = std::env::temp_dir().join("oxiflow_test_write_vtk_rejects_state.vtu");
        for state in [
            ContextValue::ScalarField(DVector::from_element(2, 0.0)),
            ContextValue::Scalar(1.0),
            ContextValue::Fields(vec![]),
            ContextValue::Fields(vec![ContextValue::Scalar(1.0)]),
        ] {
            let result = SimulationResult {
                states: vec![state],
                times: vec![0.0],
                n_steps: 0,
                metadata: std::collections::HashMap::new(),
            };
            let outcome = result.write_vtk(&mesh, &path);
            assert!(matches!(outcome, Err(OxiflowError::Persistence(_))));
        }
    }

    #[test]
    fn a_single_node_is_a_vertex() {
        let mesh = NodeCloud::new(&[[0.5]], 1.0);
        let (piece, arrays) = parse_vtu(&written(ContextValue::ScalarField(dvector![7.0]), &mesh));
        assert_eq!(piece, (1, 1));
        assert_eq!(arrays["connectivity"], [0.0]);
        assert_eq!(arrays["offsets"], [1.0]);
        assert_eq!(arrays["types"], [1.0]); // VTK_VERTEX
    }

    #[test]
    fn write_vtk_reports_io_failure() {
        let mesh = UniformGrid1D::new(2, 0.0, 1.0).unwrap();
        let result = SimulationResult {
            states: vec![ContextValue::ScalarField(DVector::from_element(2, 0.0))],
            times: vec![0.0],
            n_steps: 0,
            metadata: std::collections::HashMap::new(),
        };
        // Un répertoire existant ne peut pas être ouvert comme fichier.
        let outcome = result.write_vtk(&mesh, &std::env::temp_dir());
        assert!(
            matches!(outcome, Err(OxiflowError::Persistence(m)) if m.starts_with("VTK export failed"))
        );
    }

    // ── Meshes of elements ───────────────────────────────────────────────────

    fn square() -> UnstructuredMesh2D {
        let nodes = NodeCoordinates::new([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0], [0.0, 2.0]]);
        UnstructuredMesh2D::new(nodes, vec![[0, 1, 2], [0, 2, 3]]).unwrap()
    }

    #[test]
    fn a_mesh_of_triangles_is_written_with_its_elements() {
        let values = dvector![1.0 / 3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        // Behind the trait objects a domain holds.
        let mesh: Box<dyn Mesh> = Box::new(std::sync::Arc::new(square()));
        let text = written(ContextValue::ScalarField(values.clone()), mesh.as_ref());

        let (piece, arrays) = parse_vtu(&text);
        assert_eq!(piece, (4, 2));
        assert_eq!(arrays["connectivity"], [0.0, 1.0, 2.0, 0.0, 2.0, 3.0]);
        assert_eq!(arrays["offsets"], [3.0, 6.0]);
        assert_eq!(arrays["types"], [5.0, 5.0]); // VTK_TRIANGLE
        assert_eq!(
            arrays["Points"],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0, 0.0]
        );
        assert_eq!(bits(&arrays["field"]), bits(values.as_slice()));
    }

    #[test]
    fn a_mesh_of_tetrahedra_keeps_its_three_coordinates() {
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ];
        let mesh =
            TetrahedralMesh3D::new(NodeCoordinates::new(corners), vec![[0, 1, 2, 3]]).unwrap();
        let state = ContextValue::VectorField(DMatrix::from_fn(4, 2, |i, c| (i + 10 * c) as f64));

        let (piece, arrays) = parse_vtu(&written(state, &mesh));
        assert_eq!(piece, (4, 1));
        assert_eq!(arrays["types"], [10.0]); // VTK_TETRA
        assert_eq!(arrays["connectivity"], [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(arrays["Points"], corners.concat());
        assert_eq!(arrays["field_1"], [10.0, 11.0, 12.0, 13.0]);
    }

    #[test]
    fn a_mesh_that_cannot_be_drawn_is_refused() {
        let state = |n| ContextValue::ScalarField(DVector::zeros(n));
        let corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        refused(state(4), &NodeCloud::new(&corners, 1.0), "lists no element");
        let cloud = |elements| ElementCloud {
            nodes: NodeCoordinates::new(corners),
            elements,
        };
        refused(
            state(4),
            &cloud(vec![vec![0, 1, 2], vec![0, 1, 2, 3]]),
            "element 1 has 4 vertices",
        );
        refused(state(4), &cloud(vec![vec![0, 1, 4]]), "names node 4");
    }

    #[test]
    fn a_mesh_of_segments_follows_its_elements() {
        let mesh = ElementCloud {
            nodes: NodeCoordinates::new([[0.0], [2.0], [1.0]]),
            elements: vec![vec![0, 2], vec![2, 1]],
        };
        let (_, arrays) = parse_vtu(&written(
            ContextValue::ScalarField(DVector::zeros(3)),
            &mesh,
        ));
        assert_eq!(arrays["types"], [3.0, 3.0]);
        assert_eq!(arrays["connectivity"], [0.0, 2.0, 2.0, 1.0]);
    }

    // ── States of several fields ─────────────────────────────────────────────

    #[test]
    fn each_field_on_the_nodes_has_its_arrays() {
        let state = ContextValue::Fields(vec![
            ContextValue::ScalarField(dvector![1.0, f64::NAN, 3.0]),
            ContextValue::VectorField(dmatrix![4.0, 7.0; 5.0, f64::INFINITY; 6.0, 9.0]),
        ]);
        let text = written(state, &UniformGrid1D::new(3, 0.0, 1.0).unwrap());
        let (_, arrays) = parse_vtu(&text);
        assert_eq!(bits(&arrays["field_0"]), bits(&[1.0, f64::NAN, 3.0]));
        assert_eq!(arrays["field_1_0"], [4.0, 5.0, 6.0]);
        assert_eq!(arrays["field_1_1"], [7.0, f64::INFINITY, 9.0]);
        assert_eq!(arrays.len(), 3 + 4);
        assert!(text.contains(r#"<PointData Scalars="field_0">"#));
    }

    #[test]
    fn a_field_off_the_nodes_is_named() {
        let state = ContextValue::Fields(vec![
            ContextValue::ScalarField(DVector::zeros(3)),
            ContextValue::ScalarField(DVector::zeros(2)),
        ]);
        let grid = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        refused(state, &grid, "'field_1' has 2 rows, expected 3");
    }

    // ── Fields on their supports ─────────────────────────────────────────────

    /// A model that only defines fields.
    struct Defines(Vec<FieldDefinition>);

    impl RequiresContext for Defines {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![]
        }
    }

    impl PhysicalModel for Defines {
        fn compute_physics(
            &self,
            state: &ContextValue,
            _ctx: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            Ok(state.clone())
        }

        fn name(&self) -> &str {
            "defines"
        }

        fn fields(&self) -> Vec<FieldDefinition> {
            self.0.clone()
        }
    }

    fn field(name: &'static str, rank: FieldRank) -> FieldDefinition {
        FieldDefinition::new(name, PhysicalQuantity::custom(name), rank)
    }

    fn domain(mesh: impl Mesh + 'static, fields: Vec<FieldDefinition>) -> Domain {
        Domain::new("d", Box::new(Defines(fields)), Box::new(mesh))
    }

    /// Unknowns at given positions, without a mesh.
    struct Points<const D: usize>(Vec<[f64; D]>);

    impl<const D: usize> Discretization for Points<D> {
        fn n_dof(&self) -> usize {
            self.0.len()
        }
        fn spatial_dimension(&self) -> usize {
            D
        }
    }

    impl<const D: usize> NodalSupport for Points<D> {
        fn position(&self, i: usize, out: &mut [f64]) {
            out.copy_from_slice(&self.0[i]);
        }
    }

    fn at<const D: usize>(positions: &[[f64; D]]) -> FieldSupport {
        FieldSupport::Nodal(Arc::new(Points(positions.to_vec())))
    }

    fn scalar(values: &[f64]) -> ContextValue {
        ContextValue::ScalarField(DVector::from_column_slice(values))
    }

    fn read(path: &Path) -> String {
        std::fs::read_to_string(path).unwrap()
    }

    fn fields_refused(state: ContextValue, domain: &Domain, reason: &str) {
        let scratch = Scratch::new();
        let path = scratch.join("refused");
        match ended_on(state).write_vtk_fields(domain, &path) {
            Err(OxiflowError::Persistence(m)) => assert!(m.contains(reason), "{m}"),
            other => panic!("expected a refusal, got {other:?}"),
        }
        for file in ["refused", "refused.vtu", "refused.vtm"] {
            assert!(!scratch.join(file).exists(), "{file} was written");
        }
    }

    #[test]
    fn nodes_and_cell_centres_share_a_file() {
        let scratch = Scratch::new();
        let third = 1.0 / 3.0;
        let fields = vec![
            field("depth", FieldRank::Scalar),
            field("velocity", FieldRank::Vector),
            field("charge", FieldRank::Scalar),
        ];
        // The centres are not exact: the crate computes them its own way.
        let centres = at(&[[2.0 * third, 2.0 * third], [third, 4.0 * third]]);
        let domain = domain(square(), fields)
            .with_field_support("velocity", centres.clone())
            .with_field_support("charge", centres);
        let state = ContextValue::Fields(vec![
            scalar(&[1.0, 2.0, 3.0, 4.0]),
            ContextValue::VectorField(dmatrix![5.0, f64::NAN; -0.0, 8.0]),
            scalar(&[f64::INFINITY, 9.0]),
        ]);

        let path = ended_on(state)
            .write_vtk_fields(&domain, &scratch.join("run"))
            .unwrap();
        assert_eq!(path, scratch.join("run.vtu"));
        let text = read(&path);
        let (piece, arrays) = parse_vtu(&text);
        assert_eq!(piece, (4, 2));
        assert_eq!(arrays["depth"], [1.0, 2.0, 3.0, 4.0]);
        // Rows, completed with zeros; NaN and -0.0 as they are.
        let expected = [5.0, f64::NAN, 0.0, -0.0, 8.0, 0.0];
        assert_eq!(bits(&arrays["velocity"]), bits(&expected));
        assert_eq!(arrays["charge"], [f64::INFINITY, 9.0]);
        assert!(text.contains(r#"<PointData Scalars="depth">"#));
        assert!(text.contains(r#"<CellData Scalars="charge" Vectors="velocity">"#));
        assert!(text.contains(r#"Name="velocity" NumberOfComponents="3""#));
    }

    #[test]
    fn a_vector_in_1d_and_in_3d_has_three_components() {
        let scratch = Scratch::new();
        let grid = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let line = domain(grid, vec![field("u", FieldRank::Vector)]);
        let state = ContextValue::VectorField(dmatrix![1.0; 2.0; 3.0]);
        let path = ended_on(state)
            .write_vtk_fields(&line, &scratch.join("line"))
            .unwrap();
        let text = read(&path);
        assert_eq!(
            parse_vtu(&text).1["u"],
            [1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0]
        );
        // No component array to be the active scalars.
        assert!(text.contains(r#"<PointData Vectors="u">"#));

        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mesh =
            TetrahedralMesh3D::new(NodeCoordinates::new(corners), vec![[0, 1, 2, 3]]).unwrap();
        let space = domain(mesh, vec![field("u", FieldRank::Vector)]);
        let state = DMatrix::from_fn(4, 3, |i, c| (3 * i + c) as f64);
        let state = ContextValue::VectorField(state);
        let path = ended_on(state)
            .write_vtk_fields(&space, &scratch.join("space"))
            .unwrap();
        let expected: Vec<f64> = (0..12).map(f64::from).collect();
        assert_eq!(parse_vtu(&read(&path)).1["u"], expected);
    }

    #[test]
    fn other_positions_have_a_block_each() {
        let scratch = Scratch::new();
        let grid = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let finer = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        let fields = ["p", "fine", "probes"].map(|name| field(name, FieldRank::Scalar));
        let domain = domain(grid, fields.to_vec())
            .with_field_support("fine", FieldSupport::Mesh(Arc::new(finer)))
            .with_field_support("probes", at(&[[0.9], [0.1]]));
        let state = ContextValue::Fields(vec![
            scalar(&[1.0, 2.0, 3.0]),
            scalar(&[4.0, 5.0, 6.0, 7.0, 8.0]),
            scalar(&[f64::NAN, 9.0]),
        ]);

        let path = ended_on(state)
            .write_vtk_fields(&domain, &scratch.join("run.vtu"))
            .unwrap();
        assert_eq!(path, scratch.join("run.vtm"));
        let index = read(&path);
        for (k, name) in ["mesh", "fine", "probes"].iter().enumerate() {
            let entry = format!(r#"<DataSet index="{k}" name="{name}" file="run/run_{k}.vtu"/>"#);
            assert!(index.contains(&entry), "{index}");
        }
        let block = |k| parse_vtu(&read(&scratch.join("run").join(format!("run_{k}.vtu"))));
        let (piece, arrays) = block(0);
        assert_eq!((piece, &arrays["p"][..]), ((3, 2), &[1.0, 2.0, 3.0][..]));
        assert!(!arrays.contains_key("fine"));
        // The mesh of the field keeps its segments, the others are points.
        let (piece, arrays) = block(1);
        assert_eq!((piece, &arrays["types"][..]), ((5, 4), &[3.0; 4][..]));
        assert_eq!(arrays["fine"], [4.0, 5.0, 6.0, 7.0, 8.0]);
        let (piece, arrays) = block(2);
        assert_eq!(piece, (2, 2));
        assert_eq!(arrays["types"], [1.0, 1.0]);
        assert_eq!(arrays["connectivity"], [0.0, 1.0]);
        assert_eq!(arrays["offsets"], [1.0, 2.0]);
        assert_eq!(arrays["Points"], [0.9, 0.0, 0.0, 0.1, 0.0, 0.0]);
        assert_eq!(bits(&arrays["probes"]), bits(&[f64::NAN, 9.0]));
    }

    #[test]
    fn a_field_is_placed_by_its_positions() {
        let scratch = Scratch::new();
        // (positions, tag its array is under, whether the file is that of the mesh)
        let one = |positions: &[[f64; 1]]| {
            let grid = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
            let domain = domain(grid, vec![field("q", FieldRank::Scalar)])
                .with_field_support("q", at(positions));
            let state = scalar(&vec![1.0; positions.len()]);
            let path = ended_on(state)
                .write_vtk_fields(&domain, &scratch.join("one"))
                .unwrap();
            assert_eq!(path, scratch.join("one.vtu")); // a single dataset in every case
            let text = read(&path);
            (text.contains("<CellData"), parse_vtu(&text).0)
        };
        assert_eq!(one(&[[0.0], [0.5], [1.0]]), (false, (3, 2)));
        assert_eq!(one(&[[0.25], [0.75]]), (true, (3, 2)));
        assert_eq!(one(&[[0.25 + 1e-9], [0.75]]), (true, (3, 2)));
        // In another order, or off by more than the tolerance: a cloud.
        assert_eq!(one(&[[0.75], [0.25]]), (false, (2, 2)));
        assert_eq!(one(&[[0.25 + 1e-5], [0.75]]), (false, (2, 2)));
    }

    #[test]
    fn the_intervals_of_a_periodic_grid_are_points() {
        let scratch = Scratch::new();
        let grid = UniformGrid1D::periodic(4, 0.0, 1.0).unwrap();
        let fields = ["p", "u"].map(|name| field(name, FieldRank::Scalar));
        let domain = domain(grid, fields.to_vec())
            .with_field_support("u", at(&[[0.125], [0.375], [0.625], [0.875]]));
        let state = ContextValue::Fields(vec![scalar(&[0.0; 4]), scalar(&[1.0; 4])]);
        let path = ended_on(state)
            .write_vtk_fields(&domain, &scratch.join("ring"))
            .unwrap();
        assert_eq!(path, scratch.join("ring.vtm"));
        assert_eq!(parse_vtu(&read(&scratch.join("ring/ring_1.vtu"))).0, (4, 4));
    }

    #[test]
    fn components_and_names() {
        let scratch = Scratch::new();
        let grid = || UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let mixture = domain(grid(), vec![field("a<\"&\">", FieldRank::Components(2))]);
        let state = ContextValue::VectorField(dmatrix![1.0, 4.0; 2.0, 5.0; 3.0, 6.0]);
        let path = ended_on(state)
            .write_vtk_fields(&mixture, &scratch.join("mix"))
            .unwrap();
        let (_, arrays) = parse_vtu(&read(&path));
        assert_eq!(arrays["a&lt;&quot;&amp;&quot;&gt;_1"], [4.0, 5.0, 6.0]);

        let fields = vec![
            field("c", FieldRank::Components(1)),
            field("c_0", FieldRank::Scalar),
        ];
        let state = ContextValue::Fields(vec![
            ContextValue::VectorField(DMatrix::zeros(3, 1)),
            scalar(&[0.0; 3]),
        ]);
        fields_refused(state, &domain(grid(), fields), "the name 'c_0'");
    }

    #[test]
    fn a_domain_without_field_definitions_gives_the_file_of_write_vtk() {
        let scratch = Scratch::new();
        let mesh = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let state = ContextValue::VectorField(dmatrix![1.0, 4.0; 2.0, 5.0; 3.0, 6.0]);
        let expected = written(state.clone(), &mesh);
        let path = ended_on(state)
            .write_vtk_fields(&domain(mesh, vec![]), &scratch.join("plain"))
            .unwrap();
        assert_eq!(read(&path), expected);
    }

    #[test]
    fn a_state_that_does_not_fit_the_domain_is_refused() {
        let scratch = Scratch::new();
        let grid = || UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let q = |rank| domain(grid(), vec![field("q", rank)]);
        let columns = |c| ContextValue::VectorField(DMatrix::zeros(3, c));

        let modes = q(FieldRank::Scalar).with_field_support(
            "q",
            FieldSupport::General(Arc::new(Points([[0.0]; 3].to_vec()))),
        );
        fields_refused(scalar(&[0.0; 3]), &modes, "'q' have no position");
        fields_refused(
            scalar(&[0.0; 2]),
            &q(FieldRank::Scalar),
            "'q' has 2 rows, expected 3",
        );
        fields_refused(
            columns(2),
            &q(FieldRank::Vector),
            "2 component(s), its definition gives 1",
        );
        fields_refused(
            columns(1),
            &q(FieldRank::Scalar),
            "of rank Scalar is a VectorField",
        );
        fields_refused(
            scalar(&[0.0; 3]),
            &q(FieldRank::Vector),
            "of rank Vector is a ScalarField",
        );
        let two = ContextValue::Fields(vec![scalar(&[0.0; 3]), scalar(&[0.0; 3])]);
        fields_refused(
            two,
            &q(FieldRank::Scalar),
            "2 field(s), the model of domain 'd' defines 1",
        );

        let mut none = ended_on(scalar(&[0.0; 3]));
        none.states.clear();
        let outcome = none.write_vtk_fields(&q(FieldRank::Scalar), &scratch.join("none"));
        assert!(
            matches!(outcome, Err(OxiflowError::Persistence(m)) if m.contains("no saved state"))
        );
    }

    #[test]
    fn the_file_name_keeps_what_is_not_an_extension_of_vtk() {
        let scratch = Scratch::new();
        let grid = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let domain = domain(grid, vec![field("q", FieldRank::Scalar)]);
        let result = ended_on(scalar(&[0.0; 3]));
        for (given, written) in [
            ("run", "run.vtu"),
            ("run.vtu", "run.vtu"),
            ("run.vtm", "run.vtu"),
            ("run.0.5", "run.0.5.vtu"),
            ("run.0.5.vtu", "run.0.5.vtu"),
            ("run/", "run.vtu"),
        ] {
            let path = result
                .write_vtk_fields(&domain, &scratch.join(given))
                .unwrap();
            assert_eq!(path, scratch.join(written), "{given}");
        }
        let outcome = result.write_vtk_fields(&domain, Path::new(".."));
        assert!(matches!(outcome, Err(OxiflowError::Persistence(m)) if m.contains("file name")));
    }

    // ── 1D files ─────────────────────────────────────────────────────────────

    /// The whole text of a 1D file, written out independently of the crate:
    /// a file of v0.10.0 and one of today are the same bytes
    /// ([#238](https://github.com/biface/oxiflow/issues/238)).
    #[test]
    fn a_1d_file_does_not_change() {
        let mesh = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let state = DVector::from_vec(vec![1.0, f64::NAN, f64::INFINITY]);
        let result = SimulationResult {
            states: vec![ContextValue::ScalarField(state)],
            times: vec![0.0],
            n_steps: 0,
            metadata: std::collections::HashMap::new(),
        };
        let path = std::env::temp_dir().join("oxiflow_test_write_vtk_1d_bytes.vtu");
        result.write_vtk(&mesh, &path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(text, UNCHANGED_1D_FILE);
    }

    const UNCHANGED_1D_FILE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">
  <UnstructuredGrid>
    <Piece NumberOfPoints="3" NumberOfCells="2">
      <PointData Scalars="field">
        <DataArray type="Float64" Name="field" NumberOfComponents="1" format="binary">
          GAAAAAAAAAAAAAAAAADwPwAAAAAAAPh/AAAAAAAA8H8=
        </DataArray>
      </PointData>
      <Points>
        <DataArray type="Float64" Name="Points" NumberOfComponents="3" format="binary">
          SAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADgPwAAAAAAAAAAAAAAAAAAAAAAAAAAAADwPwAAAAAAAAAAAAAAAAAAAAA=
        </DataArray>
      </Points>
      <Cells>
        <DataArray type="Int64" Name="connectivity" NumberOfComponents="1" format="binary">
          IAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAQAAAAAAAAACAAAAAAAAAA==
        </DataArray>
        <DataArray type="Int64" Name="offsets" NumberOfComponents="1" format="binary">
          EAAAAAAAAAACAAAAAAAAAAQAAAAAAAAA
        </DataArray>
        <DataArray type="UInt8" Name="types" NumberOfComponents="1" format="binary">
          AgAAAAAAAAADAw==
        </DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"#;
}
