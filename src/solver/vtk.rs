//! # Module `solver::vtk`
//!
//! Writes a state to the XML files of VTK, read by ParaView and VisIt
//! ([DT-027](https://github.com/biface/oxiflow/issues/75)): the body of
//! [`SimulationResult::write_vtk`](crate::solver::SimulationResult::write_vtk).
//!
//! The files are UTF-8 XML. Data arrays use the inline `binary` format, so
//! that every `f64` is stored bit for bit, NaN and infinities included
//! ([#191](https://github.com/biface/oxiflow/issues/191)).

use std::io::{self, Write};
use std::path::Path;

use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::mesh::Mesh;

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
        .map_err(|e| OxiflowError::Persistence(format!("VTK export failed: {e}")))
}

// ── Arrays ────────────────────────────────────────────────────────────────────

/// A named array of a dataset, one value per point or per cell.
struct Array<'a> {
    name: String,
    values: &'a [f64],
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

/// One array per component of `field`, which must have `n` rows.
fn component_arrays<'a>(
    name: &str,
    field: &'a ContextValue,
    n: usize,
) -> Result<Vec<Array<'a>>, OxiflowError> {
    let (rows, arrays) = match field {
        ContextValue::ScalarField(v) => {
            let array = Array {
                name: name.to_string(),
                values: v.as_slice(),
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
                values,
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
        return Err(refusal(format!(
            "'{name}' has {rows} rows, expected {n}: one per node"
        )));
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
    n_points: usize,
    /// Three components per point, in the byte order of the file, as the
    /// arrays that follow.
    points: Vec<u8>,
    connectivity: Vec<u8>,
    offsets: Vec<u8>,
    types: Vec<u8>,
    /// Arrays with one value per point; the first one is the active scalars.
    point_data: Vec<Array<'a>>,
}

impl<'a> Dataset<'a> {
    /// The nodes and the cells of `mesh`, without any array.
    fn of_mesh(mesh: &dyn Mesh) -> Result<Self, OxiflowError> {
        let n_points = mesh.n_dof();
        if n_points == 0 {
            return Err(refusal("the mesh has zero degrees of freedom"));
        }
        let mut dataset = Self {
            n_points,
            points: Vec::with_capacity(24 * n_points),
            connectivity: Vec::new(),
            offsets: Vec::new(),
            types: Vec::new(),
            point_data: Vec::new(),
        };
        let mut end = 0i64;
        for_each_cell(mesh, |cell_type, nodes| {
            for &node in nodes {
                dataset.connectivity.extend((node as i64).to_le_bytes());
            }
            end += nodes.len() as i64;
            dataset.offsets.extend(end.to_le_bytes());
            dataset.types.push(cell_type);
        })?;
        for i in 0..n_points {
            let x = mesh.coordinates(i);
            for axis in 0..3 {
                let value = x.get(axis).copied().unwrap_or(0.0);
                dataset.points.extend(value.to_le_bytes());
            }
        }
        Ok(dataset)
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
        let active = self.point_data.first().map_or("", |array| &array.name);
        writeln!(w, r#"      <PointData Scalars="{active}">"#)?;
        for array in &self.point_data {
            let bytes: Vec<u8> = array.values.iter().flat_map(|v| v.to_le_bytes()).collect();
            write_data_array(w, "Float64", &array.name, 1, &bytes)?;
        }
        writeln!(w, "      </PointData>")?;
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
    use crate::mesh::structured::UniformGrid1D;
    use crate::mesh::unstructured::ElementCloud;
    use crate::mesh::{NodeCloud, NodeCoordinates, TetrahedralMesh3D, UnstructuredMesh2D};
    use crate::solver::SimulationResult;
    use nalgebra::{dmatrix, dvector, DMatrix, DVector};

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
