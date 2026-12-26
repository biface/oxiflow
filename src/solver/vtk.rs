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
    if mesh.spatial_dimension() != 1 {
        return Err(OxiflowError::Persistence(format!(
            "write_vtk currently only supports 1D meshes (Line cells), \
             got spatial_dimension() = {}",
            mesh.spatial_dimension()
        )));
    }

    let n = mesh.n_dof();
    if n == 0 {
        return Err(OxiflowError::Persistence(
            "write_vtk: mesh has zero degrees of freedom".to_string(),
        ));
    }

    let last_state = last_state.ok_or_else(|| {
        OxiflowError::Persistence("write_vtk: SimulationResult has no saved states".to_string())
    })?;
    // Un tableau `(nom, valeurs)` par composante de l'état.
    let fields: Vec<(String, &[f64])> = match last_state {
        ContextValue::ScalarField(v) => {
            if v.len() != n {
                return Err(OxiflowError::Persistence(format!(
                    "write_vtk: state has {} values, mesh has {n} degrees of freedom",
                    v.len()
                )));
            }
            vec![("field".to_string(), v.as_slice())]
        }
        ContextValue::VectorField(m) => {
            if m.nrows() != n {
                return Err(OxiflowError::Persistence(format!(
                    "write_vtk: VectorField state has {} rows, mesh has {n} degrees of freedom",
                    m.nrows()
                )));
            }
            if m.ncols() == 0 {
                return Err(OxiflowError::Persistence(
                    "write_vtk: VectorField state has no component".to_string(),
                ));
            }
            // `DMatrix` est stocké par colonnes (column-major) : la
            // composante `c` occupe la tranche contiguë `[c·n, (c+1)·n)`.
            m.as_slice()
                .chunks_exact(n)
                .enumerate()
                .map(|(c, column)| (format!("field_{c}"), column))
                .collect()
        }
        other => {
            return Err(OxiflowError::Persistence(format!(
                "write_vtk only supports ScalarField and VectorField states, got {}",
                other.variant_name()
            )));
        }
    };
    let x: Vec<f64> = (0..n).map(|i| mesh.coordinates(i)[0]).collect();

    let io_err = |e: io::Error| OxiflowError::Persistence(format!("VTK export failed: {e}"));
    let file = std::fs::File::create(path).map_err(io_err)?;
    let mut w = io::BufWriter::new(file);
    write_vtu_1d(&mut w, &x, &fields)
        .and_then(|()| w.flush())
        .map_err(io_err)
}

/// Écrit une grille VTK XML `UnstructuredGrid` 1D, tableaux au format
/// `binary` en ligne — appelé par [`write_nodal_state`], qui a déjà
/// validé les entrées (`x.len() >= 1`, au moins un tableau, chacun de
/// longueur `x.len()`).
///
/// `fields` : tableaux scalaires de `PointData`, écrits dans l'ordre donné ;
/// le premier est déclaré comme scalaires actifs (`Scalars`).
///
/// Nœuds reliés par des cellules `Line` (type VTK 3) dans l'ordre de `x` ;
/// un seul `Vertex` (type 1) si `x.len() == 1`. Coordonnées complétées par
/// des zéros (VTK stocke toujours 3 composantes).
fn write_vtu_1d<W: Write, S: AsRef<str>>(
    w: &mut W,
    x: &[f64],
    fields: &[(S, &[f64])],
) -> io::Result<()> {
    let n = x.len();
    let (n_cells, nodes_per_cell, cell_type) = if n >= 2 { (n - 1, 2, 3u8) } else { (1, 1, 1u8) };

    let points: Vec<u8> = x
        .iter()
        .flat_map(|&xi| [xi, 0.0, 0.0])
        .flat_map(f64::to_le_bytes)
        .collect();
    let connectivity: Vec<u8> = if n >= 2 {
        (0..n as i64 - 1)
            .flat_map(|i| [i, i + 1])
            .flat_map(i64::to_le_bytes)
            .collect()
    } else {
        0i64.to_le_bytes().to_vec()
    };
    let offsets: Vec<u8> = (1..=n_cells as i64)
        .flat_map(|c| (c * nodes_per_cell).to_le_bytes())
        .collect();

    writeln!(w, r#"<?xml version="1.0" encoding="UTF-8"?>"#)?;
    writeln!(
        w,
        r#"<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">"#
    )?;
    writeln!(w, "  <UnstructuredGrid>")?;
    writeln!(
        w,
        r#"    <Piece NumberOfPoints="{n}" NumberOfCells="{n_cells}">"#
    )?;
    let active = fields.first().map_or("", |(name, _)| name.as_ref());
    writeln!(w, r#"      <PointData Scalars="{active}">"#)?;
    for (name, values) in fields {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_data_array(w, "Float64", name.as_ref(), 1, &bytes)?;
    }
    writeln!(w, "      </PointData>")?;
    writeln!(w, "      <Points>")?;
    write_data_array(w, "Float64", "Points", 3, &points)?;
    writeln!(w, "      </Points>")?;
    writeln!(w, "      <Cells>")?;
    write_data_array(w, "Int64", "connectivity", 1, &connectivity)?;
    write_data_array(w, "Int64", "offsets", 1, &offsets)?;
    write_data_array(w, "UInt8", "types", 1, &vec![cell_type; n_cells])?;
    writeln!(w, "      </Cells>")?;
    writeln!(w, "    </Piece>")?;
    writeln!(w, "  </UnstructuredGrid>")?;
    writeln!(w, "</VTKFile>")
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
    use crate::mesh::structured::UniformGrid1D;
    use crate::solver::SimulationResult;
    use nalgebra::{DMatrix, DVector};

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
            // Several fields, until the field-wise export of #238.
            ContextValue::Fields(vec![ContextValue::ScalarField(DVector::zeros(3))]),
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
    fn write_vtu_single_node_writes_a_vertex() {
        // `UniformGrid1D` exige n >= 2 : le cas d'un nœud unique (autre `Mesh`)
        // se teste directement sur l'écrivain interne.
        let mut buf = Vec::new();
        super::write_vtu_1d(&mut buf, &[0.5], &[("field", &[7.0][..])]).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let (piece, arrays) = parse_vtu(&text);
        assert_eq!(piece, (1, 1));
        assert_eq!(arrays["connectivity"], vec![0.0]);
        assert_eq!(arrays["offsets"], vec![1.0]);
        assert_eq!(arrays["types"], vec![1.0]); // VTK_VERTEX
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
