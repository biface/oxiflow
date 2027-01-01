//! # Integration test: finite-element meshes built from their spec ([#279](https://github.com/biface/oxiflow/issues/279))
//!
//! A mesh of triangles and one of tetrahedra read from a file are the meshes
//! built in code from the same nodes, elements, regions and names.
#![cfg(feature = "serde")]

use std::sync::Arc;

use oxiflow::context::OxiflowError;
use oxiflow::mesh::{Mesh, MeshSpec, NodeCoordinates, TetrahedralMesh3D, UnstructuredMesh2D};

/// Checks everything a `dyn Mesh` tells.
fn assert_same(read: &dyn Mesh, built: &dyn Mesh) -> Result<(), OxiflowError> {
    assert_eq!(read.spatial_dimension(), built.spatial_dimension());
    assert_eq!(read.n_dof(), built.n_dof());
    for i in 0..built.n_dof() {
        assert_eq!(read.coordinates(i), built.coordinates(i));
    }
    assert_eq!(read.characteristic_length(), built.characteristic_length());

    let elements = |mesh: &dyn Mesh| -> Vec<Vec<usize>> {
        let mesh = mesh.as_finite_elements().expect("a mesh of elements");
        (0..mesh.n_elements())
            .map(|e| mesh.element_nodes(e).to_vec())
            .collect()
    };
    assert_eq!(elements(read), elements(built));

    let regions = built.boundary_regions()?;
    assert_eq!(read.boundary_regions()?, regions);
    for region in &regions {
        assert_eq!(read.boundary_nodes(region)?, built.boundary_nodes(region)?);
    }
    assert_eq!(read.region_aliases(), built.region_aliases());
    Ok(())
}

fn read(json: &str) -> Result<Arc<dyn Mesh>, OxiflowError> {
    let spec: MeshSpec = serde_json::from_str(json).expect("valid configuration");
    Arc::<dyn Mesh>::try_from(spec)
}

#[test]
fn a_mesh_of_triangles_reads_as_the_one_built_in_code() -> Result<(), OxiflowError> {
    let mesh = read(
        r#"{ "UnstructuredMesh2D": {
            "nodes": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            "elements": [[0, 1, 2], [0, 2, 3]],
            "regions": [
                { "number": 1, "name": "inlet", "facets": [[3, 0]] },
                { "number": 2, "facets": [[1, 2]] },
                { "number": 0, "name": "wall" }
            ]
        } }"#,
    )?;
    let nodes = NodeCoordinates::new([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    let built = UnstructuredMesh2D::new(nodes, vec![[0, 1, 2], [0, 2, 3]])?
        .with_boundary_regions([([3, 0], 1), ([1, 2], 2)])?
        .with_region_name(1, "inlet")?
        .with_region_name(0, "wall")?;
    assert_eq!(mesh.boundary_regions()?.len(), 3);
    assert_same(mesh.as_ref(), &built)
}

#[test]
fn a_mesh_of_tetrahedra_reads_as_the_one_built_in_code() -> Result<(), OxiflowError> {
    let mesh = read(
        r#"{ "TetrahedralMesh3D": {
            "nodes": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "elements": [[0, 1, 2, 3]],
            "regions": [{ "number": 5, "name": "floor", "facets": [[0, 1, 2]] }]
        } }"#,
    )?;
    let nodes = NodeCoordinates::new([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]);
    let built = TetrahedralMesh3D::new(nodes, vec![[0, 1, 2, 3]])?
        .with_boundary_regions([([0, 1, 2], 5)])?
        .with_region_name(5, "floor")?;
    assert_eq!(mesh.boundary_nodes(&mesh.region("floor")?)?, [0, 1, 2]);
    assert_same(mesh.as_ref(), &built)
}
