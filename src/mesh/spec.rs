//! # Module `mesh::spec`
//!
//! External, serialisable description of a mesh and of the regions of its
//! boundary — the mesh part of the WHAT-axis configuration
//! ([DT-027](https://github.com/biface/oxiflow/issues/75) amendment 1,
//! [#108](https://github.com/biface/oxiflow/issues/108)).
//!
//! [`MeshSpec`] names a mesh type and its construction parameters. It builds
//! a mesh on its own, by `Arc::<dyn Mesh>::try_from`, or as the mesh of a
//! [`DomainSpec`](crate::solver::DomainSpec), which shares it between the
//! domain and the components that need it (a flux scheme). Its fields are the
//! parameters of the constructor, not the fields of the mesh: `x_start` and
//! `x_end` are inputs of [`UniformGrid1D::new`], which keeps the node spacing
//! instead.
//!
//! [`BoundaryRegionSpec`] designates a region of a mesh, by its name or by its
//! variant.
//!
//! The set of variants is closed and known at compile time; further meshes
//! (the nD grid of v0.11.5) are added as new variants
//! ([DD-072](https://github.com/biface/oxiflow/issues/215)).

use std::sync::Arc;

use super::unstructured::{SimplicialMesh, TetrahedralMesh3D, UnstructuredMesh2D};
use super::{BoundaryRegion, Mesh, NodeCoordinates, UniformGrid1D};
use crate::context::error::OxiflowError;

/// Which mesh to build, and with what parameters.
///
/// With the `serde` feature, a mesh is written as its variant name around
/// its parameters:
///
/// ```text
/// mesh:
///   UniformGrid1D: { n_points: 200, x_start: 0.0, x_end: 0.25 }
/// ```
///
/// ```text
/// mesh:
///   UnstructuredMesh2D:
///     nodes: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
///     elements: [[0, 1, 2]]
///     regions:                 # optional
///       - { number: 1, name: inlet, facets: [[2, 0]] }
/// ```
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::mesh::{FacetGroupSpec, Mesh, MeshSpec};
///
/// let triangle = MeshSpec::UnstructuredMesh2D {
///     nodes: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
///     elements: vec![[0, 1, 2]],
///     regions: vec![FacetGroupSpec::new(1, [[2, 0]]).named("inlet")],
/// };
/// let mesh = Arc::<dyn Mesh>::try_from(triangle)?;
/// assert_eq!(mesh.boundary_nodes(&mesh.region("inlet")?)?, [0, 2]);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub enum MeshSpec {
    /// A [`UniformGrid1D`] of `n_points` nodes from `x_start` to `x_end`; see
    /// [`UniformGrid1D::new`] for the constraints on the parameters.
    UniformGrid1D {
        /// Number of nodes, at least 2.
        n_points: usize,
        /// Coordinate of the first node.
        x_start: f64,
        /// Coordinate of the last node, greater than `x_start`.
        x_end: f64,
    },
    /// A [`UniformGrid1D`] closed into a ring of length `x_end − x_start`,
    /// without a boundary; see [`UniformGrid1D::periodic`].
    PeriodicGrid1D {
        /// Number of nodes, at least 3.
        n_points: usize,
        /// Coordinate of the first node.
        x_start: f64,
        /// End of the ring, the same point as `x_start`: no node is there.
        x_end: f64,
    },
    /// An [`UnstructuredMesh2D`]; see [`SimplicialMesh::new`] for the
    /// constraints on the parameters.
    UnstructuredMesh2D {
        /// Coordinates of the nodes.
        nodes: Vec<[f64; 2]>,
        /// Nodes of each triangle, counterclockwise.
        elements: Vec<[usize; 3]>,
        /// Regions of the boundary edges; those in none are in region 0.
        #[cfg_attr(feature = "serde", serde(default))]
        regions: Vec<FacetGroupSpec<2>>,
    },
    /// A [`TetrahedralMesh3D`]; see [`SimplicialMesh::new`] for the
    /// constraints on the parameters.
    TetrahedralMesh3D {
        /// Coordinates of the nodes.
        nodes: Vec<[f64; 3]>,
        /// Nodes of each tetrahedron, in an order of positive volume.
        elements: Vec<[usize; 4]>,
        /// Regions of the boundary triangles; those in none are in region 0.
        #[cfg_attr(feature = "serde", serde(default))]
        regions: Vec<FacetGroupSpec<3>>,
    },
}

/// A region of the boundary of an unstructured mesh: the facets, given by
/// their `D` nodes in any order, that become
/// [`BoundaryRegion::Group`]`(number)`.
///
/// Without a facet, it only names a region filled elsewhere: region 0, which
/// holds the facets given to no other, is named that way.
///
/// ```text
/// regions:
///   - { number: 1, name: inlet, facets: [[2, 0]] }
///   - { number: 0, name: wall }
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize),
    serde(bound(deserialize = "[usize; D]: serde::Deserialize<'de>"))
)]
pub struct FacetGroupSpec<const D: usize> {
    /// Number of the region.
    pub number: u32,
    /// Name of the region, in addition to `group_<number>`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub name: Option<String>,
    /// Nodes of each facet.
    #[cfg_attr(feature = "serde", serde(default = "Vec::new"))]
    pub facets: Vec<[usize; D]>,
}

impl<const D: usize> FacetGroupSpec<D> {
    /// The region `number`, made of `facets`, without a name.
    pub fn new(number: u32, facets: impl IntoIterator<Item = [usize; D]>) -> Self {
        Self {
            number,
            name: None,
            facets: facets.into_iter().collect(),
        }
    }

    /// Gives a name to the region.
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}

/// The mesh a [`MeshSpec`] describes, with the type the models built on a
/// uniform grid need.
pub(crate) enum DescribedMesh {
    /// A grid, with two ends or periodic.
    Grid(Arc<UniformGrid1D>),
    /// A mesh of elements.
    Elements(Arc<dyn Mesh>),
}

impl MeshSpec {
    /// Builds the mesh.
    ///
    /// # Errors
    ///
    /// Those of the constructor of the mesh.
    pub(crate) fn describe(self) -> Result<DescribedMesh, OxiflowError> {
        Ok(match self {
            Self::UniformGrid1D {
                n_points,
                x_start,
                x_end,
            } => DescribedMesh::Grid(Arc::new(UniformGrid1D::new(n_points, x_start, x_end)?)),
            Self::PeriodicGrid1D {
                n_points,
                x_start,
                x_end,
            } => DescribedMesh::Grid(Arc::new(UniformGrid1D::periodic(n_points, x_start, x_end)?)),
            Self::UnstructuredMesh2D {
                nodes,
                elements,
                regions,
            } => {
                let mesh = UnstructuredMesh2D::new(NodeCoordinates::new(nodes), elements)?;
                DescribedMesh::Elements(Arc::new(with_regions(mesh, regions)?))
            }
            Self::TetrahedralMesh3D {
                nodes,
                elements,
                regions,
            } => {
                let mesh = TetrahedralMesh3D::new(NodeCoordinates::new(nodes), elements)?;
                DescribedMesh::Elements(Arc::new(with_regions(mesh, regions)?))
            }
        })
    }
}

/// `mesh` with its facets in `regions`, and their names.
fn with_regions<const D: usize, const V: usize>(
    mesh: SimplicialMesh<D, V>,
    regions: Vec<FacetGroupSpec<D>>,
) -> Result<SimplicialMesh<D, V>, OxiflowError> {
    // In one call, which refuses a facet given to two regions.
    let facets = regions
        .iter()
        .flat_map(|region| region.facets.iter().map(|&facet| (facet, region.number)));
    let mesh = mesh.with_boundary_regions(facets)?;
    regions
        .into_iter()
        .filter_map(|region| region.name.map(|name| (region.number, name)))
        .try_fold(mesh, |mesh, (number, name)| {
            mesh.with_region_name(number, name)
        })
}

impl TryFrom<MeshSpec> for Arc<dyn Mesh> {
    type Error = OxiflowError;

    /// Builds the mesh `spec` describes.
    ///
    /// # Errors
    ///
    /// Those of the constructor of the mesh, as they are:
    /// [`UniformGrid1D::new`], [`UniformGrid1D::periodic`],
    /// [`SimplicialMesh::new`], [`SimplicialMesh::with_boundary_regions`] and
    /// [`SimplicialMesh::with_region_name`].
    fn try_from(spec: MeshSpec) -> Result<Self, OxiflowError> {
        Ok(match spec.describe()? {
            DescribedMesh::Grid(grid) => grid,
            DescribedMesh::Elements(mesh) => mesh,
        })
    }
}

/// A region of the boundary, as a file designates it: by its name, which the
/// mesh of the domain resolves with [`Mesh::region`], or by its variant.
///
/// ```text
/// region: inlet                             # a name given to the mesh
/// region: x_min                             # an automatic name
/// region: { Face: { axis: 0, side: Lower } }
/// region: Rest
/// ```
///
/// `Rest` is always [`BoundaryRegion::Rest`], never a name.
///
/// In code, a name or a region converts into it:
///
/// ```rust
/// use oxiflow::boundary::BoundaryConditionSpec;
/// use oxiflow::mesh::BoundaryRegion;
///
/// let side = BoundaryConditionSpec::Outflow { region: "outlet".into() };
/// let others = BoundaryConditionSpec::Outflow { region: BoundaryRegion::Rest.into() };
/// # let _ = (side, others);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundaryRegionSpec {
    /// The region the mesh knows by this name.
    Name(String),
    /// The region itself.
    Region(BoundaryRegion),
}

impl BoundaryRegionSpec {
    /// The region of `mesh` this spec designates. A region given by its
    /// variant is not looked up: the condition placed there is checked with
    /// the others.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` for a name the mesh does not know, with
    /// those it knows.
    pub(crate) fn on(self, mesh: &dyn Mesh) -> Result<BoundaryRegion, OxiflowError> {
        match self {
            Self::Name(name) => mesh.region(&name).map_err(|error| match error {
                OxiflowError::PreconditionFailed { message, .. } => {
                    OxiflowError::InvalidDomain(message)
                }
                other => other,
            }),
            Self::Region(region) => Ok(region),
        }
    }
}

impl From<BoundaryRegion> for BoundaryRegionSpec {
    fn from(region: BoundaryRegion) -> Self {
        Self::Region(region)
    }
}

impl From<&str> for BoundaryRegionSpec {
    fn from(name: &str) -> Self {
        Self::Name(name.to_owned())
    }
}

impl From<String> for BoundaryRegionSpec {
    fn from(name: String) -> Self {
        Self::Name(name)
    }
}

/// Written by hand: an untagged enum would report a mistake inside a variant
/// as "did not match any variant", without the mistake.
#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for BoundaryRegionSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RegionVisitor;

        impl<'de> serde::de::Visitor<'de> for RegionVisitor {
            type Value = BoundaryRegionSpec;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("the name of a region of the boundary, or its variant")
            }

            fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<Self::Value, E> {
                Ok(match name {
                    "Rest" => BoundaryRegion::Rest.into(),
                    name => name.into(),
                })
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                let variant = serde::de::value::MapAccessDeserializer::new(map);
                <BoundaryRegion as serde::Deserialize>::deserialize(variant).map(Into::into)
            }
        }

        deserializer.deserialize_any(RegionVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::FaceSide;

    fn square(regions: Vec<FacetGroupSpec<2>>) -> MeshSpec {
        MeshSpec::UnstructuredMesh2D {
            nodes: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            elements: vec![[0, 1, 2], [0, 2, 3]],
            regions,
        }
    }

    fn refusal(spec: MeshSpec) -> String {
        match Arc::<dyn Mesh>::try_from(spec) {
            Err(OxiflowError::InvalidDomain(message)) => message,
            Err(other) => panic!("{other:?}"),
            Ok(_) => panic!("this mesh must be refused"),
        }
    }

    #[test]
    fn the_errors_of_a_constructor_are_reported_as_they_are() {
        let mut inverted = square(vec![]);
        let mut unknown = square(vec![]);
        for (spec, element) in [(&mut inverted, [2, 1, 0]), (&mut unknown, [0, 1, 9])] {
            let MeshSpec::UnstructuredMesh2D { elements, .. } = spec else {
                unreachable!()
            };
            elements[0] = element;
        }
        assert!(refusal(inverted).contains("element 0 [2, 1, 0] is inverted"));
        assert!(refusal(unknown).contains("names node 9"));

        let diagonal = square(vec![FacetGroupSpec::new(1, [[0, 2]])]);
        assert!(refusal(diagonal).contains("[0, 2] is not a facet of the boundary"));
        let twice = square(vec![
            FacetGroupSpec::new(1, [[0, 1]]),
            FacetGroupSpec::new(2, [[1, 0]]),
        ]);
        assert!(refusal(twice).contains("regions 1 and 2"));
        let empty = square(vec![FacetGroupSpec::new(7, []).named("inlet")]);
        assert!(refusal(empty).contains("does not have it"));
    }

    #[test]
    fn the_facets_left_over_can_be_named() {
        let spec = square(vec![
            FacetGroupSpec::new(1, [[3, 0]]).named("inlet"),
            FacetGroupSpec::new(0, []).named("wall"),
        ]);
        let mesh = Arc::<dyn Mesh>::try_from(spec).unwrap();
        let nodes = |name| mesh.boundary_nodes(&mesh.region(name).unwrap()).unwrap();
        assert_eq!(nodes("inlet"), [0, 3]);
        assert_eq!(nodes("wall"), [0, 1, 2, 3]);
        assert_eq!(nodes("group_1"), nodes("inlet"));
    }

    #[test]
    fn a_region_is_found_by_its_name_or_kept_as_given() {
        let grid = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        let grid = grid.with_region_name("x_max", "outlet").unwrap();
        let upper = BoundaryRegion::Face {
            axis: 0,
            side: FaceSide::Upper,
        };
        for spec in ["outlet".into(), "x_max".to_string().into(), upper.into()] {
            let spec: BoundaryRegionSpec = spec;
            assert_eq!(spec.on(&grid).unwrap(), upper);
        }
        let rest = BoundaryRegionSpec::from(BoundaryRegion::Rest);
        assert_eq!(rest.on(&grid).unwrap(), BoundaryRegion::Rest);
        let Err(OxiflowError::InvalidDomain(message)) = BoundaryRegionSpec::from("inlet").on(&grid)
        else {
            panic!("an unknown name must be refused");
        };
        assert!(
            message.contains("'inlet'") && message.contains("x_min, outlet"),
            "{message}"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn a_grid_reads_from_its_parameters() {
        let parameters = r#"{ "n_points": 11, "x_start": 0.0, "x_end": 2.5 }"#;
        let read = |variant: &str| {
            let json = format!(r#"{{ "{variant}": {parameters} }}"#);
            serde_json::from_str::<MeshSpec>(&json).unwrap()
        };
        let (n_points, x_start, x_end) = (11, 0.0, 2.5);
        assert_eq!(
            read("UniformGrid1D"),
            MeshSpec::UniformGrid1D {
                n_points,
                x_start,
                x_end
            }
        );
        assert_eq!(
            read("PeriodicGrid1D"),
            MeshSpec::PeriodicGrid1D {
                n_points,
                x_start,
                x_end
            }
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn the_regions_of_a_mesh_and_their_parts_may_be_left_out() {
        let read = |json: &str| serde_json::from_str::<FacetGroupSpec<3>>(json).unwrap();
        assert_eq!(
            read(r#"{ "number": 4, "facets": [[0, 1, 2]] }"#),
            FacetGroupSpec::new(4, [[0, 1, 2]])
        );
        assert_eq!(
            read(r#"{ "number": 0, "name": "wall" }"#),
            FacetGroupSpec::new(0, []).named("wall")
        );
        let json = r#"{ "UnstructuredMesh2D": {
            "nodes": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            "elements": [[0, 1, 2], [0, 2, 3]]
        } }"#;
        assert_eq!(
            serde_json::from_str::<MeshSpec>(json).unwrap(),
            square(vec![])
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn an_unknown_mesh_is_refused() {
        let json = r#"{ "Hexahedral": { "n_points": 11 } }"#;
        assert!(serde_json::from_str::<MeshSpec>(json).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn a_region_reads_from_its_name_or_its_variant() {
        let read = |json: &str| serde_json::from_str::<BoundaryRegionSpec>(json);
        let face = BoundaryRegion::Face {
            axis: 0,
            side: FaceSide::Lower,
        };
        for (json, expected) in [
            (r#"{ "Face": { "axis": 0, "side": "Lower" } }"#, face.into()),
            (r#"{ "Group": 3 }"#, BoundaryRegion::Group(3).into()),
            (r#""Rest""#, BoundaryRegion::Rest.into()),
            (r#""x_min""#, BoundaryRegionSpec::Name("x_min".into())),
            (r#""group_3""#, BoundaryRegionSpec::Name("group_3".into())),
        ] {
            assert_eq!(read(json).unwrap(), expected);
        }
        // A mistake is reported where it is.
        let error = read(r#"{ "Face": { "axis": 0, "side": "Left" } }"#).unwrap_err();
        assert!(error.to_string().contains("Left"), "{error}");
        assert!(read("3").is_err());
    }
}
