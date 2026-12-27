//! # Module `mesh`
//!
//! Spatial mesh abstraction — INV-1 invariant ([DA-007](https://github.com/biface/oxiflow/issues/7), [DA-019](https://github.com/biface/oxiflow/issues/56), issue [#31](https://github.com/biface/oxiflow/issues/31)).
//!
//! ## Core principle (INV-1)
//!
//! No public engine API exposes `dx`, `nx` or raw indices as first-class spatial
//! parameters. All spatial references go through the `Mesh` trait. This guarantees
//! forward compatibility with FEM unstructured meshes (v0.11.0 (J11)) — zero breaking change
//! on existing code when `unstructured/` is added.
//!
//! ## Module hierarchy ([DA-019](https://github.com/biface/oxiflow/issues/56))
//!
//! ```text
//! src/mesh/
//! ├── mod.rs              — Mesh trait + public re-exports
//! ├── affine.rs           — AffineTransformation: translation, rotation, scaling
//! ├── coordinates.rs      — NodeCoordinates, the node storage of every mesh
//! ├── simplex.rs          — Simplex: measure and barycentric coordinates of an element
//! ├── spec.rs             — MeshSpec: a mesh and its regions, read from a file
//! ├── structured/
//! │   └── mod.rs          — UniformGrid1D (J1); nD generalisation at v0.11.5 (DD-051)
//! └── unstructured/
//!     ├── mod.rs          — FiniteElementMesh trait
//!     └── simplicial.rs   — UnstructuredMesh2D, TetrahedralMesh3D (DD-050)
//! ```
//!
//! ## Implementations
//!
//! | Type | Family | Description | Milestone |
//! |---|---|---|---|
//! | [`UniformGrid1D`] | structured | 1D uniform grid, FD/FV | J1 — v0.1.0 |
//! | [`UnstructuredMesh2D`] | unstructured | 2D triangular mesh, FEM | J11 — v0.11.0 |
//! | [`TetrahedralMesh3D`] | unstructured | 3D tetrahedral mesh, FEM | J11 — v0.11.0 |
//!
//! ## Boundary regions ([DA-071](https://github.com/biface/oxiflow/issues/203))
//!
//! The mesh, not the boundary conditions, knows where its boundary is.
//! [`BoundaryRegion`] names a region, a [`BoundaryRegion::Face`] of a
//! structured grid or a [`BoundaryRegion::Group`] of facets of an
//! unstructured mesh; [`Mesh::boundary_nodes`] lists its nodes and
//! [`Mesh::boundary_neighbours`] pairs each with its first interior
//! neighbour. Both methods have a default for 1D meshes whose nodes are
//! ordered along the axis.
//!
//! Every region has a name ([DA-075](https://github.com/biface/oxiflow/issues/234)):
//! an automatic one, such as `x_min` or `group_3`, and those the mesh was
//! given. [`Mesh::region`] finds a region by its name, and
//! [`Mesh::boundary_regions`] lists them all.

pub mod affine;
pub mod coordinates;
pub mod simplex;
pub mod spec;
pub mod structured;
pub mod unstructured;

// ── Public re-exports ─────────────────────────────────────────────────────────

pub use crate::discretization::Discretization;
pub use affine::AffineTransformation;
pub use coordinates::NodeCoordinates;
pub use simplex::{BarycentricCoordinates, BarycentricMap, Simplex};
pub use spec::{BoundaryRegionSpec, FacetGroupSpec, MeshSpec};
pub use structured::UniformGrid1D;
pub use unstructured::{
    BoundaryFacet, FacetGeometry, FiniteElementMesh, SimplicialMesh, TetrahedralMesh3D,
    UnstructuredMesh2D,
};

use crate::context::error::OxiflowError;

// ── Boundary regions (DA-071) ─────────────────────────────────────────────────

/// A region of the boundary of a mesh ([DA-071](https://github.com/biface/oxiflow/issues/203)).
///
/// Boundary conditions designate the nodes they act on through a region,
/// which the mesh resolves with [`Mesh::boundary_nodes`] and
/// [`Mesh::boundary_neighbours`], rather than through node indices (INV-1).
///
/// # Examples
///
/// ```rust
/// use oxiflow::mesh::{BoundaryRegion, FaceSide, Mesh, UniformGrid1D};
///
/// let grid = UniformGrid1D::new(5, 0.0, 1.0)?;
/// let outlet = BoundaryRegion::Face { axis: 0, side: FaceSide::Upper };
/// assert_eq!(grid.boundary_nodes(&outlet)?, vec![4]);
///
/// let neighbours = grid.boundary_neighbours(&outlet)?;
/// assert_eq!((neighbours[0].node, neighbours[0].inner), (4, 3));
/// assert_eq!(neighbours[0].distance, 0.25);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundaryRegion {
    /// Face of a structured grid normal to `axis` (0 for x, 1 for y, 2 for
    /// z), on the given `side`. On a 1D grid, the two ends.
    Face {
        /// Axis the face is normal to.
        axis: usize,
        /// Which of the two faces normal to `axis`.
        side: FaceSide,
    },
    /// Facets of an unstructured mesh, edges in 2D and faces in 3D, that
    /// carry the same number: a Gmsh physical group for instance
    /// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    /// [`Mesh::region`] gives it from a name.
    Group(u32),
    /// The regions of the boundary that no other condition of the domain
    /// designates ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    ///
    /// Only a boundary condition can be placed there: which regions these
    /// are depends on the other conditions, so
    /// [`DomainConditions`](crate::boundary::DomainConditions) works it out
    /// and places the condition on each of them. A mesh has no such region.
    Rest,
}

/// The automatic name of the region: `x_min`, `x_max`, `y_min`… for the
/// faces of a grid, `group_<number>` for a group of facets, `rest`.
impl std::fmt::Display for BoundaryRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Face { axis, side } => {
                match axis {
                    0 => write!(f, "x")?,
                    1 => write!(f, "y")?,
                    2 => write!(f, "z")?,
                    _ => write!(f, "axis{axis}")?,
                }
                match side {
                    FaceSide::Lower => write!(f, "_min"),
                    FaceSide::Upper => write!(f, "_max"),
                }
            }
            Self::Group(number) => write!(f, "group_{number}"),
            Self::Rest => write!(f, "rest"),
        }
    }
}

/// Which of the two faces normal to an axis ([DA-071](https://github.com/biface/oxiflow/issues/203)).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FaceSide {
    /// The face where the coordinate along the axis is smallest.
    Lower,
    /// The face where the coordinate along the axis is largest.
    Upper,
}

/// A node of a boundary region with its first neighbour along the inward
/// normal, as returned by [`Mesh::boundary_neighbours`] ([DA-071](https://github.com/biface/oxiflow/issues/203)).
///
/// `#[non_exhaustive]` so that further fields (a normal, a weight) can be
/// added; a mesh implemented outside the crate builds it with
/// [`BoundaryNode::new`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryNode {
    /// Index of the boundary node.
    pub node: usize,
    /// Index of its first neighbour along the inward normal.
    pub inner: usize,
    /// Distance between the two nodes, positive.
    pub distance: f64,
}

impl BoundaryNode {
    /// A boundary node, its inner neighbour and their distance.
    pub fn new(node: usize, inner: usize, distance: f64) -> Self {
        Self {
            node,
            inner,
            distance,
        }
    }
}

/// Checks that `region` is a face the default boundary methods resolve: a
/// face normal to axis 0 of a 1D mesh with at least `min_nodes` nodes.
/// Returns the node count and the face side.
fn default_face(
    mesh: &(impl Mesh + ?Sized),
    region: &BoundaryRegion,
    min_nodes: usize,
    context: &'static str,
) -> Result<(usize, FaceSide), OxiflowError> {
    let refuse = |message: String| OxiflowError::PreconditionFailed { context, message };
    let dimension = mesh.spatial_dimension();
    let side = match region {
        BoundaryRegion::Face { axis: 0, side } if dimension == 1 => side,
        _ => {
            return Err(refuse(format!(
                "{region:?} is not defined by this mesh: the default implementation covers \
                 axis 0 of 1D meshes only, got spatial_dimension = {dimension}"
            )))
        }
    };
    if mesh.period(0).is_some() {
        return Err(refuse(format!(
            "{region} does not exist: the mesh is periodic along axis 0"
        )));
    }
    let n = mesh.n_dof();
    if n < min_nodes {
        return Err(refuse(format!(
            "{region:?} needs at least {min_nodes} node(s), the mesh has {n}"
        )));
    }
    Ok((n, *side))
}

// ── Mesh trait ────────────────────────────────────────────────────────────────

/// Abstract spatial mesh — INV-1 invariant.
///
/// All spatial information consumed by the engine passes through this trait.
/// No implementation detail (`dx`, `nx`, node table) leaks into the public API.
///
/// A mesh is a [`Discretization`]: `n_dof()`, its number of nodes, and
/// `spatial_dimension()` come from that supertrait
/// ([DA-074](https://github.com/biface/oxiflow/issues/233)). Calls through
/// `dyn Mesh` or a `T: Mesh` bound find them directly; a call on a concrete
/// type, such as `grid.n_dof()`, needs `Discretization` in scope.
///
/// # Object safety
///
/// This trait is object-safe: it can be used as `Box<dyn Mesh>` and `&dyn Mesh`.
/// Required for INV-4 (plugin-safe API, v0.30.0 / J30, [DA-017](https://github.com/biface/oxiflow/issues/17)).
///
/// # Implementing `Mesh`
///
/// A minimal implementation for a 1D uniform grid, whose nodes are held by
/// a [`NodeCoordinates`]:
///
/// ```rust
/// use oxiflow::mesh::{Discretization, Mesh, NodeCoordinates};
///
/// struct MyGrid { nodes: NodeCoordinates, dx: f64 }
///
/// impl MyGrid {
///     fn new(n: usize, dx: f64) -> Self {
///         let nodes = NodeCoordinates::new((0..n).map(|i| [i as f64 * dx]));
///         Self { nodes, dx }
///     }
/// }
///
/// impl Discretization for MyGrid {
///     fn n_dof(&self) -> usize { self.nodes.len() }
///     fn spatial_dimension(&self) -> usize { self.nodes.dimension() }
/// }
///
/// impl Mesh for MyGrid {
///     fn coordinates(&self, i: usize) -> &[f64] { self.nodes.node(i) }
///     fn characteristic_length(&self) -> f64 { self.dx }
/// }
///
/// assert_eq!(MyGrid::new(3, 0.5).coordinates(2), [1.0]);
/// ```
///
/// # INV-1 compliance
///
/// Implementations must **not** expose `dx`, `nx` or raw indices in any public
/// method beyond those defined here. Spatial parameters are internal details.
pub trait Mesh: Discretization {
    /// Coordinates of node `i` as a slice of length `spatial_dimension()`.
    ///
    /// Returns `&[f64]` — zero allocation. Callers must not store the returned
    /// reference beyond the lifetime of the mesh. Implementors return a
    /// slice of their node storage, usually a [`NodeCoordinates`].
    ///
    /// # Panics
    ///
    /// Implementations may panic if `i >= n_dof()`. Use `n_dof()` to guard
    /// iteration bounds.
    fn coordinates(&self, i: usize) -> &[f64];

    /// A representative spatial length scale of the mesh.
    ///
    /// Used by integrators and operators for stability estimates (CFL condition,
    /// Péclet number). For a uniform 1D grid: `dx`. For an unstructured mesh:
    /// the smallest height of its elements.
    fn characteristic_length(&self) -> f64;

    /// The length after which the mesh repeats itself along `axis`; `None`,
    /// the default, for an axis with two ends
    /// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    ///
    /// A periodic axis has no boundary: along it, the first node follows the
    /// last one, and no node is repeated. The operators read here whether to
    /// wrap around.
    fn period(&self, _axis: usize) -> Option<f64> {
        None
    }

    /// This mesh as a list of elements; `None`, the default, for a mesh that
    /// has no element to list, such as a structured grid.
    ///
    /// A domain holds its mesh as a `dyn Mesh`
    /// ([`Domain::mesh`](crate::solver::Domain::mesh)): this is how code that
    /// needs the connectivity, the VTK export for one, finds it there. An
    /// implementor of [`FiniteElementMesh`] returns `Some(self)`; without it,
    /// that code takes the mesh for one without elements.
    ///
    /// ```rust
    /// use oxiflow::mesh::{Mesh, NodeCoordinates, UniformGrid1D, UnstructuredMesh2D};
    ///
    /// let nodes = NodeCoordinates::new([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    /// let square: Box<dyn Mesh> =
    ///     Box::new(UnstructuredMesh2D::new(nodes, vec![[0, 1, 2], [0, 2, 3]])?);
    /// let elements = square.as_finite_elements().expect("a mesh of triangles");
    /// assert_eq!(elements.element_nodes(1), [0, 2, 3]);
    ///
    /// assert!(UniformGrid1D::new(3, 0.0, 1.0)?.as_finite_elements().is_none());
    /// # Ok::<(), oxiflow::context::OxiflowError>(())
    /// ```
    fn as_finite_elements(&self) -> Option<&dyn FiniteElementMesh> {
        None
    }

    /// Nodes of the boundary `region` ([DA-071](https://github.com/biface/oxiflow/issues/203)).
    ///
    /// The default implementation covers the two faces of a 1D mesh, normal
    /// to axis 0, assuming nodes ordered along the axis: `Lower` is node `0`,
    /// `Upper` node `n_dof() − 1`. Meshes of higher dimension, or whose
    /// nodes are not in that order, override it.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` for a region the mesh does not
    /// define (with the default: another axis, a mesh that is not 1D) or a
    /// mesh without nodes.
    fn boundary_nodes(&self, region: &BoundaryRegion) -> Result<Vec<usize>, OxiflowError> {
        let (n, side) = default_face(self, region, 1, "Mesh::boundary_nodes")?;
        Ok(match side {
            FaceSide::Lower => vec![0],
            FaceSide::Upper => vec![n - 1],
        })
    }

    /// Nodes of the boundary `region`, each with its first neighbour along
    /// the inward normal and their distance ([DA-071](https://github.com/biface/oxiflow/issues/203)) — what a
    /// condition written on a structured grid needs, such as a one-sided
    /// difference across the boundary.
    ///
    /// The default implementation covers the two faces of a 1D mesh, normal
    /// to axis 0, assuming nodes ordered along the axis: `Lower` is node `0`
    /// with neighbour `1`, `Upper` node `n_dof() − 1` with neighbour
    /// `n_dof() − 2`. Only the order of that boundary pair is checked (its
    /// distance must be positive), not the order of the whole mesh.
    ///
    /// Unstructured meshes have no such neighbour: they keep a refusal here,
    /// a condition on them being imposed weakly instead.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` for a region the mesh does not
    /// define, a mesh with fewer than two nodes, or a boundary pair whose
    /// distance is not positive (nodes not ordered along the axis).
    fn boundary_neighbours(
        &self,
        region: &BoundaryRegion,
    ) -> Result<Vec<BoundaryNode>, OxiflowError> {
        let context = "Mesh::boundary_neighbours";
        let (n, side) = default_face(self, region, 2, context)?;
        let (node, inner) = match side {
            FaceSide::Lower => (0, 1),
            FaceSide::Upper => (n - 1, n - 2),
        };
        let distance = (self.coordinates(node)[0] - self.coordinates(inner)[0]).abs();
        let ordered = match side {
            FaceSide::Lower => self.coordinates(inner)[0] > self.coordinates(node)[0],
            FaceSide::Upper => self.coordinates(node)[0] > self.coordinates(inner)[0],
        };
        if !ordered {
            return Err(OxiflowError::PreconditionFailed {
                context,
                message: format!(
                    "{region:?}: nodes {node} and {inner} are not ordered along axis 0 \
                     (x = {} and {})",
                    self.coordinates(node)[0],
                    self.coordinates(inner)[0]
                ),
            });
        }
        Ok(vec![BoundaryNode::new(node, inner, distance)])
    }

    /// The regions that make up the boundary, each once
    /// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    ///
    /// The default implementation gives the two faces of a 1D mesh, as
    /// [`boundary_nodes`](Self::boundary_nodes) does, or none if it is
    /// periodic. A mesh that defines
    /// other regions overrides both.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` if the mesh does not say what its
    /// boundary is made of (with the default: a mesh that is not 1D).
    fn boundary_regions(&self) -> Result<Vec<BoundaryRegion>, OxiflowError> {
        let dimension = self.spatial_dimension();
        if dimension != 1 {
            return Err(OxiflowError::PreconditionFailed {
                context: "Mesh::boundary_regions",
                message: format!(
                    "this mesh does not list the regions of its boundary: the default \
                     implementation covers 1D meshes only, got spatial_dimension = {dimension}"
                ),
            });
        }
        if self.period(0).is_some() {
            return Ok(Vec::new());
        }
        Ok([FaceSide::Lower, FaceSide::Upper]
            .map(|side| BoundaryRegion::Face { axis: 0, side })
            .to_vec())
    }

    /// The names given to regions of this mesh, in addition to their
    /// automatic ones; none by default. A region may have several.
    fn region_aliases(&self) -> &[(BoundaryRegion, String)] {
        &[]
    }

    /// The region a name designates, given or automatic: `x_min` and `x_max`
    /// are the ends of a 1D grid, `group_<number>` a group of facets.
    ///
    /// ```rust
    /// use oxiflow::boundary::Dirichlet;
    /// use oxiflow::mesh::{Mesh, UniformGrid1D};
    ///
    /// let column = UniformGrid1D::new(5, 0.0, 1.0)?.with_region_name("x_min", "inlet")?;
    /// let feed = Dirichlet::constant(column.region("inlet")?, 1.0);
    /// assert_eq!(column.region("inlet")?, column.region("x_min")?);
    /// # Ok::<(), oxiflow::context::OxiflowError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` for an unknown name, with the names
    /// of this mesh; those of [`boundary_regions`](Self::boundary_regions).
    fn region(&self, name: &str) -> Result<BoundaryRegion, OxiflowError> {
        let given = self.region_aliases().iter().find(|(_, n)| n == name);
        if let Some((region, _)) = given {
            return Ok(*region);
        }
        let regions = self.boundary_regions()?;
        regions
            .iter()
            .find(|region| region.to_string() == name)
            .copied()
            .ok_or_else(|| {
                let names: Vec<_> = regions.iter().map(|r| self.region_name(r)).collect();
                let known = if names.is_empty() {
                    "it has none".to_string()
                } else {
                    format!("there are: {}", names.join(", "))
                };
                OxiflowError::PreconditionFailed {
                    context: "Mesh::region",
                    message: format!("no region of the boundary is named '{name}'; {known}"),
                }
            })
    }

    /// The name of a region, for a message or a label: the first one it was
    /// given, its automatic name otherwise.
    fn region_name(&self, region: &BoundaryRegion) -> String {
        self.region_aliases()
            .iter()
            .find(|(named, _)| named == region)
            .map_or_else(|| region.to_string(), |(_, name)| name.clone())
    }
}

/// Checks that `name` can be given to `region` of `mesh`. `false` if it
/// designates it already.
///
/// # Errors
///
/// `OxiflowError::InvalidDomain` for an empty name, a region the mesh does
/// not have, or a name that designates another region.
pub(crate) fn is_new_name(
    mesh: &dyn Mesh,
    region: BoundaryRegion,
    name: &str,
) -> Result<bool, OxiflowError> {
    let invalid = |message: String| Err(OxiflowError::InvalidDomain(message));
    if name.is_empty() {
        return invalid(format!("empty name for region {region}"));
    }
    if !mesh.boundary_regions()?.contains(&region) {
        return invalid(format!(
            "'{name}' cannot name region {region}: this mesh does not have it"
        ));
    }
    match mesh.region(name) {
        Ok(other) if other != region => invalid(format!(
            "'{name}' cannot name region {region}: it designates region {other}"
        )),
        known => Ok(known.is_err()),
    }
}

// ── Shared meshes ─────────────────────────────────────────────────────────────

/// A mesh behind an [`Arc`](std::sync::Arc) is a mesh: one grid, built once,
/// can then serve a component that holds an `Arc` (a flux scheme, a
/// calculator) and a [`Domain`](crate::solver::Domain), built from a
/// `Box<dyn Mesh>`, without being copied or built twice.
///
/// Every method forwards to the shared mesh, including those with a default
/// implementation, so that a mesh which overrides them keeps its own
/// answers.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::mesh::{Discretization, Mesh, UniformGrid1D};
///
/// let grid = Arc::new(UniformGrid1D::new(5, 0.0, 1.0)?);
/// let owned: Box<dyn Mesh> = Box::new(Arc::clone(&grid));
/// assert_eq!(owned.n_dof(), grid.n_dof());
/// assert_eq!(Arc::strong_count(&grid), 2);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
impl<M: Mesh + ?Sized> Mesh for std::sync::Arc<M> {
    fn coordinates(&self, i: usize) -> &[f64] {
        (**self).coordinates(i)
    }

    fn characteristic_length(&self) -> f64 {
        (**self).characteristic_length()
    }

    fn boundary_nodes(&self, region: &BoundaryRegion) -> Result<Vec<usize>, OxiflowError> {
        (**self).boundary_nodes(region)
    }

    fn boundary_neighbours(
        &self,
        region: &BoundaryRegion,
    ) -> Result<Vec<BoundaryNode>, OxiflowError> {
        (**self).boundary_neighbours(region)
    }

    fn period(&self, axis: usize) -> Option<f64> {
        (**self).period(axis)
    }

    fn as_finite_elements(&self) -> Option<&dyn FiniteElementMesh> {
        (**self).as_finite_elements()
    }

    fn boundary_regions(&self) -> Result<Vec<BoundaryRegion>, OxiflowError> {
        (**self).boundary_regions()
    }

    fn region_aliases(&self) -> &[(BoundaryRegion, String)] {
        (**self).region_aliases()
    }

    fn region(&self, name: &str) -> Result<BoundaryRegion, OxiflowError> {
        (**self).region(name)
    }

    fn region_name(&self, region: &BoundaryRegion) -> String {
        (**self).region_name(region)
    }
}

// ── Uniform spacing ───────────────────────────────────────────────────────────

/// Relative tolerance of [`uniform_spacing`] on each node gap.
///
/// `UniformGrid1D` builds its nodes as `x_start + i·dx`, so a gap differs from
/// `dx` by about `ε·|x| / dx` (ε the `f64` machine epsilon): below `1e-6` as
/// long as `|x| / dx < 1e9`. A spacing defect of `1e-6` relative is also far
/// below the truncation error of the stencils that rely on this check.
pub(crate) const SPACING_TOLERANCE: f64 = 1e-6;

/// Node spacing of a 1D mesh whose nodes are equally spaced in index order.
///
/// Returns `Some(characteristic_length())` when the mesh is one-dimensional,
/// has at least two nodes, and every gap `x[i+1] − x[i]` lies within
/// [`SPACING_TOLERANCE`] (relative) of `characteristic_length()`. Returns
/// `None` otherwise, including when `characteristic_length()` is not a
/// positive finite number.
///
/// The gaps are compared with `characteristic_length()`, not with their mean:
/// callers use the returned value as the stencil step, so a mesh with uniform
/// nodes but a different declared length must be rejected as well. The gap that
/// closes a periodic mesh is one of them. A positive
/// reference also rules out nodes in decreasing order.
///
/// Cost is `O(n_dof)`; callers on a hot path resolve it once and store the
/// result, which is sound as long as a mesh does not change after
/// construction.
pub(crate) fn uniform_spacing(mesh: &dyn Mesh) -> Option<f64> {
    let n = mesh.n_dof();
    let step = mesh.characteristic_length();
    if mesh.spatial_dimension() != 1 || n < 2 || !step.is_finite() || step <= 0.0 {
        return None;
    }
    let bound = SPACING_TOLERANCE * step;
    let uniform = (0..n - 1).all(|i| {
        let gap = mesh.coordinates(i + 1)[0] - mesh.coordinates(i)[0];
        (gap - step).abs() <= bound
    });
    let closed = mesh.period(0).is_none_or(|period| {
        let gap = period - (mesh.coordinates(n - 1)[0] - mesh.coordinates(0)[0]);
        (gap - step).abs() <= bound
    });
    (uniform && closed).then_some(step)
}

// ── Test mesh ─────────────────────────────────────────────────────────────────

/// Mesh built from explicit node coordinates, for unit tests in any
/// dimension `D`; `characteristic_length()` returns the declared `length`.
#[cfg(test)]
pub(crate) struct NodeCloud {
    nodes: NodeCoordinates,
    length: f64,
}

#[cfg(test)]
impl NodeCloud {
    /// One node per entry of `nodes`, in index order.
    pub(crate) fn new<const D: usize>(nodes: &[[f64; D]], length: f64) -> Self {
        Self {
            nodes: NodeCoordinates::new(nodes.iter().copied()),
            length,
        }
    }
}

#[cfg(test)]
impl Discretization for NodeCloud {
    fn n_dof(&self) -> usize {
        self.nodes.len()
    }
    fn spatial_dimension(&self) -> usize {
        self.nodes.dimension()
    }
}

#[cfg(test)]
impl Mesh for NodeCloud {
    fn coordinates(&self, i: usize) -> &[f64] {
        self.nodes.node(i)
    }
    fn characteristic_length(&self) -> f64 {
        self.length
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Boundary regions (DA-071) ────────────────────────────────────────────

    const LOWER: BoundaryRegion = BoundaryRegion::Face {
        axis: 0,
        side: FaceSide::Lower,
    };
    const UPPER: BoundaryRegion = BoundaryRegion::Face {
        axis: 0,
        side: FaceSide::Upper,
    };

    #[test]
    fn faces_of_a_uniform_grid() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        assert_eq!(grid.boundary_nodes(&LOWER).unwrap(), vec![0]);
        assert_eq!(grid.boundary_nodes(&UPPER).unwrap(), vec![4]);
        assert_eq!(
            grid.boundary_neighbours(&LOWER).unwrap(),
            vec![BoundaryNode::new(0, 1, 0.25)]
        );
        assert_eq!(
            grid.boundary_neighbours(&UPPER).unwrap(),
            vec![BoundaryNode::new(4, 3, 0.25)]
        );
    }

    #[test]
    fn faces_of_a_non_uniform_mesh_use_the_boundary_spacing() {
        let mesh = NodeCloud::new(&[[0.0], [0.1], [0.4], [1.0]], 0.1);
        assert_eq!(
            mesh.boundary_neighbours(&LOWER).unwrap(),
            vec![BoundaryNode::new(0, 1, 0.1)]
        );
        assert_eq!(
            mesh.boundary_neighbours(&UPPER).unwrap(),
            vec![BoundaryNode::new(3, 2, 0.6)]
        );
    }

    #[test]
    fn a_single_node_is_both_faces_but_has_no_neighbour() {
        let mesh = NodeCloud::new(&[[0.5]], 1.0);
        assert_eq!(mesh.boundary_nodes(&LOWER).unwrap(), vec![0]);
        assert_eq!(mesh.boundary_nodes(&UPPER).unwrap(), vec![0]);
        assert!(matches!(
            mesh.boundary_neighbours(&LOWER),
            Err(OxiflowError::PreconditionFailed {
                context: "Mesh::boundary_neighbours",
                ..
            })
        ));
    }

    fn refused(result: Result<impl std::fmt::Debug, OxiflowError>, context: &str) -> bool {
        matches!(result, Err(OxiflowError::PreconditionFailed { context: c, .. }) if c == context)
    }

    #[test]
    fn the_default_refuses_what_it_does_not_cover() {
        let empty = NodeCloud::new::<1>(&[], 0.0);
        let plane = NodeCloud::new(&[[0.0, 0.0], [1.0, 0.0]], 1.0);
        let axis_1 = BoundaryRegion::Face {
            axis: 1,
            side: FaceSide::Lower,
        };
        let line = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        for (mesh, region) in [
            (&empty as &dyn Mesh, LOWER),
            (&plane, LOWER),
            (&line, axis_1),
        ] {
            assert!(refused(
                mesh.boundary_nodes(&region),
                "Mesh::boundary_nodes"
            ));
            assert!(refused(
                mesh.boundary_neighbours(&region),
                "Mesh::boundary_neighbours"
            ));
        }
    }

    #[test]
    fn a_boundary_pair_out_of_order_is_refused() {
        let reversed = NodeCloud::new(&[[1.0], [0.5], [0.0]], 0.5);
        assert!(refused(
            reversed.boundary_neighbours(&LOWER),
            "Mesh::boundary_neighbours"
        ));
        assert!(refused(
            reversed.boundary_neighbours(&UPPER),
            "Mesh::boundary_neighbours"
        ));
        let repeated = NodeCloud::new(&[[0.0], [0.0], [1.0]], 0.5);
        assert!(refused(
            repeated.boundary_neighbours(&LOWER),
            "Mesh::boundary_neighbours"
        ));
    }

    /// Two faces per axis of a 2D lattice, numbered row by row: a mesh that
    /// overrides the default.
    struct Lattice2D;

    impl Discretization for Lattice2D {
        fn n_dof(&self) -> usize {
            4
        }
        fn spatial_dimension(&self) -> usize {
            2
        }
    }

    impl Mesh for Lattice2D {
        fn coordinates(&self, i: usize) -> &[f64] {
            const NODES: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
            &NODES[i]
        }
        fn characteristic_length(&self) -> f64 {
            1.0
        }
        fn boundary_nodes(&self, region: &BoundaryRegion) -> Result<Vec<usize>, OxiflowError> {
            let BoundaryRegion::Face { axis, side } = region else {
                panic!("{region:?}");
            };
            Ok(match (axis, side) {
                (0, FaceSide::Lower) => vec![0, 2],
                (0, FaceSide::Upper) => vec![1, 3],
                (_, FaceSide::Lower) => vec![0, 1],
                (_, FaceSide::Upper) => vec![2, 3],
            })
        }
    }

    #[test]
    fn an_override_replaces_the_default() {
        let face = BoundaryRegion::Face {
            axis: 1,
            side: FaceSide::Upper,
        };
        assert_eq!(Lattice2D.boundary_nodes(&face).unwrap(), vec![2, 3]);
        assert!(refused(
            Lattice2D.boundary_neighbours(&face),
            "Mesh::boundary_neighbours"
        ));
    }

    // ── Shared meshes ────────────────────────────────────────────────────────

    #[test]
    fn a_shared_grid_answers_as_the_grid() {
        let grid = std::sync::Arc::new(UniformGrid1D::new(6, -1.0, 1.5).unwrap());
        let shared: Box<dyn Mesh> = Box::new(std::sync::Arc::clone(&grid));
        assert_eq!(shared.n_dof(), grid.n_dof());
        assert_eq!(shared.spatial_dimension(), grid.spatial_dimension());
        assert_eq!(shared.characteristic_length(), grid.characteristic_length());
        for i in 0..grid.n_dof() {
            assert_eq!(shared.coordinates(i), grid.coordinates(i));
        }
        for face in [LOWER, UPPER] {
            assert_eq!(
                shared.boundary_nodes(&face).unwrap(),
                grid.boundary_nodes(&face).unwrap()
            );
            assert_eq!(
                shared.boundary_neighbours(&face).unwrap(),
                grid.boundary_neighbours(&face).unwrap()
            );
        }
    }

    #[test]
    fn a_shared_mesh_keeps_its_overrides() {
        let face = BoundaryRegion::Face {
            axis: 1,
            side: FaceSide::Upper,
        };
        let shared: std::sync::Arc<dyn Mesh> = std::sync::Arc::new(Lattice2D);
        assert_eq!(shared.boundary_nodes(&face).unwrap(), vec![2, 3]);
        assert!(refused(
            shared.boundary_neighbours(&face),
            "Mesh::boundary_neighbours"
        ));
    }

    #[test]
    fn uniform_grid_returns_its_step() {
        let grid = UniformGrid1D::new(11, -3.0, 2.0).unwrap();
        assert_eq!(uniform_spacing(&grid), Some(grid.characteristic_length()));
    }

    #[test]
    fn uniform_grid_far_from_origin_is_accepted() {
        // |x| / dx = 1e7: rounding of x_start + i·dx stays within tolerance.
        let grid = UniformGrid1D::new(1001, 1.0e4, 1.0e4 + 1.0).unwrap();
        assert!(uniform_spacing(&grid).is_some());
    }

    #[test]
    fn non_uniform_nodes_are_rejected() {
        let mesh = NodeCloud::new(&[[0.0], [0.25], [0.5], [1.0]], 0.25);
        assert_eq!(uniform_spacing(&mesh), None);
    }

    #[test]
    fn length_inconsistent_with_nodes_is_rejected() {
        let mesh = NodeCloud::new(&[[0.0], [0.25], [0.5], [0.75]], 0.5);
        assert_eq!(uniform_spacing(&mesh), None);
    }

    #[test]
    fn decreasing_nodes_are_rejected() {
        let mesh = NodeCloud::new(&[[0.75], [0.5], [0.25], [0.0]], 0.25);
        assert_eq!(uniform_spacing(&mesh), None);
    }

    #[test]
    fn degenerate_length_is_rejected() {
        for length in [0.0, -0.25, f64::NAN, f64::INFINITY] {
            let mesh = NodeCloud::new(&[[0.0], [0.25]], length);
            assert_eq!(uniform_spacing(&mesh), None, "length = {length}");
        }
    }

    #[test]
    fn single_node_is_rejected() {
        let mesh = NodeCloud::new(&[[0.0]], 1.0);
        assert_eq!(uniform_spacing(&mesh), None);
    }

    #[test]
    fn non_1d_mesh_is_rejected() {
        let mesh = NodeCloud::new(&[[0.0, 0.0], [1.0, 0.0]], 1.0);
        assert_eq!(uniform_spacing(&mesh), None);
    }
}
