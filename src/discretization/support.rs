//! # Module `discretization::support`
//!
//! The support of a field: where the domain places its unknowns
//! ([DA-074](https://github.com/biface/oxiflow/issues/233), item 3).
//!
//! | Support | [`FieldSupport`] | Unknowns with a position |
//! |---|---|---|
//! | The nodes of a mesh, by default those of the domain | [`Mesh`](FieldSupport::Mesh) | yes |
//! | Midpoints, faces, nodes of a finite-element space | [`Nodal`](FieldSupport::Nodal) | yes |
//! | A modal basis | [`General`](FieldSupport::General) | no |
//!
//! The kind of a support is recorded when the support is given to the
//! domain, and read once per field: a [`Discretization`] behind a trait
//! object cannot be asked whether its unknowns have a position, and does not
//! have to (INV-6).
//!
//! [`FieldSupports`] gathers the supports of a domain. The engine places it
//! in the [`ComputeContext`](crate::context::ComputeContext), where models,
//! boundary conditions, calculators and coupling operators read it.

use std::borrow::Cow;
use std::sync::Arc;

use crate::context::error::OxiflowError;
use crate::discretization::Discretization;
use crate::mesh::Mesh;

/// A support whose unknowns each have a position.
///
/// The position is written into a buffer the caller provides: a staggered
/// set computes it from the geometry it is built on, and stores nothing
/// (INV-9).
///
/// # Object safety
///
/// This trait is object-safe: it can be used as `Arc<dyn NodalSupport>`
/// (INV-4).
///
/// # Examples
///
/// The midpoints of the cells of a 1D grid:
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::discretization::{Discretization, NodalSupport};
/// use oxiflow::mesh::{Mesh, UniformGrid1D};
///
/// struct Midpoints(Arc<UniformGrid1D>);
///
/// impl Discretization for Midpoints {
///     fn n_dof(&self) -> usize { self.0.n_dof() - 1 }
///     fn spatial_dimension(&self) -> usize { 1 }
/// }
///
/// impl NodalSupport for Midpoints {
///     fn position(&self, i: usize, out: &mut [f64]) {
///         out[0] = 0.5 * (self.0.coordinates(i)[0] + self.0.coordinates(i + 1)[0]);
///     }
/// }
///
/// let midpoints = Midpoints(Arc::new(UniformGrid1D::new(3, 0.0, 1.0)?));
/// let mut x = [0.0];
/// midpoints.position(1, &mut x);
/// assert_eq!(x, [0.75]);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
pub trait NodalSupport: Discretization {
    /// Writes the position of unknown `i` into `out`, which has one entry
    /// per spatial dimension.
    fn position(&self, i: usize, out: &mut [f64]);
}

/// Support of one field, by the way its unknowns are placed.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::discretization::{Discretization, FieldSupport};
/// use oxiflow::mesh::UniformGrid1D;
///
/// let support = FieldSupport::Mesh(Arc::new(UniformGrid1D::new(3, 0.0, 1.0)?));
/// assert_eq!(support.n_dof(), 3);
///
/// let mut positions = Vec::new();
/// support.for_each_position(|_, x| positions.push(x[0]))?;
/// assert_eq!(positions, [0.0, 0.5, 1.0]);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
#[non_exhaustive]
#[derive(Clone)]
pub enum FieldSupport {
    /// The nodes of a mesh.
    Mesh(Arc<dyn Mesh>),
    /// Unknowns with a position, without the regions and spacing of a mesh.
    Nodal(Arc<dyn NodalSupport>),
    /// Unknowns without a position.
    General(Arc<dyn Discretization>),
}

impl FieldSupport {
    /// Calls `f` with the index and position of every unknown, in order.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` for a [`General`](Self::General)
    /// support, whose unknowns have no position; `f` is then not called.
    pub fn for_each_position(&self, mut f: impl FnMut(usize, &[f64])) -> Result<(), OxiflowError> {
        self.try_for_each_position(|i, x| {
            f(i, x);
            Ok(())
        })
    }

    /// [`for_each_position`](Self::for_each_position), stopped by the first
    /// error of `f`.
    pub(crate) fn try_for_each_position(
        &self,
        mut f: impl FnMut(usize, &[f64]) -> Result<(), OxiflowError>,
    ) -> Result<(), OxiflowError> {
        match self {
            Self::Mesh(mesh) => (0..mesh.n_dof()).try_for_each(|i| f(i, mesh.coordinates(i))),
            Self::Nodal(support) => {
                let mut x = vec![0.0; support.spatial_dimension()];
                (0..support.n_dof()).try_for_each(|i| {
                    support.position(i, &mut x);
                    f(i, &x)
                })
            }
            Self::General(_) => Err(OxiflowError::PreconditionFailed {
                context: "FieldSupport",
                message: "the unknowns of a general support have no position".to_string(),
            }),
        }
    }
}

impl Discretization for FieldSupport {
    fn n_dof(&self) -> usize {
        match self {
            Self::Mesh(mesh) => mesh.n_dof(),
            Self::Nodal(support) => support.n_dof(),
            Self::General(support) => support.n_dof(),
        }
    }

    fn spatial_dimension(&self) -> usize {
        match self {
            Self::Mesh(mesh) => mesh.spatial_dimension(),
            Self::Nodal(support) => support.spatial_dimension(),
            Self::General(support) => support.spatial_dimension(),
        }
    }
}

/// Manual `Debug`: the supports are trait objects without one. Shows the
/// kind and the two properties every support has.
impl std::fmt::Debug for FieldSupport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self {
            Self::Mesh(_) => "Mesh",
            Self::Nodal(_) => "Nodal",
            Self::General(_) => "General",
        };
        f.debug_struct(kind)
            .field("n_dof", &self.n_dof())
            .field("spatial_dimension", &self.spatial_dimension())
            .finish()
    }
}

/// The supports of the fields of a domain, over the mesh that is its
/// geometry.
///
/// Cloning shares the mesh and the supports: the engine puts one in every
/// context it builds.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::discretization::{Discretization, FieldSupport, FieldSupports};
/// use oxiflow::mesh::UniformGrid1D;
///
/// let supports = FieldSupports::new(Arc::new(UniformGrid1D::new(5, 0.0, 1.0)?))
///     .with("velocity", FieldSupport::Mesh(Arc::new(UniformGrid1D::new(4, 0.125, 0.875)?)));
///
/// assert_eq!(supports.of("velocity").n_dof(), 4);
/// assert_eq!(supports.of("pressure").n_dof(), 5); // on the domain mesh
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
#[derive(Clone)]
pub struct FieldSupports {
    mesh: Arc<dyn Mesh>,
    bound: BoundSupports,
}

/// The supports bound to named fields, in the order of the calls; a field
/// bound twice appears twice, for the validation to report.
///
/// `None` when no field has a support of its own: a context is built at
/// every evaluation of a derivative, and that common case should cost
/// nothing there.
#[derive(Clone, Debug, Default)]
pub(crate) struct BoundSupports(Option<Arc<[BoundSupport]>>);

/// The name of a field and its support.
pub(crate) type BoundSupport = (Cow<'static, str>, FieldSupport);

impl BoundSupports {
    /// These supports and one more, for the field `name`.
    pub(crate) fn with(&self, name: Cow<'static, str>, support: FieldSupport) -> Self {
        let bound = self.as_slice().iter().cloned();
        Self(Some(bound.chain([(name, support)]).collect()))
    }

    pub(crate) fn as_slice(&self) -> &[BoundSupport] {
        self.0.as_deref().unwrap_or(&[])
    }
}

impl FieldSupports {
    /// Every field on the nodes of `mesh`.
    pub fn new(mesh: Arc<dyn Mesh>) -> Self {
        Self::from_parts(mesh, BoundSupports::default())
    }

    /// The supports `bound` to named fields, over `mesh`.
    pub(crate) fn from_parts(mesh: Arc<dyn Mesh>, bound: BoundSupports) -> Self {
        Self { mesh, bound }
    }

    /// Adds the support of the field `name`.
    ///
    /// [`Domain::with_field_support`](crate::solver::Domain::with_field_support)
    /// is the way to bind the field of a domain; this method builds the
    /// context of a unit test.
    pub fn with(mut self, name: impl Into<Cow<'static, str>>, support: FieldSupport) -> Self {
        self.bound = self.bound.with(name.into(), support);
        self
    }

    /// The mesh of the domain.
    pub fn mesh(&self) -> &Arc<dyn Mesh> {
        &self.mesh
    }

    /// Whether the mesh of the domain or that of one of its fields
    /// satisfies `accepts`. A support that is not a mesh cannot be compared
    /// with one, and is taken to satisfy it.
    pub(crate) fn any_mesh(&self, accepts: impl Fn(&Arc<dyn Mesh>) -> bool) -> bool {
        accepts(&self.mesh)
            || self
                .bound
                .as_slice()
                .iter()
                .any(|(_, support)| match support {
                    FieldSupport::Mesh(mesh) => accepts(mesh),
                    _ => true,
                })
    }

    /// The support of the field a calculator designates: `None` for the only
    /// field of the domain.
    pub(crate) fn designated(&self, name: Option<&str>) -> FieldSupport {
        match (name, self.bound.as_slice()) {
            (Some(name), _) => self.of(name),
            (None, [(only, _), ..]) => self.of(only),
            (None, []) => FieldSupport::Mesh(Arc::clone(&self.mesh)),
        }
    }

    /// The support of the field `name`: the one bound to it, the mesh of the
    /// domain otherwise.
    ///
    /// Names are checked where they are bound, by
    /// [`Scenario::validate`](crate::solver::Scenario::validate): a name the
    /// model does not define gives the mesh here, not an error.
    pub fn of(&self, name: &str) -> FieldSupport {
        self.bound
            .as_slice()
            .iter()
            .find(|(bound, _)| bound == name)
            .map_or_else(
                || FieldSupport::Mesh(Arc::clone(&self.mesh)),
                |(_, support)| support.clone(),
            )
    }
}

impl std::fmt::Debug for FieldSupports {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FieldSupports")
            .field("mesh", &FieldSupport::Mesh(Arc::clone(&self.mesh)))
            .field("bound", &self.bound.as_slice())
            .finish()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::mesh::UniformGrid1D;

    /// The midpoints of the cells of a 1D grid: positions computed, nothing
    /// stored.
    pub(crate) struct Midpoints(pub(crate) Arc<UniformGrid1D>);

    impl Discretization for Midpoints {
        fn n_dof(&self) -> usize {
            self.0.n_dof() - 1
        }

        fn spatial_dimension(&self) -> usize {
            1
        }
    }

    impl NodalSupport for Midpoints {
        fn position(&self, i: usize, out: &mut [f64]) {
            out[0] = 0.5 * (self.0.coordinates(i)[0] + self.0.coordinates(i + 1)[0]);
        }
    }

    /// Unknowns without a position, in a given dimension.
    pub(crate) struct Modes {
        pub(crate) count: usize,
        pub(crate) dimension: usize,
    }

    impl Discretization for Modes {
        fn n_dof(&self) -> usize {
            self.count
        }

        fn spatial_dimension(&self) -> usize {
            self.dimension
        }
    }

    fn grid() -> Arc<UniformGrid1D> {
        Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap())
    }

    fn positions(support: &FieldSupport) -> Result<Vec<f64>, OxiflowError> {
        let mut positions = Vec::new();
        support.for_each_position(|i, x| {
            assert_eq!(i, positions.len());
            positions.push(x[0]);
        })?;
        Ok(positions)
    }

    #[test]
    fn a_mesh_and_a_nodal_support_give_their_positions() {
        let nodes = positions(&FieldSupport::Mesh(grid())).unwrap();
        assert_eq!(nodes, [0.0, 0.25, 0.5, 0.75, 1.0]);

        let midpoints = FieldSupport::Nodal(Arc::new(Midpoints(grid())));
        assert_eq!(midpoints.n_dof(), 4);
        assert_eq!(midpoints.spatial_dimension(), 1);
        assert_eq!(positions(&midpoints).unwrap(), [0.125, 0.375, 0.625, 0.875]);
    }

    #[test]
    fn a_general_support_has_no_position() {
        let modes = FieldSupport::General(Arc::new(Modes {
            count: 8,
            dimension: 2,
        }));
        assert_eq!((modes.n_dof(), modes.spatial_dimension()), (8, 2));
        assert!(matches!(
            positions(&modes),
            Err(OxiflowError::PreconditionFailed { .. })
        ));
        assert_eq!(
            format!("{modes:?}"),
            "General { n_dof: 8, spatial_dimension: 2 }"
        );
    }

    #[test]
    fn a_field_without_a_support_of_its_own_is_on_the_mesh() {
        let mesh: Arc<dyn Mesh> = grid();
        let supports = FieldSupports::new(Arc::clone(&mesh))
            .with("velocity", FieldSupport::Nodal(Arc::new(Midpoints(grid()))));
        assert_eq!(supports.of("velocity").n_dof(), 4);
        assert!(matches!(supports.of("pressure"), FieldSupport::Mesh(m) if Arc::ptr_eq(&m, &mesh)));
        assert!(Arc::ptr_eq(supports.mesh(), &mesh));
        assert!(format!("{supports:?}").contains("velocity"));
    }
}
