//! # Module `discretization`
//!
//! Where the unknowns of a field live ([DA-074](https://github.com/biface/oxiflow/issues/233),
//! item 1).
//!
//! [`Discretization`] is the common ancestor of the supports a field can be
//! placed on ([DA-024](https://github.com/biface/oxiflow/issues/63)). It
//! holds the two properties that make sense for all of them, the number of
//! unknowns and the spatial dimension, and nothing about positions or
//! neighbourhood: the coefficients of a spectral basis have neither (INV-6).
//!
//! | Support | Milestone |
//! |---|---|
//! | A [`Mesh`](crate::mesh::Mesh), one unknown per node and component | v0.11.0 (J11) |
//! | Finite-element spaces | v0.12.0 (J12) |
//! | Staggered sets of unknowns | v0.12.5 (J12) |
//! | Spectral bases | v0.19.0 (J19) |
//!
//! The trait is re-exported next to `Mesh`, as
//! [`mesh::Discretization`](crate::mesh::Discretization).
//!
//! [`FieldSupport`] is what a domain binds a field to; see [`support`].

pub mod support;

pub use support::{FieldSupport, FieldSupports, NodalSupport};

/// Where the unknowns of one field live: how many per component, in which
/// spatial dimension ([DA-074](https://github.com/biface/oxiflow/issues/233)).
///
/// No position and no neighbourhood here (INV-6). Coordinates belong to
/// [`Mesh`](crate::mesh::Mesh), which extends this trait.
///
/// # Object safety
///
/// This trait is object-safe: it can be used as `Arc<dyn Discretization>`
/// (INV-4).
///
/// # Examples
///
/// A function that only needs to size a field accepts any support, a mesh
/// behind a trait object included:
///
/// ```rust
/// use oxiflow::mesh::{Discretization, Mesh, UniformGrid1D};
///
/// fn zeros<D: Discretization + ?Sized>(support: &D) -> Vec<f64> {
///     vec![0.0; support.n_dof()]
/// }
///
/// /// The coefficients of a truncated series: unknowns without a position.
/// struct Modes(usize);
///
/// impl Discretization for Modes {
///     fn n_dof(&self) -> usize { self.0 }
///     fn spatial_dimension(&self) -> usize { 1 }
/// }
///
/// let mesh: Box<dyn Mesh> = Box::new(UniformGrid1D::new(5, 0.0, 1.0)?);
/// assert_eq!(zeros(mesh.as_ref()).len(), 5);
/// assert_eq!(zeros(&Modes(8)).len(), 8);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
pub trait Discretization: Send + Sync {
    /// Number of unknowns per component of a field placed on this support.
    ///
    /// For a mesh, its number of nodes: `n_points` on a 1D uniform grid.
    fn n_dof(&self) -> usize;

    /// Number of spatial dimensions of this support.
    ///
    /// - `1` for 1D grids (chromatography column, 1D heat transfer)
    /// - `2` for 2D meshes (surface flow, 2D diffusion)
    /// - `3` for 3D meshes (volumetric FEM)
    fn spatial_dimension(&self) -> usize;
}

/// A support behind an [`Arc`](std::sync::Arc) is a support, so that several
/// fields, or a field and a mesh, share one without a copy.
impl<D: Discretization + ?Sized> Discretization for std::sync::Arc<D> {
    fn n_dof(&self) -> usize {
        (**self).n_dof()
    }

    fn spatial_dimension(&self) -> usize {
        (**self).spatial_dimension()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::mesh::{Mesh, UniformGrid1D};

    /// Unknowns without a position: a support that is not a mesh.
    struct Modes(usize);

    impl Discretization for Modes {
        fn n_dof(&self) -> usize {
            self.0
        }
        fn spatial_dimension(&self) -> usize {
            3
        }
    }

    fn shape(support: &(impl Discretization + ?Sized)) -> (usize, usize) {
        (support.n_dof(), support.spatial_dimension())
    }

    #[test]
    fn a_support_need_not_be_a_mesh() {
        let support: Arc<dyn Discretization> = Arc::new(Modes(8));
        assert_eq!(shape(&support), (8, 3));
        assert_eq!(shape(support.as_ref()), (8, 3));
    }

    #[test]
    fn a_mesh_is_accepted_as_a_support_behind_every_pointer() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        assert_eq!(shape(&grid), (5, 1));
        assert_eq!(shape(&grid as &dyn Mesh), (5, 1));
        let shared: Arc<dyn Mesh> = Arc::new(grid);
        assert_eq!(shape(&shared), (5, 1));
        assert_eq!(shape(shared.as_ref()), (5, 1));
    }
}
