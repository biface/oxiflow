//! # Module `mesh::unstructured`
//!
//! Meshes made of elements, for the finite-element method
//! ([DA-049](https://github.com/biface/oxiflow/issues/150)).
//!
//! [`FiniteElementMesh`] adds to [`Mesh`] what a structured grid does not
//! have: which nodes form which element. The geometry of one element is in
//! [`mesh::simplex`](crate::mesh::simplex).
//!
//! [`UnstructuredMesh2D`] and [`TetrahedralMesh3D`] implement it
//! ([DD-050](https://github.com/biface/oxiflow/issues/151)); see
//! [`simplicial`].

pub mod simplicial;

pub use simplicial::{
    BoundaryFacet, FacetGeometry, SimplicialMesh, TetrahedralMesh3D, UnstructuredMesh2D,
};

use crate::mesh::Mesh;

/// A mesh whose nodes are the vertices of elements: triangles in 2D,
/// tetrahedra in 3D ([DA-049](https://github.com/biface/oxiflow/issues/150)).
///
/// A structured grid does not implement it: it has no element to list
/// (INV-1).
///
/// An implementor also overrides
/// [`Mesh::as_finite_elements`], through which the elements are found behind a
/// `dyn Mesh`.
///
/// # Object safety
///
/// This trait is object-safe: it can be used as `Box<dyn FiniteElementMesh>`
/// (INV-4).
///
/// # Examples
///
/// The unit square cut along a diagonal:
///
/// ```rust
/// use oxiflow::mesh::{Discretization, FiniteElementMesh, Mesh, NodeCoordinates, Simplex};
///
/// struct Square {
///     nodes: NodeCoordinates,
///     triangles: Vec<[usize; 3]>,
/// }
///
/// impl Discretization for Square {
///     fn n_dof(&self) -> usize { self.nodes.len() }
///     fn spatial_dimension(&self) -> usize { self.nodes.dimension() }
/// }
///
/// impl Mesh for Square {
///     fn coordinates(&self, i: usize) -> &[f64] { self.nodes.node(i) }
///     fn characteristic_length(&self) -> f64 { 1.0 }
///     fn as_finite_elements(&self) -> Option<&dyn FiniteElementMesh> { Some(self) }
/// }
///
/// impl FiniteElementMesh for Square {
///     fn n_elements(&self) -> usize { self.triangles.len() }
///     fn element_nodes(&self, e: usize) -> &[usize] { &self.triangles[e] }
/// }
///
/// let square = Square {
///     nodes: NodeCoordinates::new([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
///     triangles: vec![[0, 1, 2], [0, 2, 3]],
/// };
/// let area: f64 = (0..square.n_elements())
///     .map(|e| Ok(Simplex::<2>::of_element(&square, e)?.signed_measure()))
///     .sum::<Result<_, oxiflow::context::OxiflowError>>()?;
/// assert_eq!(area, 1.0);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
pub trait FiniteElementMesh: Mesh {
    /// Number of elements.
    fn n_elements(&self) -> usize;

    /// Indices of the vertices of element `e`: `spatial_dimension() + 1`
    /// nodes for a simplex, in an order that gives it a positive
    /// [signed measure](crate::mesh::Simplex::signed_measure)
    /// (counterclockwise in 2D).
    ///
    /// # Panics
    ///
    /// May panic if `e >= n_elements()`.
    fn element_nodes(&self, e: usize) -> &[usize];
}

impl<M: FiniteElementMesh + ?Sized> FiniteElementMesh for std::sync::Arc<M> {
    fn n_elements(&self) -> usize {
        (**self).n_elements()
    }

    fn element_nodes(&self, e: usize) -> &[usize] {
        (**self).element_nodes(e)
    }
}

// ── Test fixture ──────────────────────────────────────────────────────────────

/// Elements of any size on any nodes, without validation.
#[cfg(test)]
pub(crate) struct ElementCloud {
    pub(crate) nodes: crate::mesh::NodeCoordinates,
    pub(crate) elements: Vec<Vec<usize>>,
}

#[cfg(test)]
impl crate::mesh::Discretization for ElementCloud {
    fn n_dof(&self) -> usize {
        self.nodes.len()
    }

    fn spatial_dimension(&self) -> usize {
        self.nodes.dimension()
    }
}

#[cfg(test)]
impl Mesh for ElementCloud {
    fn coordinates(&self, i: usize) -> &[f64] {
        self.nodes.node(i)
    }

    fn characteristic_length(&self) -> f64 {
        1.0
    }

    fn as_finite_elements(&self) -> Option<&dyn FiniteElementMesh> {
        Some(self)
    }
}

#[cfg(test)]
impl FiniteElementMesh for ElementCloud {
    fn n_elements(&self) -> usize {
        self.elements.len()
    }

    fn element_nodes(&self, e: usize) -> &[usize] {
        &self.elements[e]
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::mesh::NodeCoordinates;

    #[test]
    fn a_shared_trait_object_answers_as_the_mesh() {
        let mesh: Arc<dyn FiniteElementMesh> = Arc::new(ElementCloud {
            nodes: NodeCoordinates::new([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            elements: vec![vec![0, 1, 2]],
        });
        fn read(mesh: impl FiniteElementMesh) -> (usize, usize, Vec<usize>) {
            (
                mesh.n_dof(),
                mesh.n_elements(),
                mesh.element_nodes(0).to_vec(),
            )
        }
        assert_eq!(read(Arc::clone(&mesh)), (3, 1, vec![0, 1, 2]));
    }
}
