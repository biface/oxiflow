//! # Module `mesh::coordinates`
//!
//! Storage of the node coordinates of a mesh
//! ([DA-049](https://github.com/biface/oxiflow/issues/150),
//! [#236](https://github.com/biface/oxiflow/issues/236)).
//!
//! [`NodeCoordinates`] is one structure for every mesh, laid out for the
//! computations that read it (INV-9,
//! [DQ-078](https://github.com/biface/oxiflow/issues/252)): the `D`
//! Cartesian coordinates of a node are contiguous, and nothing else is
//! stored. In homogeneous coordinates a node carries a last component
//! `w = 1`; that constant is known in advance, so it is written by the code
//! that needs it, the homogeneous matrix of an element for instance, and
//! never read from memory.

use nalgebra::DMatrix;

/// Cartesian coordinates of the nodes of a mesh
/// ([DA-049](https://github.com/biface/oxiflow/issues/150)).
///
/// # Memory layout
///
/// A `D × n` `DMatrix<f64>`, **column-major** (nalgebra default), one column
/// per node: contiguous, with the dimensions given by
/// [`dimension`](Self::dimension) and [`len`](Self::len) (INV-GPU-1, 2 and
/// 4). WGSL pads each `vec3` of a storage array to a `vec4`; that padding
/// belongs to the GPU upload boundary, not here.
///
/// # Examples
///
/// ```rust
/// use oxiflow::mesh::NodeCoordinates;
///
/// let nodes = NodeCoordinates::new([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]);
///
/// assert_eq!((nodes.len(), nodes.dimension()), (3, 2));
/// assert_eq!(nodes.node(1), [2.0, 0.0]);
/// ```
// GPU-READY: bytemuck::Pod candidate (DA-026 INV-GPU-5) for the matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeCoordinates {
    /// `D × n`, one column per node.
    points: DMatrix<f64>,
}

impl NodeCoordinates {
    /// Stores `nodes`, given by their Cartesian coordinates, in order.
    ///
    /// The coordinates are kept as they are, bit for bit; their validity
    /// (finite values, distinct nodes) is the concern of the mesh.
    pub fn new<const D: usize>(nodes: impl IntoIterator<Item = [f64; D]>) -> Self {
        let nodes = nodes.into_iter();
        let mut data = Vec::with_capacity(nodes.size_hint().0 * D);
        let mut n = 0;
        for node in nodes {
            data.extend_from_slice(&node);
            n += 1;
        }
        Self {
            points: DMatrix::from_vec(D, n, data),
        }
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.points.ncols()
    }

    /// Returns `true` if there is no node.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Spatial dimension `D` of the nodes.
    pub fn dimension(&self) -> usize {
        self.points.nrows()
    }

    /// Cartesian coordinates of node `i`, a slice of length
    /// [`dimension`](Self::dimension) of the storage: no allocation.
    ///
    /// # Panics
    ///
    /// Panics if `i >= len()`.
    pub fn node(&self, i: usize) -> &[f64] {
        let d = self.dimension();
        &self.points.as_slice()[i * d..][..d]
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_is_contiguous_and_holds_the_coordinates_only() {
        let nodes = NodeCoordinates::new([[1.0, 2.0], [3.0, 4.0]]);
        assert_eq!((nodes.len(), nodes.dimension()), (2, 2));
        assert_eq!(nodes.points.as_slice(), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(nodes.node(1), [3.0, 4.0]);
        assert_eq!(nodes.node(1).as_ptr(), &nodes.points[(0, 1)]);
    }

    #[test]
    fn coordinates_are_kept_bit_for_bit() {
        let values = [-0.0, f64::MIN_POSITIVE / 2.0, 0.1 + 0.2, f64::MAX];
        let nodes = NodeCoordinates::new(values.map(|x| [x]));
        for (i, value) in values.iter().enumerate() {
            assert_eq!(nodes.node(i)[0].to_bits(), value.to_bits());
        }
    }

    #[test]
    fn an_empty_set_keeps_its_dimension() {
        let nodes = NodeCoordinates::new::<2>([]);
        assert!(nodes.is_empty());
        assert_eq!(nodes.dimension(), 2);
    }

    #[test]
    #[should_panic]
    fn a_node_out_of_range_panics() {
        let _ = NodeCoordinates::new([[0.0], [1.0]]).node(2);
    }
}
