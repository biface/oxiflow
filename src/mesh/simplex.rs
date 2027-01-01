//! # Module `mesh::simplex`
//!
//! Geometry of one element: a segment, a triangle or a tetrahedron
//! ([DA-049](https://github.com/biface/oxiflow/issues/150),
//! [#236](https://github.com/biface/oxiflow/issues/236)).
//!
//! With the vertices `x₀ … x_D`, the edges `xₖ − x₀` are the columns of a
//! `D × D` matrix `E`:
//!
//! $$|T| = \frac{\det E}{D!}, \qquad
//! (\lambda_1, \dots, \lambda_D)^T = E^{-1}(x - x_0), \qquad
//! \lambda_0 = 1 - \sum_{k \ge 1} \lambda_k$$
//!
//! The same quantities come from the `(D+1) × (D+1)` matrix of the vertices
//! in homogeneous coordinates, whose last row is `1 … 1`. The computations go
//! through the edges, which leave that known row out (INV-9,
//! [DQ-078](https://github.com/biface/oxiflow/issues/252)); the homogeneous
//! matrix is there for whoever expresses a computation with it
//! ([`Simplex::homogeneous_matrix`]).

use nalgebra::{Matrix2, Matrix3, Matrix4, SMatrix, SVector};

use crate::context::error::OxiflowError;
use crate::mesh::unstructured::FiniteElementMesh;

/// A segment (`D = 1`), a triangle (`D = 2`) or a tetrahedron (`D = 3`), by
/// its `D + 1` vertices.
///
/// Another dimension does not compile.
///
/// # Examples
///
/// ```rust
/// use oxiflow::mesh::Simplex;
///
/// let triangle = Simplex::new([0.0, 0.0], [[2.0, 0.0], [0.0, 1.0]]);
/// assert_eq!(triangle.signed_measure(), 1.0);
///
/// // Two vertices exchanged: the element is inverted.
/// let inverted = Simplex::new([0.0, 0.0], [[0.0, 1.0], [2.0, 0.0]]);
/// assert_eq!(inverted.signed_measure(), -1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Simplex<const D: usize> {
    first: SVector<f64, D>,
    /// Vertices 1 to D, one per column.
    others: SMatrix<f64, D, D>,
}

impl<const D: usize> Simplex<D> {
    /// The simplex of vertices `first`, then `others`.
    ///
    /// Any vertices are accepted, a flat or inverted element included:
    /// [`signed_measure`](Self::signed_measure) tells.
    pub fn new(first: [f64; D], others: [[f64; D]; D]) -> Self {
        const { assert!(D >= 1 && D <= 3, "a simplex has 1, 2 or 3 dimensions") }
        Self {
            first: first.into(),
            others: others.into(),
        }
    }

    /// Element `e` of `mesh`, its vertices in the order of
    /// [`FiniteElementMesh::element_nodes`].
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if the mesh does not have `D`
    /// dimensions, or if the element does not have `D + 1` nodes.
    ///
    /// # Panics
    ///
    /// Panics if the mesh does for this element or its nodes.
    pub fn of_element<M: FiniteElementMesh + ?Sized>(
        mesh: &M,
        e: usize,
    ) -> Result<Self, OxiflowError> {
        let nodes = mesh.element_nodes(e);
        if mesh.spatial_dimension() != D || nodes.len() != D + 1 {
            return Err(OxiflowError::InvalidDomain(format!(
                "element {e} has {} nodes in {} dimension(s), a simplex of dimension {D} has {}",
                nodes.len(),
                mesh.spatial_dimension(),
                D + 1
            )));
        }
        let vertex = |k: usize| {
            let mut x = [0.0; D];
            x.copy_from_slice(mesh.coordinates(nodes[k]));
            x
        };
        Ok(Self::new(vertex(0), std::array::from_fn(|k| vertex(k + 1))))
    }

    /// The edges `xₖ − x₀`, one per column.
    fn edges(&self) -> SMatrix<f64, D, D> {
        let mut edges = self.others;
        for mut edge in edges.column_iter_mut() {
            edge -= self.first;
        }
        edges
    }

    /// Length, area or volume, with the sign of the orientation: positive
    /// for a counterclockwise triangle and for a tetrahedron whose edges
    /// from the first vertex form a right-handed frame, negative for an
    /// inverted element, zero for a flat one.
    pub fn signed_measure(&self) -> f64 {
        measure::<D>(determinant(&self.edges()))
    }

    /// The map from a point to its barycentric coordinates in the element;
    /// `None` if the element is flat.
    ///
    /// Built once for all the points looked for in the element.
    pub fn barycentric_map(&self) -> Option<BarycentricMap<D>> {
        let edges = self.edges();
        let adjugate = adjugate(&edges);
        // First row of the adjugate by the first edge: the determinant,
        // without computing its cofactors again.
        let determinant: f64 = (0..D).map(|k| adjugate[(0, k)] * edges[(k, 0)]).sum();
        // One division for the whole inverse; infinite or NaN for a flat
        // element and for vertices that are not finite.
        let scale = determinant.recip();
        scale.is_finite().then(|| BarycentricMap {
            first: self.first,
            inverse: adjugate * scale,
            signed_measure: measure::<D>(determinant),
        })
    }

    /// Calls `write` with the row, column and value of each entry of the
    /// homogeneous matrix.
    fn for_each_homogeneous_entry(&self, mut write: impl FnMut(usize, usize, f64)) {
        for i in 0..D {
            write(i, 0, self.first[i]);
            for k in 0..D {
                write(i, k + 1, self.others[(i, k)]);
            }
        }
        for k in 0..=D {
            write(D, k, 1.0);
        }
    }
}

/// `homogeneous_matrix` for one dimension: the size `D + 1` of the result
/// cannot be written from `D` in stable Rust.
macro_rules! homogeneous_matrix {
    ($dimension:literal, $matrix:ident) => {
        impl Simplex<$dimension> {
            /// Vertices in homogeneous coordinates, one per column, with
            /// `w = 1` on the last row.
            ///
            /// Its inverse maps the homogeneous coordinates of a point to
            /// its barycentric coordinates, and its determinant is
            /// `(-1)^D · D!` times the
            /// [signed measure](Self::signed_measure): with `w` on the last
            /// row, the sign is reversed in 1D and in 3D.
            /// [`barycentric_map`](Self::barycentric_map) gives both
            /// quantities with fewer operations.
            pub fn homogeneous_matrix(&self) -> $matrix<f64> {
                let mut matrix = $matrix::zeros();
                self.for_each_homogeneous_entry(|i, j, x| matrix[(i, j)] = x);
                matrix
            }
        }
    };
}

homogeneous_matrix!(1, Matrix2);
homogeneous_matrix!(2, Matrix3);
homogeneous_matrix!(3, Matrix4);

/// `det E / D!`.
fn measure<const D: usize>(determinant: f64) -> f64 {
    match D {
        1 => determinant,
        2 => determinant / 2.0,
        _ => determinant / 6.0,
    }
}

/// Determinant of a matrix of 1, 2 or 3 rows.
fn determinant<const D: usize>(m: &SMatrix<f64, D, D>) -> f64 {
    match D {
        1 => m[(0, 0)],
        2 => m[(0, 0)] * m[(1, 1)] - m[(0, 1)] * m[(1, 0)],
        _ => (0..3).map(|k| cofactor(m, k, 0) * m[(k, 0)]).sum(),
    }
}

/// `m⁻¹ · det m`, for a matrix of 1, 2 or 3 rows.
fn adjugate<const D: usize>(m: &SMatrix<f64, D, D>) -> SMatrix<f64, D, D> {
    SMatrix::from_fn(|i, j| match D {
        1 => 1.0,
        2 if i == j => m[(1 - i, 1 - i)],
        2 => -m[(i, j)],
        _ => cofactor(m, j, i),
    })
}

/// Cofactor of entry `(i, j)` of a matrix of 3 rows. The cyclic order of the
/// indices carries the sign.
fn cofactor<const D: usize>(m: &SMatrix<f64, D, D>, i: usize, j: usize) -> f64 {
    let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
    let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
    m[(i1, j1)] * m[(i2, j2)] - m[(i1, j2)] * m[(i2, j1)]
}

/// Map from a point to its barycentric coordinates in a [`Simplex`].
///
/// # Examples
///
/// Locating a point:
///
/// ```rust
/// use nalgebra::Vector2;
/// use oxiflow::mesh::Simplex;
///
/// let triangle = Simplex::new([0.0, 0.0], [[2.0, 0.0], [0.0, 1.0]]);
/// let map = triangle.barycentric_map().expect("not flat");
///
/// let inside = map.coordinates(&Vector2::new(0.5, 0.25));
/// assert_eq!((inside.first, inside.others), (0.5, Vector2::new(0.25, 0.25)));
/// assert!(inside.are_inside(0.0));
/// assert!(!map.coordinates(&Vector2::new(2.0, 1.0)).are_inside(0.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarycentricMap<const D: usize> {
    first: SVector<f64, D>,
    /// Inverse of the matrix of the edges.
    inverse: SMatrix<f64, D, D>,
    signed_measure: f64,
}

impl<const D: usize> BarycentricMap<D> {
    /// Barycentric coordinates of the point `x`, inside the element or not.
    pub fn coordinates(&self, x: &SVector<f64, D>) -> BarycentricCoordinates<D> {
        let others = self.inverse * (x - self.first);
        BarycentricCoordinates {
            first: 1.0 - others.sum(),
            others,
        }
    }

    /// The [signed measure](Simplex::signed_measure) of the element, already
    /// computed with the map.
    pub fn signed_measure(&self) -> f64 {
        self.signed_measure
    }
}

/// Weights of the vertices of a [`Simplex`] whose average is a given point;
/// their sum is one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarycentricCoordinates<const D: usize> {
    /// Weight of the first vertex.
    pub first: f64,
    /// Weights of the vertices 1 to D.
    pub others: SVector<f64, D>,
}

impl<const D: usize> BarycentricCoordinates<D> {
    /// Whether the point is in the element, its boundary included: no weight
    /// is below `-tolerance`.
    ///
    /// A weight has no unit: a tolerance of `1e-12` is a fraction of the
    /// height of the element. With zero, a point of a face shared by two
    /// elements can be refused by both, by rounding.
    pub fn are_inside(&self, tolerance: f64) -> bool {
        self.first >= -tolerance && self.others.iter().all(|&weight| weight >= -tolerance)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use nalgebra::{Rotation2, Rotation3, Vector2, Vector3};

    use super::*;
    use crate::mesh::unstructured::ElementCloud;
    use crate::mesh::NodeCoordinates;

    fn reference_triangle() -> Simplex<2> {
        Simplex::new([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
    }

    fn reference_tetrahedron() -> Simplex<3> {
        Simplex::new(
            [0.0; 3],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
    }

    /// `f` applied to every vertex.
    fn mapped<const D: usize>(
        simplex: &Simplex<D>,
        f: impl Fn(SVector<f64, D>) -> SVector<f64, D>,
    ) -> Simplex<D> {
        Simplex::new(
            f(simplex.first).into(),
            std::array::from_fn(|k| f(simplex.others.column(k).into()).into()),
        )
    }

    fn close(a: f64, b: f64, tolerance: f64) -> bool {
        (a - b).abs() <= tolerance
    }

    // ── Reference elements ───────────────────────────────────────────────────

    #[test]
    fn reference_measures_are_exact() {
        assert_eq!(Simplex::new([2.0], [[5.0]]).signed_measure(), 3.0);
        assert_eq!(reference_triangle().signed_measure(), 0.5);
        assert_eq!(reference_tetrahedron().signed_measure(), 1.0 / 6.0);
    }

    #[test]
    fn reference_barycentric_coordinates_are_exact() {
        let map = Simplex::new([2.0], [[6.0]]).barycentric_map().unwrap();
        let weights = map.coordinates(&SVector::from([3.0]));
        assert_eq!((weights.first, weights.others[0]), (0.75, 0.25));

        let map = reference_triangle().barycentric_map().unwrap();
        let weights = map.coordinates(&Vector2::new(0.25, 0.5));
        assert_eq!(weights.first, 0.25);
        assert_eq!(weights.others, Vector2::new(0.25, 0.5));

        let map = reference_tetrahedron().barycentric_map().unwrap();
        let weights = map.coordinates(&Vector3::new(0.125, 0.25, 0.5));
        assert_eq!(weights.first, 0.125);
        assert_eq!(weights.others, Vector3::new(0.125, 0.25, 0.5));
    }

    #[test]
    fn a_vertex_has_all_the_weight() {
        let simplex = Simplex::new(
            [1.0, 2.0, 0.5],
            [[3.0, 2.0, 0.5], [1.0, 4.0, 1.5], [0.0, 2.5, 4.5]],
        );
        let map = simplex.barycentric_map().unwrap();
        let weights = map.coordinates(&simplex.first);
        assert_eq!((weights.first, weights.others), (1.0, Vector3::zeros()));
        for k in 0..3 {
            let weights = map.coordinates(&simplex.others.column(k).into());
            assert!((weights.others - Vector3::ith(k, 1.0)).amax() < 1e-15);
            assert!(weights.first.abs() < 1e-15);
        }
    }

    // ── Copies ───────────────────────────────────────────────────────────────

    #[test]
    fn measure_and_weights_follow_a_moved_triangle() {
        let triangle = Simplex::new([0.1, 0.2], [[1.3, 0.4], [0.5, 1.7]]);
        let x = Vector2::new(0.6, 0.7);
        let area = triangle.signed_measure();
        let weights = triangle.barycentric_map().unwrap().coordinates(&x);

        let rotation = Rotation2::new(0.7);
        let shift = Vector2::new(-3.0, 8.0);
        for scale in [0.01, 1.0, 100.0] {
            let motion = |x: Vector2<f64>| rotation * x * scale + shift;
            let map = mapped(&triangle, motion).barycentric_map().unwrap();
            let moved = map.coordinates(&motion(x));
            assert!(close(map.signed_measure() / (scale * scale), area, 1e-12));
            assert!((moved.others - weights.others).amax() < 1e-12);
            assert!(close(moved.first, weights.first, 1e-12));
        }
    }

    #[test]
    fn measure_and_weights_follow_a_moved_tetrahedron() {
        let tetrahedron = Simplex::new(
            [0.1, 0.0, 0.2],
            [[1.2, 0.1, 0.0], [0.3, 0.9, 0.1], [0.2, 0.4, 1.1]],
        );
        let x = Vector3::new(0.4, 0.3, 0.3);
        let volume = tetrahedron.signed_measure();
        let weights = tetrahedron.barycentric_map().unwrap().coordinates(&x);

        let rotation = Rotation3::from_euler_angles(0.3, -1.1, 2.0);
        let shift = Vector3::new(5.0, -2.0, 7.0);
        for scale in [0.01, 1.0, 100.0] {
            let motion = |x: Vector3<f64>| rotation * x * scale + shift;
            let map = mapped(&tetrahedron, motion).barycentric_map().unwrap();
            let moved = map.coordinates(&motion(x));
            assert!(close(map.signed_measure() / scale.powi(3), volume, 1e-12));
            assert!((moved.others - weights.others).amax() < 1e-12);
            assert!(close(moved.first, weights.first, 1e-12));
        }
    }

    // ── Orientation ──────────────────────────────────────────────────────────

    #[test]
    fn exchanging_two_vertices_inverts_the_element() {
        let tetrahedron = reference_tetrahedron();
        let mut inverted = tetrahedron;
        inverted.others.swap_columns(0, 1);
        assert_eq!(inverted.signed_measure(), -tetrahedron.signed_measure());

        // The weights do not depend on the orientation.
        let x = Vector3::new(0.125, 0.25, 0.5);
        let weights = inverted.barycentric_map().unwrap().coordinates(&x);
        assert_eq!(weights.others, Vector3::new(0.25, 0.125, 0.5));
    }

    #[test]
    fn a_flat_element_has_no_map() {
        let flat = Simplex::new([0.0, 0.0], [[1.0, 1.0], [2.0, 2.0]]);
        assert_eq!(flat.signed_measure(), 0.0);
        assert!(flat.barycentric_map().is_none());

        let not_finite = Simplex::new([f64::NAN], [[1.0]]);
        assert!(not_finite.barycentric_map().is_none());
    }

    // ── Point location ───────────────────────────────────────────────────────

    #[test]
    fn a_point_is_located_with_the_boundary_included() {
        let map = reference_triangle().barycentric_map().unwrap();
        let inside = |x, y, tolerance| map.coordinates(&Vector2::new(x, y)).are_inside(tolerance);
        for (x, y) in [(0.25, 0.25), (0.0, 0.0), (1.0, 0.0), (0.5, 0.5), (0.0, 0.5)] {
            assert!(inside(x, y, 0.0), "({x}, {y})");
        }
        // Beyond each side in turn.
        for (x, y) in [(0.75, 0.5), (-0.25, 0.5), (0.5, -0.25)] {
            assert!(!inside(x, y, 0.0), "({x}, {y})");
        }
        assert!(!inside(0.5, -1e-13, 0.0) && inside(0.5, -1e-13, 1e-12));
        assert!(!inside(f64::NAN, 0.0, 1.0));
    }

    // ── Homogeneous coordinates ──────────────────────────────────────────────

    /// Measure and weights against the determinant and the inverse of the
    /// homogeneous matrix, `(-1)^D · D!` apart.
    macro_rules! check_against_homogeneous {
        ($simplex:expr, $x:expr, $signed_factorial:expr) => {{
            let (simplex, x) = ($simplex, $x);
            let matrix = simplex.homogeneous_matrix();
            let map = simplex.barycentric_map().unwrap();
            assert!(matrix.row(matrix.nrows() - 1).iter().all(|&w| w == 1.0));
            assert!(close(
                simplex.signed_measure(),
                matrix.determinant() / $signed_factorial,
                1e-14
            ));
            assert!(close(map.signed_measure(), simplex.signed_measure(), 1e-15));

            let weights = matrix.try_inverse().unwrap() * x.push(1.0);
            let coordinates = map.coordinates(&x);
            assert!(close(coordinates.first, weights[0], 1e-14));
            for k in 0..x.len() {
                assert!(close(coordinates.others[k], weights[k + 1], 1e-14));
            }
        }};
    }

    #[test]
    fn the_edges_agree_with_the_homogeneous_matrix() {
        check_against_homogeneous!(
            Simplex::new([0.3], [[1.1]]),
            SVector::<f64, 1>::from([0.7]),
            -1.0
        );
        check_against_homogeneous!(
            Simplex::new([0.1, 0.2], [[1.3, 0.4], [0.5, 1.7]]),
            Vector2::new(0.6, 0.7),
            2.0
        );
        check_against_homogeneous!(
            Simplex::new(
                [0.1, 0.0, 0.2],
                [[1.2, 0.1, 0.0], [0.3, 0.9, 0.1], [0.2, 0.4, 1.1]]
            ),
            Vector3::new(0.4, 0.3, 0.3),
            -6.0
        );
    }

    // ── Elements of a mesh ───────────────────────────────────────────────────

    #[test]
    fn an_element_is_read_in_the_order_of_its_nodes() {
        let mesh = ElementCloud {
            nodes: NodeCoordinates::new([[9.0, 9.0], [0.0, 1.0], [0.0, 0.0], [2.0, 0.0]]),
            elements: vec![vec![2, 3, 1], vec![2, 1, 3], vec![0, 1, 2, 3]],
        };
        assert_eq!(
            Simplex::of_element(&mesh, 0).unwrap(),
            Simplex::new([0.0, 0.0], [[2.0, 0.0], [0.0, 1.0]])
        );
        let inverted: Simplex<2> = Simplex::of_element(&mesh, 1).unwrap();
        assert_eq!(inverted.signed_measure(), -1.0);

        // Four nodes, then the wrong dimension.
        let mesh: &dyn FiniteElementMesh = &mesh;
        assert!(matches!(
            Simplex::<2>::of_element(mesh, 2),
            Err(OxiflowError::InvalidDomain(_))
        ));
        assert!(matches!(
            Simplex::<3>::of_element(mesh, 2),
            Err(OxiflowError::InvalidDomain(_))
        ));
    }
}
