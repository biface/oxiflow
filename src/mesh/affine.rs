//! # Module `mesh::affine`
//!
//! Affine transformations of a geometry: translation, rotation, scaling and
//! their compositions ([DA-049](https://github.com/biface/oxiflow/issues/150),
//! [#236](https://github.com/biface/oxiflow/issues/236)).
//!
//! In homogeneous coordinates, a transformation is one matrix, which moves a
//! point (`w = 1`) and turns a direction (`w = 0`) without translating it:
//!
//! $$\begin{pmatrix} A & b \\\\ 0 & 1 \end{pmatrix}
//! \begin{pmatrix} x \\\\ w \end{pmatrix}$$
//!
//! [`AffineTransformation`] holds `A` and `b`. The last row is known in
//! advance, as is the `w` of a point or of a direction: neither is stored or
//! multiplied (INV-9,
//! [DQ-078](https://github.com/biface/oxiflow/issues/252)), and which of the
//! two is meant is the choice of the method.

use nalgebra::{Matrix2, Matrix3, Matrix4, Rotation2, Rotation3, SMatrix, SVector, Unit, Vector3};

/// The transformation `x ↦ A·x + b` of a space of dimension `D`.
///
/// A determinant of `A` that is negative (a reflection) inverts the elements
/// of a mesh; a zero one flattens them.
///
/// # Examples
///
/// ```rust
/// use nalgebra::Vector2;
/// use oxiflow::mesh::AffineTransformation;
///
/// // Twice as large, then moved.
/// let motion = AffineTransformation::scaling([2.0, 2.0].into())
///     .then(&AffineTransformation::translation([1.0, 0.0].into()));
///
/// let x = Vector2::new(1.0, 3.0);
/// assert_eq!(motion.apply_to_point(&x), Vector2::new(3.0, 6.0));
/// assert_eq!(motion.apply_to_direction(&x), Vector2::new(2.0, 6.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineTransformation<const D: usize> {
    linear: SMatrix<f64, D, D>,
    translation: SVector<f64, D>,
}

impl<const D: usize> AffineTransformation<D> {
    /// The transformation `x ↦ linear·x + translation`.
    pub fn new(linear: SMatrix<f64, D, D>, translation: SVector<f64, D>) -> Self {
        Self {
            linear,
            translation,
        }
    }

    /// The translation by `offset`.
    pub fn translation(offset: SVector<f64, D>) -> Self {
        Self::new(SMatrix::identity(), offset)
    }

    /// The scaling by one factor per axis, from the origin.
    pub fn scaling(factors: SVector<f64, D>) -> Self {
        Self::new(SMatrix::from_diagonal(&factors), SVector::zeros())
    }

    /// The same transformation with the point `centre` in place of the
    /// origin: a rotation or a scaling about `centre`.
    pub fn about(&self, centre: &SVector<f64, D>) -> Self {
        Self::new(
            self.linear,
            self.translation + centre - self.linear * centre,
        )
    }

    /// This transformation, followed by `next`.
    pub fn then(&self, next: &Self) -> Self {
        Self::new(
            next.linear * self.linear,
            next.apply_to_point(&self.translation),
        )
    }

    /// Image `A·x + b` of a point.
    pub fn apply_to_point(&self, x: &SVector<f64, D>) -> SVector<f64, D> {
        self.linear * x + self.translation
    }

    /// Image `A·v` of a direction: a displacement or an edge, which a
    /// translation does not change.
    ///
    /// Not for a normal: it follows the inverse transpose of `A`, equal to
    /// `A` for a rotation only.
    pub fn apply_to_direction(&self, v: &SVector<f64, D>) -> SVector<f64, D> {
        self.linear * v
    }
}

impl AffineTransformation<2> {
    /// The counterclockwise rotation by `angle` radians about the origin.
    pub fn rotation(angle: f64) -> Self {
        Self::new(Rotation2::new(angle).into_inner(), SVector::zeros())
    }
}

impl AffineTransformation<3> {
    /// The rotation by `angle` radians about `axis`, through the origin,
    /// counterclockwise seen from the tip of the axis.
    pub fn rotation(axis: &Unit<Vector3<f64>>, angle: f64) -> Self {
        Self::new(
            Rotation3::from_axis_angle(axis, angle).into_inner(),
            SVector::zeros(),
        )
    }
}

/// `homogeneous_matrix` for one dimension: the size `D + 1` of the result
/// cannot be written from `D` in stable Rust.
macro_rules! homogeneous_matrix {
    ($dimension:literal, $matrix:ident) => {
        impl AffineTransformation<$dimension> {
            /// The matrix of the transformation in homogeneous coordinates,
            /// with its last row `0 … 0 1`.
            pub fn homogeneous_matrix(&self) -> $matrix<f64> {
                let mut matrix = $matrix::identity();
                matrix
                    .fixed_view_mut::<$dimension, $dimension>(0, 0)
                    .copy_from(&self.linear);
                matrix
                    .fixed_view_mut::<$dimension, 1>(0, $dimension)
                    .copy_from(&self.translation);
                matrix
            }
        }
    };
}

homogeneous_matrix!(1, Matrix2);
homogeneous_matrix!(2, Matrix3);
homogeneous_matrix!(3, Matrix4);

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use nalgebra::Vector2;

    use super::*;

    fn turned() -> AffineTransformation<3> {
        AffineTransformation::<3>::rotation(&Unit::new_normalize(Vector3::new(1.0, 2.0, -1.0)), 0.8)
            .then(&AffineTransformation::scaling([2.0, 0.5, 3.0].into()))
            .then(&AffineTransformation::translation([1.0, -4.0, 0.3].into()))
    }

    #[test]
    fn a_translation_moves_points_and_not_directions() {
        let offset = Vector2::new(3.0, -1.0);
        let motion = AffineTransformation::translation(offset);
        let x = Vector2::new(0.1, 0.2);
        assert_eq!(motion.apply_to_point(&x), x + offset);
        assert_eq!(motion.apply_to_direction(&x), x);
    }

    #[test]
    fn rotations_are_counterclockwise() {
        let image = AffineTransformation::<2>::rotation(FRAC_PI_2).apply_to_point(&Vector2::x());
        assert!((image - Vector2::y()).amax() < 1e-15);

        let quarter = AffineTransformation::<3>::rotation(&Vector3::z_axis(), FRAC_PI_2);
        assert!((quarter.apply_to_point(&Vector3::x()) - Vector3::y()).amax() < 1e-15);
        assert!((quarter.apply_to_point(&Vector3::y()) + Vector3::x()).amax() < 1e-15);
        assert_eq!(quarter.apply_to_point(&Vector3::z()), Vector3::z());
    }

    #[test]
    fn a_transformation_about_a_point_leaves_it_in_place() {
        let centre = Vector2::new(2.0, 1.0);
        let scaling = AffineTransformation::scaling([4.0, 0.5].into()).about(&centre);
        assert_eq!(scaling.apply_to_point(&centre), centre);
        assert_eq!(
            scaling.apply_to_point(&Vector2::new(3.0, 3.0)),
            Vector2::new(6.0, 2.0)
        );
    }

    #[test]
    fn composition_applies_in_order() {
        let scaling = AffineTransformation::scaling([2.0].into());
        let shift = AffineTransformation::translation([1.0].into());
        let x = SVector::from([3.0]);
        assert_eq!(scaling.then(&shift).apply_to_point(&x)[0], 7.0);
        assert_eq!(shift.then(&scaling).apply_to_point(&x)[0], 8.0);
    }

    // ── Homogeneous coordinates ──────────────────────────────────────────────

    #[test]
    fn the_homogeneous_matrix_carries_a_and_b() {
        let line = AffineTransformation::new([[2.0]].into(), [5.0].into());
        assert_eq!(line.homogeneous_matrix(), Matrix2::new(2.0, 5.0, 0.0, 1.0));

        let plane = AffineTransformation::new(Matrix2::new(1.0, 2.0, 3.0, 4.0), [5.0, 6.0].into());
        assert_eq!(
            plane.homogeneous_matrix(),
            Matrix3::new(1.0, 2.0, 5.0, 3.0, 4.0, 6.0, 0.0, 0.0, 1.0)
        );
    }

    #[test]
    fn composition_is_the_product_of_the_homogeneous_matrices() {
        let first = turned();
        let second = AffineTransformation::<3>::rotation(&Vector3::x_axis(), -1.3)
            .about(&Vector3::new(0.4, 0.5, 0.6));
        let composed = first.then(&second).homogeneous_matrix();
        let product = second.homogeneous_matrix() * first.homogeneous_matrix();
        assert!((composed - product).amax() < 1e-14);
    }

    #[test]
    fn points_and_directions_are_the_homogeneous_products() {
        let (motion, x) = (turned(), Vector3::new(0.7, -0.2, 1.9));
        let matrix = motion.homogeneous_matrix();
        let point = motion.apply_to_point(&x).push(1.0);
        let direction = motion.apply_to_direction(&x).push(0.0);
        assert!((matrix * x.push(1.0) - point).amax() < 1e-14);
        assert!((matrix * x.push(0.0) - direction).amax() < 1e-14);
    }
}
