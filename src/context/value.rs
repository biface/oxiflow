//! # Module `context::value`
//!
//! Typed values carried by the compute context ([DD-003](https://github.com/biface/oxiflow/issues/3), issue [#27](https://github.com/biface/oxiflow/issues/27)).
//!
//! ## Two orthogonal axes
//!
//! `ContextValue` is structured along two independent axes:
//!
//! - **Rank** (algebraic): scalar (rank 0), vector (rank 1), matrix (rank 2 tensor).
//! - **Distribution**: pointwise algebraic object vs. nodal field (one value per mesh node).
//!
//! ## Reserved variants (v0.14.0 (J14), [DD-057](https://github.com/biface/oxiflow/issues/159))
//!
//! `Tensor4` (rank-4 tensor C_ijkl) and `TensorField` (rank-2 tensor per node) are
//! deliberately absent. They require `DiscreteOperator` (INV-2, J5) for covariant
//! transformation semantics and will be added at v0.14.0 (J14) ([DD-057](https://github.com/biface/oxiflow/issues/159)). Tensors of rank > 4 are out of
//! scope for all target physics; extension for third-party frameworks follows INV-4.
//!
//! ## Distinction from `PhysicalData`
//!
//! `PhysicalData` is the primary field `u` discretised on the mesh — a dimensionality-
//! based array container with no tensor semantics. `ContextValue` holds coefficients,
//! parameters and derived quantities consumed by physical models during time integration.

use std::borrow::Cow;

use nalgebra::{DMatrix, DVector};

use crate::context::error::OxiflowError;

/// Typed value of a context variable.
///
/// # Pointwise algebraic objects
///
/// | Variant | Rank | Example |
/// |---------|------|---------|
/// | `Scalar` | 0 | time, axial dispersion coefficient D_ax |
/// | `Boolean` | — | convergence flag, saturation condition |
/// | `Vector` | 1 | velocity at a point, pointwise gradient |
/// | `Matrix` | 2 | diffusion tensor D_ij, stress tensor σ_ij |
///
/// # Nodal fields
///
/// | Variant | Content | Example |
/// |---------|---------|---------|
/// | `ScalarField` | `DVector` — one scalar per node | porosity(x), T(x) |
/// | `VectorField` | `DMatrix` — n_nodes × d | velocity field u(x,y), d species per node |
///
/// # Reserved (v0.14.0 (J14), [DD-057](https://github.com/biface/oxiflow/issues/159) — requires INV-2 / DiscreteOperator)
///
/// ```text
/// // Tensor4(Array4<f64>)  — rank-4 tensor C_ijkl (elastic stiffness)
/// // TensorField(...)      — rank-2 tensor per node D_ij(x)
/// // Tensors of rank > 4 are out of scope; extension via INV-4 for third-party frameworks.
/// ```
///
/// # Examples
///
/// ```rust
/// use oxiflow::context::value::ContextValue;
/// use nalgebra::DVector;
///
/// let t   = ContextValue::Scalar(1.5);
/// let flag = ContextValue::Boolean(false);
/// let field = ContextValue::ScalarField(DVector::from_vec(vec![0.1, 0.2, 0.3]));
///
/// assert_eq!(t.as_scalar().unwrap(), 1.5);
/// assert!(!field.as_scalar_field().unwrap().is_empty());
/// ```
// GPU-READY: bytemuck::Pod candidate (DA-026 INV-GPU-5) — pending v0.8.0 (J8),
// for the `Vector`/`Matrix`/`ScalarField`/`VectorField` variants specifically;
// `Scalar`/`Boolean` are trivially Pod-compatible, the enum discriminant is
// the actual blocker for a direct `derive(Pod)` and will need to be resolved
// at upload-boundary design time (DT-045), not before.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ContextValue {
    // ── Pointwise algebraic objects ───────────────────────────────────────────
    /// Rank-0 scalar: time, step size, uniform coefficient.
    Scalar(f64),

    /// Logical flag: convergence condition, saturation state.
    Boolean(bool),

    /// Rank-1 vector: pointwise velocity, pointwise gradient.
    Vector(DVector<f64>),

    /// Rank-2 tensor: diffusion tensor D_ij, stress σ_ij, permeability K_ij.
    ///
    /// Covariant transformation is the caller's responsibility
    /// via `DiscreteOperator` (INV-2, v0.14.0 (J14), [DD-057](https://github.com/biface/oxiflow/issues/159)):
    ///
    /// $$D'_{ij} = J_{ik}\,D_{kl}\,J_{jl}^{\top}$$
    ///
    /// This variant stores components in the current reference frame only.
    ///
    /// Memory layout: `DMatrix<f64>` is **column-major** (nalgebra default,
    /// Fortran order) — [DA-026](https://github.com/biface/oxiflow/issues/73) INV-GPU-4. WGSL (the `wgpu` shader language)
    /// is row-major; any transposition is resolved at the future GPU upload
    /// boundary, never in this type.
    Matrix(DMatrix<f64>),

    // ── Nodal fields ──────────────────────────────────────────────────────────
    /// One scalar value per mesh node: porosity(x), temperature field T(x).
    ///
    /// Length equals the number of degrees of freedom (`Mesh::n_dof()`).
    ScalarField(DVector<f64>),

    /// `d` values per mesh node, stored as an `n_nodes × d` matrix.
    ///
    /// Row `i` holds the values at node `i`. The `d` columns are either
    /// the components of a vector quantity (`d` is then the spatial
    /// dimension, as for a velocity field) or `d` unknowns carried by each
    /// node, unrelated to the mesh dimension: two species on a 1D mesh give
    /// `d = 2` ([#192](https://github.com/biface/oxiflow/issues/192)). Dimensions (`n_nodes`, `d`) are available via
    /// `DMatrix::nrows()`/`ncols()` ([DA-026](https://github.com/biface/oxiflow/issues/73) INV-GPU-2).
    ///
    /// Memory layout: `DMatrix<f64>` is **column-major** (nalgebra default,
    /// Fortran order) — [DA-026](https://github.com/biface/oxiflow/issues/73) INV-GPU-4. WGSL (the `wgpu` shader language)
    /// is row-major; any transposition is resolved at the future GPU upload
    /// boundary, never in this type.
    VectorField(DMatrix<f64>),

    /// The fields of a model that defines several of them
    /// ([`PhysicalModel::fields`](crate::model::PhysicalModel::fields)), in
    /// the order of their definitions
    /// ([DA-074](https://github.com/biface/oxiflow/issues/233), item 4).
    ///
    /// Each element is a `ScalarField` or a `VectorField`, without nesting,
    /// with one row per unknown of the support of that field: the fields may
    /// have different lengths. A state of one field stays a plain
    /// `ScalarField` or `VectorField`.
    ///
    /// Memory layout: each field is contiguous
    /// ([DA-026](https://github.com/biface/oxiflow/issues/73) INV-GPU-1);
    /// the state as a whole is not, and goes to a GPU one field at a time.
    Fields(Vec<ContextValue>),
    // Reserved for v0.14.0 (J14) (DD-057) — requires DiscreteOperator (INV-2):
    // Tensor4(ndarray::Array4<f64>)  — rank-4 tensor C_ijkl
    // TensorField(...)               — rank-2 tensor per node D_ij(x)
    // Rank > 4: out of scope; extension via INV-4 for third-party frameworks.
}

impl ContextValue {
    // ── Variant name (used in TypeMismatch errors) ────────────────────────────

    /// Returns the variant name as a static string.
    ///
    /// Used to build `OxiflowError::TypeMismatch` messages.
    pub fn variant_name(&self) -> &'static str {
        match self {
            Self::Scalar(_) => "Scalar",
            Self::Boolean(_) => "Boolean",
            Self::Vector(_) => "Vector",
            Self::Matrix(_) => "Matrix",
            Self::ScalarField(_) => "ScalarField",
            Self::VectorField(_) => "VectorField",
            Self::Fields(_) => "Fields",
            // v0.14.0 variants (Tensor4, TensorField, DD-057) return their name when added
            #[allow(unreachable_patterns)]
            _ => "Unknown",
        }
    }

    // ── Pointwise accessors ───────────────────────────────────────────────────

    /// Unwraps the inner `f64` of a `Scalar` variant.
    ///
    /// # Errors
    ///
    /// Returns `OxiflowError::TypeMismatch` if the variant is not `Scalar`.
    pub fn as_scalar(&self) -> Result<f64, OxiflowError> {
        match self {
            Self::Scalar(v) => Ok(*v),
            other => Err(OxiflowError::TypeMismatch {
                expected: "Scalar",
                actual: other.variant_name(),
            }),
        }
    }

    /// Unwraps the inner `bool` of a `Boolean` variant.
    ///
    /// # Errors
    ///
    /// Returns `OxiflowError::TypeMismatch` if the variant is not `Boolean`.
    pub fn as_bool(&self) -> Result<bool, OxiflowError> {
        match self {
            Self::Boolean(v) => Ok(*v),
            other => Err(OxiflowError::TypeMismatch {
                expected: "Boolean",
                actual: other.variant_name(),
            }),
        }
    }

    /// Borrows the inner `DVector` of a `Vector` variant.
    ///
    /// # Errors
    ///
    /// Returns `OxiflowError::TypeMismatch` if the variant is not `Vector`.
    pub fn as_vector(&self) -> Result<&DVector<f64>, OxiflowError> {
        match self {
            Self::Vector(v) => Ok(v),
            other => Err(OxiflowError::TypeMismatch {
                expected: "Vector",
                actual: other.variant_name(),
            }),
        }
    }

    /// Borrows the inner `DMatrix` of a `Matrix` variant.
    ///
    /// # Errors
    ///
    /// Returns `OxiflowError::TypeMismatch` if the variant is not `Matrix`.
    pub fn as_matrix(&self) -> Result<&DMatrix<f64>, OxiflowError> {
        match self {
            Self::Matrix(m) => Ok(m),
            other => Err(OxiflowError::TypeMismatch {
                expected: "Matrix",
                actual: other.variant_name(),
            }),
        }
    }

    // ── Nodal field accessors ─────────────────────────────────────────────────

    /// Borrows the inner `DVector` of a `ScalarField` variant.
    ///
    /// # Errors
    ///
    /// Returns `OxiflowError::TypeMismatch` if the variant is not `ScalarField`.
    pub fn as_scalar_field(&self) -> Result<&DVector<f64>, OxiflowError> {
        match self {
            Self::ScalarField(v) => Ok(v),
            other => Err(OxiflowError::TypeMismatch {
                expected: "ScalarField",
                actual: other.variant_name(),
            }),
        }
    }

    /// Mutably borrows the inner `DVector` of a `ScalarField` variant.
    ///
    /// Required by [`BoundaryCondition::apply`](crate::boundary::BoundaryCondition::apply),
    /// which enforces a constraint in-place on the state vector.
    ///
    /// # Errors
    ///
    /// Returns `OxiflowError::TypeMismatch` if the variant is not `ScalarField`.
    pub fn as_scalar_field_mut(&mut self) -> Result<&mut DVector<f64>, OxiflowError> {
        match self {
            Self::ScalarField(v) => Ok(v),
            other => Err(OxiflowError::TypeMismatch {
                expected: "ScalarField",
                actual: other.variant_name(),
            }),
        }
    }

    /// Borrows the inner `DMatrix` of a `VectorField` variant.
    ///
    /// Rows correspond to nodes, columns to spatial dimensions.
    ///
    /// # Errors
    ///
    /// Returns `OxiflowError::TypeMismatch` if the variant is not `VectorField`.
    pub fn as_vector_field(&self) -> Result<&DMatrix<f64>, OxiflowError> {
        match self {
            Self::VectorField(m) => Ok(m),
            other => Err(OxiflowError::TypeMismatch {
                expected: "VectorField",
                actual: other.variant_name(),
            }),
        }
    }

    /// Borrows the fields of a `Fields`, in the order of their definitions.
    ///
    /// # Errors
    ///
    /// Returns `OxiflowError::TypeMismatch` for every other variant.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use nalgebra::DVector;
    /// use oxiflow::context::ContextValue;
    ///
    /// let state = ContextValue::Fields(vec![
    ///     ContextValue::ScalarField(DVector::zeros(5)), // pressure, on the nodes
    ///     ContextValue::ScalarField(DVector::zeros(4)), // velocity, on the midpoints
    /// ]);
    /// let [pressure, velocity] = state.as_fields()? else { unreachable!() };
    /// assert_eq!(pressure.as_scalar_field()?.len(), 5);
    /// assert_eq!(velocity.as_scalar_field()?.len(), 4);
    /// # Ok::<(), oxiflow::context::OxiflowError>(())
    /// ```
    pub fn as_fields(&self) -> Result<&[ContextValue], OxiflowError> {
        match self {
            Self::Fields(fields) => Ok(fields),
            other => Err(OxiflowError::TypeMismatch {
                expected: "Fields",
                actual: other.variant_name(),
            }),
        }
    }

    /// Extracts a single per-node scalar field to run stencil math against,
    /// whether stored directly (`ScalarField`, `component` must be `None`)
    /// or as one column of a per-node `VectorField` (`component` must be
    /// `Some(i)`, one column per component -- see `VectorField`'s own
    /// docs on row/column layout).
    ///
    /// This is the shared entry point for any calculator that operates
    /// node-by-node on one field at a time: `FDGradientCalculator` and
    /// `FDLaplacianCalculator` both go through it, so a future
    /// per-component calculator does too, rather than re-deriving the same
    /// match independently.
    ///
    /// Returns `Cow` rather than an owned `DVector`: the `ScalarField`
    /// case borrows for free (this is the path every existing caller
    /// before [#138](https://github.com/biface/oxiflow/issues/138) uses -- an unconditional clone here would have added a
    /// full-length copy to every calculator call, on top of the stencil
    /// computation itself. Measured directly: at n=1,000,000, cloning a
    /// buffer this size costs ~650µs, comparable to the ~950µs the
    /// Laplacian stencil itself took at that size in the v0.9.0
    /// measurements ([#53](https://github.com/biface/oxiflow/issues/53)) -- close to doubling each of them). Only the
    /// `VectorField` column-extraction case actually copies, since
    /// `compute_from_dx` and friends take `&DVector<f64>` specifically,
    /// not a slice. The column is contiguous, so it is copied as one block.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::PreconditionFailed` if `component` is `Some(_)` for
    ///   a `ScalarField` (mono-component; pass `None`), if `component` is
    ///   `None` for a `VectorField` (a component index is required), or if
    ///   the given component index is out of bounds for the `VectorField`.
    /// - `OxiflowError::TypeMismatch` if the variant is neither
    ///   `ScalarField` nor `VectorField`.
    pub fn scalar_component(
        &self,
        component: Option<usize>,
    ) -> Result<Cow<'_, DVector<f64>>, OxiflowError> {
        match (self, component) {
            (Self::ScalarField(v), None) => Ok(Cow::Borrowed(v)),
            (Self::ScalarField(_), Some(c)) => Err(OxiflowError::PreconditionFailed {
                context: "ContextValue::scalar_component",
                message: format!(
                    "component index {c} was given but the field is a plain ScalarField \
                     (mono-component) -- pass None"
                ),
            }),
            (Self::VectorField(m), Some(c)) => {
                if c >= m.ncols() {
                    return Err(OxiflowError::PreconditionFailed {
                        context: "ContextValue::scalar_component",
                        message: format!(
                            "component index {c} out of bounds for VectorField with {} columns",
                            m.ncols()
                        ),
                    });
                }
                // Column-major storage: the column is one slice, copied as a
                // block. `into_owned` would go through it value by value.
                Ok(Cow::Owned(DVector::from_column_slice(
                    m.column(c).as_slice(),
                )))
            }
            (Self::VectorField(_), None) => Err(OxiflowError::PreconditionFailed {
                context: "ContextValue::scalar_component",
                message: "state is a multi-component VectorField -- a component index is \
                          required (pass Some(i)), None only fits ScalarField"
                    .to_string(),
            }),
            (other, _) => Err(OxiflowError::TypeMismatch {
                expected: "ScalarField or VectorField",
                actual: other.variant_name(),
            }),
        }
    }

    /// Computes `self + dt * other`, handling `ScalarField` and
    /// `VectorField` uniformly.
    ///
    /// The `u + dt·du/dt` update of `ForwardEulerSolver`. Generalizes the
    /// same way [`Self::scalar_component`] did for calculator input
    /// extraction, but for the solver's own state-update arithmetic. It is
    /// the one-term case of the crate's internal linear combination of
    /// states, which the multi-stage integrators use ([#192](https://github.com/biface/oxiflow/issues/192)).
    ///
    /// # Errors
    ///
    /// - `OxiflowError::TypeMismatch` if `self` and `other` are different
    ///   variants, or neither is `ScalarField`/`VectorField`.
    /// - `OxiflowError::InvalidDomain` if their shapes don't match (length
    ///   for `ScalarField`, `(rows, cols)` for `VectorField`).
    pub fn add_scaled(&self, dt: f64, other: &ContextValue) -> Result<ContextValue, OxiflowError> {
        self.linear_combination(&[(dt, other)])
    }

    /// Computes `self + Σ cᵢ · termᵢ` for `ScalarField` and `VectorField`
    /// states — the state algebra of every time integrator (Runge–Kutta
    /// stages, θ-method and BDF2 predictors), kept in one place instead of
    /// repeated per method ([#192](https://github.com/biface/oxiflow/issues/192)).
    ///
    /// Terms are accumulated in order, each as `acc ← acc + cᵢ·termᵢ`, so
    /// `u.linear_combination(&[(dt, du)])` is bit-identical to `u + du * dt`.
    /// An empty `terms` returns a copy of `self`.
    ///
    /// Crate-internal for now: it may become public once the state algebra
    /// is settled by the finite-element work ([#150](https://github.com/biface/oxiflow/issues/150)).
    ///
    /// # Errors
    ///
    /// - `OxiflowError::TypeMismatch` if a term is not the same variant as
    ///   `self`, or `self` is neither `ScalarField` nor `VectorField`.
    /// - `OxiflowError::InvalidDomain` if a term's shape differs from
    ///   `self` (length for `ScalarField`, `(rows, cols)` for `VectorField`).
    pub(crate) fn linear_combination(
        &self,
        terms: &[(f64, &ContextValue)],
    ) -> Result<ContextValue, OxiflowError> {
        match self {
            Self::ScalarField(_) | Self::VectorField(_) | Self::Fields(_) => {
                self.clone().accumulate(terms, 0)
            }
            other => Err(other.not_a_state()),
        }
    }

    /// Computes `Σ cᵢ · termᵢ` for `ScalarField` and `VectorField` terms,
    /// without a base state: the error estimate of an embedded Runge–Kutta
    /// pair is the typical use ([#192](https://github.com/biface/oxiflow/issues/192)).
    ///
    /// The first term is scaled, then the others are accumulated in order
    /// as in [`Self::linear_combination`], so the result is bit-identical
    /// to `k₁ * c₁ + k₂ * c₂ + …` written with `DVector` arithmetic.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::PreconditionFailed` if `terms` is empty.
    /// - `OxiflowError::TypeMismatch` / `InvalidDomain` as for
    ///   [`Self::linear_combination`], against the first term.
    pub(crate) fn weighted_sum(
        terms: &[(f64, &ContextValue)],
    ) -> Result<ContextValue, OxiflowError> {
        let Some((&(coefficient, first), rest)) = terms.split_first() else {
            return Err(OxiflowError::PreconditionFailed {
                context: "ContextValue::weighted_sum",
                message: "at least one term is required".to_string(),
            });
        };
        first.scaled(coefficient)?.accumulate(rest, 1)
    }

    /// `coefficient · self`, field by field.
    fn scaled(&self, coefficient: f64) -> Result<ContextValue, OxiflowError> {
        match self {
            Self::ScalarField(v) => Ok(Self::ScalarField(v * coefficient)),
            Self::VectorField(m) => Ok(Self::VectorField(m * coefficient)),
            Self::Fields(fields) => fields
                .iter()
                .map(|field| field.scaled(coefficient))
                .collect::<Result<_, _>>()
                .map(Self::Fields),
            other => Err(other.not_a_state()),
        }
    }

    /// Adds `Σ cᵢ · termᵢ` to `self` in place, in order. `first_index` is
    /// the position of `terms[0]` in the caller's list, for error messages.
    fn accumulate(
        mut self,
        terms: &[(f64, &ContextValue)],
        first_index: usize,
    ) -> Result<ContextValue, OxiflowError> {
        for (offset, &(coefficient, term)) in terms.iter().enumerate() {
            self.add_term(coefficient, term, first_index + offset)?;
        }
        Ok(self)
    }

    /// Adds `coefficient · term` to `self` in place, field by field.
    /// `index` is the position of `term` in the caller's list.
    fn add_term(
        &mut self,
        coefficient: f64,
        term: &ContextValue,
        index: usize,
    ) -> Result<(), OxiflowError> {
        match (self, term) {
            (Self::ScalarField(acc), Self::ScalarField(v)) => {
                if v.len() != acc.len() {
                    return Err(OxiflowError::InvalidDomain(format!(
                        "state length {} != length {} of term {index}",
                        acc.len(),
                        v.len()
                    )));
                }
                acc.zip_apply(v, |a, b| *a += coefficient * b);
            }
            (Self::VectorField(acc), Self::VectorField(v)) => {
                if v.shape() != acc.shape() {
                    return Err(OxiflowError::InvalidDomain(format!(
                        "state shape {:?} != shape {:?} of term {index}",
                        acc.shape(),
                        v.shape()
                    )));
                }
                acc.zip_apply(v, |a, b| *a += coefficient * b);
            }
            (Self::Fields(acc), Self::Fields(fields)) => {
                if fields.len() != acc.len() {
                    return Err(OxiflowError::InvalidDomain(format!(
                        "the state has {} fields, term {index} has {}",
                        acc.len(),
                        fields.len()
                    )));
                }
                for (acc, field) in acc.iter_mut().zip(fields) {
                    acc.add_term(coefficient, field, index)?;
                }
            }
            (state @ (Self::ScalarField(_) | Self::VectorField(_) | Self::Fields(_)), term) => {
                return Err(OxiflowError::TypeMismatch {
                    expected: state.variant_name(),
                    actual: term.variant_name(),
                })
            }
            (state, _) => return Err(state.not_a_state()),
        }
        Ok(())
    }

    /// `TypeMismatch` for a value that is not a state an integrator can
    /// combine.
    fn not_a_state(&self) -> OxiflowError {
        OxiflowError::TypeMismatch {
            expected: "ScalarField, VectorField or Fields",
            actual: self.variant_name(),
        }
    }

    // ── Type predicates ───────────────────────────────────────────────────────

    /// Returns `true` if this is a `Scalar`.
    pub fn is_scalar(&self) -> bool {
        matches!(self, Self::Scalar(_))
    }
    /// Returns `true` if this is a `Boolean`.
    pub fn is_bool(&self) -> bool {
        matches!(self, Self::Boolean(_))
    }
    /// Returns `true` if this is a `Vector`.
    pub fn is_vector(&self) -> bool {
        matches!(self, Self::Vector(_))
    }
    /// Returns `true` if this is a `Matrix`.
    pub fn is_matrix(&self) -> bool {
        matches!(self, Self::Matrix(_))
    }
    /// Returns `true` if this is a `ScalarField`.
    pub fn is_scalar_field(&self) -> bool {
        matches!(self, Self::ScalarField(_))
    }
    /// Returns `true` if this is a `VectorField`.
    pub fn is_vector_field(&self) -> bool {
        matches!(self, Self::VectorField(_))
    }
    /// Returns `true` if this is a `Fields`.
    pub fn is_fields(&self) -> bool {
        matches!(self, Self::Fields(_))
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};

    // ── Helpers ───────────────────────────────────────────────────────────────

    fn scalar() -> ContextValue {
        ContextValue::Scalar(std::f64::consts::PI)
    }
    fn boolean() -> ContextValue {
        ContextValue::Boolean(true)
    }
    fn vector() -> ContextValue {
        ContextValue::Vector(DVector::from_vec(vec![1.0, 2.0, 3.0]))
    }
    fn matrix() -> ContextValue {
        ContextValue::Matrix(DMatrix::from_element(2, 2, 1.0))
    }
    fn scalar_field() -> ContextValue {
        ContextValue::ScalarField(DVector::from_vec(vec![0.1, 0.2]))
    }
    fn vector_field() -> ContextValue {
        ContextValue::VectorField(DMatrix::from_element(3, 2, 0.5))
    }

    fn all_variants() -> Vec<ContextValue> {
        vec![
            scalar(),
            boolean(),
            vector(),
            matrix(),
            scalar_field(),
            vector_field(),
        ]
    }

    // ── variant_name ─────────────────────────────────────────────────────────

    #[test]
    fn variant_names_are_correct() {
        assert_eq!(scalar().variant_name(), "Scalar");
        assert_eq!(boolean().variant_name(), "Boolean");
        assert_eq!(vector().variant_name(), "Vector");
        assert_eq!(matrix().variant_name(), "Matrix");
        assert_eq!(scalar_field().variant_name(), "ScalarField");
        assert_eq!(vector_field().variant_name(), "VectorField");
    }

    // ── as_scalar ─────────────────────────────────────────────────────────────

    #[test]
    fn as_scalar_on_scalar_returns_value() {
        assert_eq!(scalar().as_scalar().unwrap(), std::f64::consts::PI);
    }

    #[test]
    fn as_scalar_on_wrong_variant_returns_type_mismatch() {
        for v in [
            boolean(),
            vector(),
            matrix(),
            scalar_field(),
            vector_field(),
        ] {
            let err = v.as_scalar().unwrap_err();
            assert!(
                matches!(
                    err,
                    OxiflowError::TypeMismatch {
                        expected: "Scalar",
                        ..
                    }
                ),
                "expected TypeMismatch for {:?}",
                v
            );
        }
    }

    // ── as_bool ───────────────────────────────────────────────────────────────

    #[test]
    fn as_bool_on_boolean_returns_value() {
        assert!(boolean().as_bool().unwrap());
        assert!(!ContextValue::Boolean(false).as_bool().unwrap());
    }

    #[test]
    fn as_bool_on_wrong_variant_returns_type_mismatch() {
        for v in [scalar(), vector(), matrix(), scalar_field(), vector_field()] {
            let err = v.as_bool().unwrap_err();
            assert!(matches!(
                err,
                OxiflowError::TypeMismatch {
                    expected: "Boolean",
                    ..
                }
            ));
        }
    }

    // ── as_vector ─────────────────────────────────────────────────────────────

    #[test]
    fn as_vector_on_vector_returns_reference() {
        let v = vector();
        let inner = v.as_vector().unwrap();
        assert_eq!(inner.len(), 3);
        assert_eq!(inner[0], 1.0);
    }

    #[test]
    fn as_vector_on_wrong_variant_returns_type_mismatch() {
        for v in [
            scalar(),
            boolean(),
            matrix(),
            scalar_field(),
            vector_field(),
        ] {
            let err = v.as_vector().unwrap_err();
            assert!(matches!(
                err,
                OxiflowError::TypeMismatch {
                    expected: "Vector",
                    ..
                }
            ));
        }
    }

    // ── as_matrix ─────────────────────────────────────────────────────────────

    #[test]
    fn as_matrix_on_matrix_returns_reference() {
        let m = matrix();
        let inner = m.as_matrix().unwrap();
        assert_eq!(inner.shape(), (2, 2));
    }

    #[test]
    fn as_matrix_on_wrong_variant_returns_type_mismatch() {
        for v in [
            scalar(),
            boolean(),
            vector(),
            scalar_field(),
            vector_field(),
        ] {
            let err = v.as_matrix().unwrap_err();
            assert!(matches!(
                err,
                OxiflowError::TypeMismatch {
                    expected: "Matrix",
                    ..
                }
            ));
        }
    }

    // ── as_scalar_field ───────────────────────────────────────────────────────

    #[test]
    fn as_scalar_field_on_scalar_field_returns_reference() {
        let sf = scalar_field();
        let inner = sf.as_scalar_field().unwrap();
        assert_eq!(inner.len(), 2);
        assert!((inner[0] - 0.1).abs() < 1e-12);
    }

    #[test]
    fn as_scalar_field_on_wrong_variant_returns_type_mismatch() {
        for v in [scalar(), boolean(), vector(), matrix(), vector_field()] {
            let err = v.as_scalar_field().unwrap_err();
            assert!(matches!(
                err,
                OxiflowError::TypeMismatch {
                    expected: "ScalarField",
                    ..
                }
            ));
        }
    }

    // ── as_vector_field ───────────────────────────────────────────────────────

    #[test]
    fn as_vector_field_on_vector_field_returns_reference() {
        let vf = vector_field();
        let inner = vf.as_vector_field().unwrap();
        assert_eq!(inner.shape(), (3, 2));
    }

    #[test]
    fn scalar_component_gives_the_designated_column() {
        let columns = [vec![1.0, 2.0, 3.0], vec![-4.0, 5.0, 0.1]];
        let state = ContextValue::VectorField(DMatrix::from_vec(3, 2, columns.concat()));
        for (component, expected) in columns.into_iter().enumerate() {
            let read = state.scalar_component(Some(component)).unwrap();
            assert_eq!(read.into_owned(), DVector::from_vec(expected));
        }
        assert!(state.scalar_component(Some(2)).is_err());
    }

    #[test]
    fn as_vector_field_on_wrong_variant_returns_type_mismatch() {
        for v in [scalar(), boolean(), vector(), matrix(), scalar_field()] {
            let err = v.as_vector_field().unwrap_err();
            assert!(matches!(
                err,
                OxiflowError::TypeMismatch {
                    expected: "VectorField",
                    ..
                }
            ));
        }
    }

    // ── Type predicates ───────────────────────────────────────────────────────

    #[test]
    fn is_predicates_return_true_for_correct_variant() {
        assert!(scalar().is_scalar());
        assert!(boolean().is_bool());
        assert!(vector().is_vector());
        assert!(matrix().is_matrix());
        assert!(scalar_field().is_scalar_field());
        assert!(vector_field().is_vector_field());
    }

    #[test]
    fn is_scalar_returns_false_for_other_variants() {
        for v in [
            boolean(),
            vector(),
            matrix(),
            scalar_field(),
            vector_field(),
        ] {
            assert!(!v.is_scalar(), "expected false for {:?}", v);
        }
    }

    #[test]
    fn is_scalar_field_returns_false_for_scalar() {
        assert!(!scalar().is_scalar_field());
    }

    // ── Clone & PartialEq ─────────────────────────────────────────────────────

    #[test]
    fn clone_preserves_equality() {
        for v in all_variants() {
            assert_eq!(v.clone(), v);
        }
    }

    #[test]
    fn distinct_variants_are_not_equal() {
        assert_ne!(scalar(), boolean());
        assert_ne!(vector(), scalar_field()); // same inner type, different semantic
        assert_ne!(matrix(), vector_field());
    }

    #[test]
    fn scalar_values_compared_by_content() {
        assert_eq!(ContextValue::Scalar(1.0), ContextValue::Scalar(1.0));
        assert_ne!(ContextValue::Scalar(1.0), ContextValue::Scalar(2.0));
    }

    // ── Debug ─────────────────────────────────────────────────────────────────

    #[test]
    fn debug_is_non_empty_for_all_variants() {
        for v in all_variants() {
            assert!(!format!("{:?}", v).is_empty());
        }
    }

    // ── linear_combination (#192) ────────────────────────────────────────────

    fn field(values: &[f64]) -> ContextValue {
        ContextValue::ScalarField(DVector::from_column_slice(values))
    }

    fn field_by_rows(rows: usize, values_by_row: &[f64]) -> ContextValue {
        let cols = values_by_row.len() / rows;
        ContextValue::VectorField(DMatrix::from_row_slice(rows, cols, values_by_row))
    }

    #[test]
    fn linear_combination_of_scalar_fields() {
        let u = field(&[1.0, 2.0, 3.0]);
        let a = field(&[1.0, 0.0, -1.0]);
        let b = field(&[0.5, 0.5, 0.5]);
        let result = u.linear_combination(&[(2.0, &a), (-4.0, &b)]).unwrap();
        assert_eq!(result, field(&[1.0, 0.0, -1.0]));
    }

    #[test]
    fn linear_combination_of_vector_fields() {
        let u = field_by_rows(2, &[1.0, 10.0, 2.0, 20.0]);
        let a = field_by_rows(2, &[1.0, 1.0, 1.0, 1.0]);
        let result = u.linear_combination(&[(0.5, &a), (0.5, &a)]).unwrap();
        assert_eq!(result, field_by_rows(2, &[2.0, 11.0, 3.0, 21.0]));
    }

    #[test]
    fn linear_combination_without_terms_copies_the_state() {
        let u = field_by_rows(2, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(u.linear_combination(&[]).unwrap(), u);
    }

    #[test]
    fn add_scaled_is_bit_identical_to_direct_arithmetic() {
        // Values chosen so that rounding actually happens.
        let u = DVector::from_vec(vec![0.1, 1.0 / 3.0, 7.0e-17, 1.0e16]);
        let du = DVector::from_vec(vec![0.7, -2.0 / 3.0, 1.0e-16, 3.3]);
        let dt = 0.013;
        let direct = &u + &du * dt;
        let combined = ContextValue::ScalarField(u)
            .add_scaled(dt, &ContextValue::ScalarField(du))
            .unwrap();
        assert_eq!(combined.as_scalar_field().unwrap(), &direct);
    }

    #[test]
    fn linear_combination_rejects_length_mismatch() {
        let result = field(&[1.0, 2.0]).linear_combination(&[(1.0, &field(&[1.0]))]);
        assert!(matches!(result, Err(OxiflowError::InvalidDomain(_))));
    }

    #[test]
    fn linear_combination_rejects_shape_mismatch() {
        let u = field_by_rows(2, &[1.0, 2.0, 3.0, 4.0]);
        let transposed = field_by_rows(1, &[1.0, 2.0, 3.0, 4.0]);
        let result = u.linear_combination(&[(1.0, &transposed)]);
        assert!(matches!(result, Err(OxiflowError::InvalidDomain(_))));
    }

    #[test]
    fn linear_combination_rejects_mixed_variants() {
        let u = field_by_rows(2, &[1.0, 2.0, 3.0, 4.0]);
        let result = u.linear_combination(&[(1.0, &field(&[1.0, 2.0]))]);
        assert!(matches!(
            result,
            Err(OxiflowError::TypeMismatch {
                expected: "VectorField",
                actual: "ScalarField"
            })
        ));
    }

    #[test]
    fn linear_combination_rejects_non_field_state() {
        let result = ContextValue::Scalar(1.0).linear_combination(&[]);
        assert!(matches!(result, Err(OxiflowError::TypeMismatch { .. })));
    }

    #[test]
    fn weighted_sum_is_bit_identical_to_direct_arithmetic() {
        let k1 = DVector::from_vec(vec![0.1, 1.0 / 3.0, -2.5e-9]);
        let k2 = DVector::from_vec(vec![0.7, -2.0 / 3.0, 1.0e16]);
        let k3 = DVector::from_vec(vec![-0.3, 0.2, 3.3]);
        let (c1, c2, c3) = (0.013 * 71.0 / 57600.0, -0.013 * 71.0 / 16695.0, 0.017);
        let direct = &k1 * c1 + &k2 * c2 + &k3 * c3;
        let field = |v: &DVector<f64>| ContextValue::ScalarField(v.clone());
        let sum =
            ContextValue::weighted_sum(&[(c1, &field(&k1)), (c2, &field(&k2)), (c3, &field(&k3))])
                .unwrap();
        assert_eq!(sum.as_scalar_field().unwrap(), &direct);
    }

    #[test]
    fn weighted_sum_of_vector_fields() {
        let a = field_by_rows(2, &[1.0, 2.0, 3.0, 4.0]);
        let b = field_by_rows(2, &[1.0, 1.0, 1.0, 1.0]);
        let sum = ContextValue::weighted_sum(&[(2.0, &a), (-1.0, &b)]).unwrap();
        assert_eq!(sum, field_by_rows(2, &[1.0, 3.0, 5.0, 7.0]));
    }

    #[test]
    fn weighted_sum_rejects_empty_terms_and_mixed_variants() {
        assert!(matches!(
            ContextValue::weighted_sum(&[]),
            Err(OxiflowError::PreconditionFailed { .. })
        ));
        let a = field_by_rows(2, &[1.0, 2.0, 3.0, 4.0]);
        let result = ContextValue::weighted_sum(&[(1.0, &a), (1.0, &field(&[1.0, 2.0]))]);
        assert!(matches!(result, Err(OxiflowError::TypeMismatch { .. })));
    }

    // ── Fields ───────────────────────────────────────────────────────────────

    /// Two fields of different lengths and variants, filled with `x`.
    fn two_fields(x: f64) -> ContextValue {
        ContextValue::Fields(vec![
            ContextValue::ScalarField(DVector::from_element(3, x)),
            ContextValue::VectorField(DMatrix::from_element(2, 2, 10.0 * x)),
        ])
    }

    #[test]
    fn fields_are_borrowed_in_order() {
        let state = two_fields(1.0);
        assert!(state.is_fields());
        assert_eq!(state.variant_name(), "Fields");
        let fields = state.as_fields().unwrap();
        assert_eq!(fields[0].as_scalar_field().unwrap().len(), 3);
        assert_eq!(fields[1].as_vector_field().unwrap().shape(), (2, 2));
        assert!(matches!(
            fields[0].as_fields(),
            Err(OxiflowError::TypeMismatch {
                expected: "Fields",
                actual: "ScalarField"
            })
        ));
    }

    #[test]
    fn fields_are_combined_one_by_one() {
        let (u, k1, k2) = (two_fields(1.0), two_fields(0.1), two_fields(-0.7));
        let terms = [(0.3, &k1), (1.7, &k2)];
        let combined = u.linear_combination(&terms).unwrap();
        let summed = ContextValue::weighted_sum(&terms).unwrap();
        for k in 0..2 {
            let field = |state: &ContextValue| state.as_fields().unwrap()[k].clone();
            let (k1, k2) = (field(&k1), field(&k2));
            let terms = [(0.3, &k1), (1.7, &k2)];
            assert_eq!(
                field(&combined),
                field(&u).linear_combination(&terms).unwrap()
            );
            assert_eq!(field(&summed), ContextValue::weighted_sum(&terms).unwrap());
        }
    }

    #[test]
    fn fields_reject_another_count_shape_or_content() {
        let u = two_fields(1.0);
        let one = ContextValue::Fields(vec![ContextValue::ScalarField(DVector::zeros(3))]);
        let mut swapped = u.as_fields().unwrap().to_vec();
        swapped.reverse();
        let scalars = ContextValue::Fields(vec![ContextValue::Scalar(1.0)]);
        assert!(matches!(
            u.linear_combination(&[(1.0, &one)]),
            Err(OxiflowError::InvalidDomain(_))
        ));
        assert!(matches!(
            u.linear_combination(&[(1.0, &ContextValue::Fields(swapped))]),
            Err(OxiflowError::TypeMismatch { .. })
        ));
        assert!(matches!(
            scalars.linear_combination(&[(1.0, &scalars)]),
            Err(OxiflowError::TypeMismatch { .. })
        ));
        assert!(matches!(
            ContextValue::weighted_sum(&[(1.0, &scalars)]),
            Err(OxiflowError::TypeMismatch { .. })
        ));
    }
}
