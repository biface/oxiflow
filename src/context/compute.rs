//! # Module `context::compute`
//!
//! Type-safe computation context ([DA-006](https://github.com/biface/oxiflow/issues/6), issue [#30](https://github.com/biface/oxiflow/issues/30)).
//!
//! ## `ComputeContext`
//!
//! Provides typed access to all context variables resolved by the solver before
//! each time step. Physical models receive a `&ComputeContext` in
//! `compute_physics_v2()` and access variables through typed accessors —
//! no string keys, no `HashMap<String, f64>`, no runtime type guessing.
//!
//! ## Revised signatures ([DA-006](https://github.com/biface/oxiflow/issues/6))
//!
//! - `gradient(dim)` returns `&DVector<f64>` — the full nodal field, consistent
//!   with `ContextValue::ScalarField`. The model indexes the node it needs.
//! - `external(var)` takes a typed `ContextVariable` — no `&str` shortcut that
//!   would bypass the type system.
//!
//! ## Shared values ([DT-068](https://github.com/biface/oxiflow/issues/195))
//!
//! Values are stored behind `Arc`. A calculator that keeps a value between
//! evaluations hands it over through
//! [`ContextCalculator::compute_shared`](crate::context::calculator::ContextCalculator::compute_shared)
//! without copying it; the accessors still return plain references.
//!
//! ## Supports of the fields ([DA-074](https://github.com/biface/oxiflow/issues/233))
//!
//! The engine places the supports of the domain's fields in the context:
//! [`supports`](ComputeContext::supports) gives them, with the mesh of the
//! domain, to whoever receives the context.
//!
//! ## Boundary conditions ([DA-075](https://github.com/biface/oxiflow/issues/234))
//!
//! [`boundary_conditions`](ComputeContext::boundary_conditions) gives the
//! conditions of the domain with the nodes they act on, for an operator that
//! needs to know what holds at the boundary.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::sync::Arc;

use nalgebra::{DMatrix, DVector};

use crate::boundary::DomainConditions;
use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::context::variable::ContextVariable;
use crate::discretization::FieldSupports;

/// Type-safe computation context provided to physical models during time integration.
///
/// Built by the solver at each time step from registered calculators. Models access
/// variables through typed accessors — every access is either correct at compile time
/// or fails explicitly via `OxiflowError` at solve startup.
///
/// # Examples
///
/// ```rust
/// use oxiflow::context::compute::ComputeContext;
/// use oxiflow::context::variable::ContextVariable;
/// use oxiflow::context::value::ContextValue;
///
/// let mut ctx = ComputeContext::new(1.5, 0.01);
/// ctx.insert(ContextVariable::partial(0),
///            ContextValue::ScalarField(nalgebra::DVector::from_vec(vec![0.1, 0.2, 0.3])));
///
/// assert_eq!(ctx.time(), 1.5);
/// assert_eq!(ctx.time_step(), 0.01);
/// assert_eq!(ctx.gradient(0).unwrap().len(), 3);
/// ```
pub struct ComputeContext {
    /// Current simulation time `t`.
    time: f64,
    /// Current time step `dt`.
    time_step: f64,
    /// Resolved context variables, keyed by typed `ContextVariable`.
    /// Shared so that a calculator can hand over a value it keeps ([DT-068](https://github.com/biface/oxiflow/issues/195)).
    variables: HashMap<ContextVariable, Arc<ContextValue>>,
    /// Supports of the fields of the domain, set by the engine.
    supports: Option<FieldSupports>,
    /// Boundary conditions of the domain, set by the engine.
    conditions: Option<Arc<DomainConditions>>,
}

impl ComputeContext {
    /// Creates a new context for a given time and time step.
    ///
    /// Variables are inserted after construction via [`insert`](Self::insert).
    pub fn new(time: f64, time_step: f64) -> Self {
        Self {
            time,
            time_step,
            variables: HashMap::new(),
            supports: None,
            conditions: None,
        }
    }

    /// Sets the supports of the fields.
    ///
    /// The engine does it for every context it builds; a unit test that
    /// builds its own calls this method if what it tests reads the supports.
    pub fn with_supports(mut self, supports: FieldSupports) -> Self {
        self.supports = Some(supports);
        self
    }

    /// Sets the boundary conditions of the domain, as
    /// [`with_supports`](Self::with_supports) sets the supports.
    pub fn with_boundary_conditions(mut self, conditions: Arc<DomainConditions>) -> Self {
        self.conditions = Some(conditions);
        self
    }

    /// Inserts a resolved variable into the context.
    ///
    /// Called by the solver after each calculator runs. Overwrites any previous
    /// value for the same key.
    pub fn insert(&mut self, var: ContextVariable, value: ContextValue) {
        self.insert_shared(var, Arc::new(value));
    }

    /// Inserts a shared value without copying it.
    ///
    /// Used by the solver with the result of
    /// [`ContextCalculator::compute_shared`](crate::context::calculator::ContextCalculator::compute_shared).
    /// Overwrites any previous value for the same key.
    pub(crate) fn insert_shared(&mut self, var: ContextVariable, value: Arc<ContextValue>) {
        let var = var.unnamed(self.only_field());
        self.variables.insert(var, value);
    }

    // ── System accessors (infallible) ─────────────────────────────────────────

    /// Returns the current simulation time `t`.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Returns the current time step `dt`.
    pub fn time_step(&self) -> f64 {
        self.time_step
    }

    // ── Supports ──────────────────────────────────────────────────────────────

    /// The supports of the fields of the domain, and its mesh
    /// ([DA-074](https://github.com/biface/oxiflow/issues/233), item 5).
    ///
    /// In a coupling, each side of the
    /// [`CouplingContext`](crate::coupling::CouplingContext) has those of
    /// its own domain.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` if the context was built outside
    /// the engine without [`with_supports`](Self::with_supports).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use std::sync::Arc;
    /// use oxiflow::context::ComputeContext;
    /// use oxiflow::discretization::{Discretization, FieldSupports};
    /// use oxiflow::mesh::UniformGrid1D;
    ///
    /// let mesh = Arc::new(UniformGrid1D::new(5, 0.0, 1.0)?);
    /// let ctx = ComputeContext::new(0.0, 0.1).with_supports(FieldSupports::new(mesh));
    /// assert_eq!(ctx.supports()?.of("pressure").n_dof(), 5);
    /// # Ok::<(), oxiflow::context::OxiflowError>(())
    /// ```
    pub fn supports(&self) -> Result<&FieldSupports, OxiflowError> {
        self.supports
            .as_ref()
            .ok_or_else(|| OxiflowError::PreconditionFailed {
                context: "ComputeContext::supports",
                message: "this context was built without the supports of a domain".to_string(),
            })
    }

    // ── Boundary conditions ───────────────────────────────────────────────────

    /// The boundary conditions of the domain, with where they act
    /// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` if the context was built outside
    /// the engine without
    /// [`with_boundary_conditions`](Self::with_boundary_conditions).
    pub fn boundary_conditions(&self) -> Result<&DomainConditions, OxiflowError> {
        self.conditions
            .as_deref()
            .ok_or_else(|| OxiflowError::PreconditionFailed {
                context: "ComputeContext::boundary_conditions",
                message: "this context was built without the boundary conditions of a domain"
                    .to_string(),
            })
    }

    // The accessors take the key by value or by reference: a model that reads
    // a variable at every evaluation keeps its key and lends it.

    // ── Typed accessors ───────────────────────────────────────────────────────

    /// Returns the scalar value of a `Scalar` context variable.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::MissingCalculator` if the variable is not in the context.
    /// - `OxiflowError::TypeMismatch` if the variable is present but not a `Scalar`.
    pub fn scalar(&self, var: impl Borrow<ContextVariable>) -> Result<f64, OxiflowError> {
        self.get_value(var.borrow())?.as_scalar()
    }

    /// Borrows the `DVector` of a `Vector` context variable.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::MissingCalculator` if the variable is not in the context.
    /// - `OxiflowError::TypeMismatch` if the variable is present but not a `Vector`.
    pub fn vector(&self, var: impl Borrow<ContextVariable>) -> Result<&DVector<f64>, OxiflowError> {
        self.get_value(var.borrow())?.as_vector()
    }

    /// Borrows the `DMatrix` of a `Matrix` context variable.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::MissingCalculator` if the variable is not in the context.
    /// - `OxiflowError::TypeMismatch` if the variable is present but not a `Matrix`.
    pub fn matrix(&self, var: impl Borrow<ContextVariable>) -> Result<&DMatrix<f64>, OxiflowError> {
        self.get_value(var.borrow())?.as_matrix()
    }

    /// Borrows the derivative of the only field of the state along axis `dim`,
    /// at every node.
    ///
    /// Returns the `DVector` of `ContextValue::ScalarField` stored under
    /// [`ContextVariable::partial(dim)`](ContextVariable::partial). For one of
    /// several fields, read [`ContextVariable::partial_of`] with
    /// [`external`](Self::external).
    /// The model indexes the node it needs from the returned slice.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::MissingCalculator` if no gradient calculator is registered
    ///   for `dim`.
    /// - `OxiflowError::TypeMismatch` if the value is not a `ScalarField`.
    pub fn gradient(&self, dim: usize) -> Result<&DVector<f64>, OxiflowError> {
        self.get_value(&ContextVariable::partial(dim))?
            .as_scalar_field()
    }

    /// Borrows any context variable by typed key, returning the raw `ContextValue`.
    ///
    /// Use this for `External` variables or when the caller needs to handle multiple
    /// variant types. For common cases prefer the typed accessors.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::MissingCalculator` if the variable is not in the context.
    pub fn external(
        &self,
        var: impl Borrow<ContextVariable>,
    ) -> Result<&ContextValue, OxiflowError> {
        self.get_value(var.borrow())
    }

    /// Returns a reference to a context variable if present, or `None` if absent.
    ///
    /// Non-failing alternative to the typed accessors — use for optional variables.
    pub fn try_get(&self, var: impl Borrow<ContextVariable>) -> Option<&ContextValue> {
        self.find(var.borrow())
    }

    // ── Internal helper ───────────────────────────────────────────────────────

    /// The name of the field, if the domain has only one and names it.
    fn only_field(&self) -> Option<&str> {
        self.conditions.as_deref()?.only_field()
    }

    /// Looks `var` up as it is, then with the only field left unnamed, as
    /// [`insert`](Self::insert) stores it.
    fn find(&self, var: &ContextVariable) -> Option<&ContextValue> {
        let stored = self.variables.get(var).or_else(|| {
            let only = self.only_field()?;
            self.variables.get(&var.clone().unnamed(Some(only)))
        });
        stored.map(Arc::as_ref)
    }

    /// The field `name` of `state`, or its only field without a name.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` if the field is not named and the
    /// state has several, if the domain has no field of this name, or if a
    /// field is named in a context built outside the engine without
    /// [`with_boundary_conditions`](Self::with_boundary_conditions): a state
    /// does not hold the names of its fields.
    pub(crate) fn field_of<'s>(
        &self,
        state: &'s ContextValue,
        name: Option<&str>,
    ) -> Result<&'s ContextValue, OxiflowError> {
        let index = match name {
            Some(name) => self.boundary_conditions()?.field_index(name),
            None => Some(0),
        };
        let field = match (state, index) {
            (ContextValue::Fields(fields), _) if name.is_none() && fields.len() != 1 => None,
            (ContextValue::Fields(fields), Some(i)) => fields.get(i),
            (only, Some(0)) => Some(only),
            _ => None,
        };
        field.ok_or_else(|| OxiflowError::PreconditionFailed {
            context: "ComputeContext::field_of",
            message: match name {
                Some(name) => format!("the state has no field '{name}'"),
                None => "the state has several fields: name the one to read".to_string(),
            },
        })
    }

    fn get_value(&self, var: &ContextVariable) -> Result<&ContextValue, OxiflowError> {
        self.find(var)
            .ok_or_else(|| OxiflowError::MissingCalculator(var.clone()))
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};

    // ── Helpers ───────────────────────────────────────────────────────────────

    fn ctx_with_all_variants() -> ComputeContext {
        let mut ctx = ComputeContext::new(2.0, 0.01);
        ctx.insert(
            ContextVariable::External {
                name: "coeff".into(),
            },
            ContextValue::Scalar(42.0),
        );
        ctx.insert(
            ContextVariable::External {
                name: "flag".into(),
            },
            ContextValue::Boolean(true),
        );
        ctx.insert(
            ContextVariable::External { name: "vel".into() },
            ContextValue::Vector(DVector::from_vec(vec![1.0, 2.0, 3.0])),
        );
        ctx.insert(
            ContextVariable::External {
                name: "tensor".into(),
            },
            ContextValue::Matrix(DMatrix::from_element(2, 2, 5.0)),
        );
        ctx.insert(
            ContextVariable::partial(0),
            ContextValue::ScalarField(DVector::from_vec(vec![0.1, 0.2, 0.3])),
        );
        ctx.insert(
            ContextVariable::External {
                name: "vfield".into(),
            },
            ContextValue::VectorField(DMatrix::from_element(3, 2, 1.5)),
        );
        ctx
    }

    // ── System accessors ──────────────────────────────────────────────────────

    #[test]
    fn time_returns_correct_value() {
        let ctx = ComputeContext::new(std::f64::consts::PI, 0.001);
        assert_eq!(ctx.time(), std::f64::consts::PI);
    }

    #[test]
    fn time_step_returns_correct_value() {
        let ctx = ComputeContext::new(0.0, 0.05);
        assert_eq!(ctx.time_step(), 0.05);
    }

    // ── scalar ────────────────────────────────────────────────────────────────

    #[test]
    fn scalar_returns_value_for_scalar_variable() {
        let ctx = ctx_with_all_variants();
        let v = ctx
            .scalar(ContextVariable::External {
                name: "coeff".into(),
            })
            .unwrap();
        assert_eq!(v, 42.0);
    }

    #[test]
    fn scalar_returns_missing_calculator_when_absent() {
        let ctx = ComputeContext::new(0.0, 0.01);
        let err = ctx.scalar(ContextVariable::Time).unwrap_err();
        assert!(matches!(err, OxiflowError::MissingCalculator(_)));
    }

    #[test]
    fn scalar_returns_type_mismatch_for_non_scalar() {
        let ctx = ctx_with_all_variants();
        let err = ctx
            .scalar(ContextVariable::External { name: "vel".into() })
            .unwrap_err();
        assert!(matches!(
            err,
            OxiflowError::TypeMismatch {
                expected: "Scalar",
                ..
            }
        ));
    }

    // ── vector ────────────────────────────────────────────────────────────────

    #[test]
    fn vector_returns_reference_for_vector_variable() {
        let ctx = ctx_with_all_variants();
        let v = ctx
            .vector(ContextVariable::External { name: "vel".into() })
            .unwrap();
        assert_eq!(v.len(), 3);
        assert_eq!(v[1], 2.0);
    }

    #[test]
    fn vector_returns_missing_calculator_when_absent() {
        let ctx = ComputeContext::new(0.0, 0.01);
        let err = ctx
            .vector(ContextVariable::External {
                name: "missing".into(),
            })
            .unwrap_err();
        assert!(matches!(err, OxiflowError::MissingCalculator(_)));
    }

    #[test]
    fn vector_returns_type_mismatch_for_non_vector() {
        let ctx = ctx_with_all_variants();
        let err = ctx
            .vector(ContextVariable::External {
                name: "coeff".into(),
            })
            .unwrap_err();
        assert!(matches!(
            err,
            OxiflowError::TypeMismatch {
                expected: "Vector",
                ..
            }
        ));
    }

    // ── matrix ────────────────────────────────────────────────────────────────

    #[test]
    fn matrix_returns_reference_for_matrix_variable() {
        let ctx = ctx_with_all_variants();
        let m = ctx
            .matrix(ContextVariable::External {
                name: "tensor".into(),
            })
            .unwrap();
        assert_eq!(m.shape(), (2, 2));
        assert_eq!(m[(0, 0)], 5.0);
    }

    #[test]
    fn matrix_returns_type_mismatch_for_non_matrix() {
        let ctx = ctx_with_all_variants();
        let err = ctx
            .matrix(ContextVariable::External {
                name: "coeff".into(),
            })
            .unwrap_err();
        assert!(matches!(
            err,
            OxiflowError::TypeMismatch {
                expected: "Matrix",
                ..
            }
        ));
    }

    // ── gradient ──────────────────────────────────────────────────────────────

    #[test]
    fn gradient_returns_full_nodal_field() {
        let ctx = ctx_with_all_variants();
        let g = ctx.gradient(0).unwrap();
        assert_eq!(g.len(), 3);
        assert!((g[0] - 0.1).abs() < 1e-12);
        assert!((g[2] - 0.3).abs() < 1e-12);
    }

    #[test]
    fn gradient_missing_dimension_returns_missing_calculator() {
        let ctx = ctx_with_all_variants();
        let err = ctx.gradient(1).unwrap_err();
        assert!(matches!(err, OxiflowError::MissingCalculator(_)));
    }

    #[test]
    fn gradient_with_wrong_type_returns_type_mismatch() {
        let mut ctx = ComputeContext::new(0.0, 0.01);
        // Stored as Scalar instead of ScalarField — misconfigured calculator
        ctx.insert(ContextVariable::partial(0), ContextValue::Scalar(1.0));
        let err = ctx.gradient(0).unwrap_err();
        assert!(matches!(
            err,
            OxiflowError::TypeMismatch {
                expected: "ScalarField",
                ..
            }
        ));
    }

    // ── external ─────────────────────────────────────────────────────────────

    #[test]
    fn external_returns_raw_context_value() {
        let ctx = ctx_with_all_variants();
        let val = ctx
            .external(ContextVariable::External {
                name: "flag".into(),
            })
            .unwrap();
        assert!(matches!(val, ContextValue::Boolean(true)));
    }

    #[test]
    fn external_returns_missing_calculator_when_absent() {
        let ctx = ComputeContext::new(0.0, 0.01);
        let err = ctx
            .external(ContextVariable::External {
                name: "absent".into(),
            })
            .unwrap_err();
        assert!(matches!(err, OxiflowError::MissingCalculator(_)));
    }

    #[test]
    fn external_works_for_any_variant_type() {
        let ctx = ctx_with_all_variants();
        // VectorField via external()
        let val = ctx
            .external(ContextVariable::External {
                name: "vfield".into(),
            })
            .unwrap();
        assert!(val.is_vector_field());
    }

    // ── try_get ───────────────────────────────────────────────────────────────

    #[test]
    fn try_get_returns_some_when_present() {
        let ctx = ctx_with_all_variants();
        let val = ctx.try_get(ContextVariable::partial(0));
        assert!(val.is_some());
        assert!(val.unwrap().is_scalar_field());
    }

    #[test]
    fn try_get_returns_none_when_absent() {
        let ctx = ComputeContext::new(0.0, 0.01);
        assert!(ctx.try_get(ContextVariable::Time).is_none());
    }

    // ── insert overwrites ─────────────────────────────────────────────────────

    #[test]
    fn insert_overwrites_previous_value() {
        let mut ctx = ComputeContext::new(0.0, 0.01);
        let var = ContextVariable::External { name: "x".into() };
        ctx.insert(var.clone(), ContextValue::Scalar(1.0));
        ctx.insert(var.clone(), ContextValue::Scalar(2.0));
        assert_eq!(ctx.scalar(var).unwrap(), 2.0);
    }

    // ── insert_shared ─────────────────────────────────────────────────────────

    #[test]
    fn insert_shared_stores_the_given_allocation() {
        let mut ctx = ComputeContext::new(0.0, 0.01);
        let var = ContextVariable::External { name: "c".into() };
        let value = Arc::new(ContextValue::ScalarField(DVector::from_element(4, 2.0)));
        ctx.insert_shared(var.clone(), Arc::clone(&value));

        let read = ctx.try_get(var.clone()).unwrap();
        assert!(std::ptr::eq(read, Arc::as_ptr(&value)));
        assert!(std::ptr::eq(
            ctx.external(var).unwrap(),
            Arc::as_ptr(&value)
        ));
        // The context and the caller each hold one reference.
        assert_eq!(Arc::strong_count(&value), 2);
    }

    #[test]
    fn insert_shared_overwrites_a_value_inserted_by_insert() {
        let mut ctx = ComputeContext::new(0.0, 0.01);
        let var = ContextVariable::External { name: "x".into() };
        ctx.insert(var.clone(), ContextValue::Scalar(1.0));
        ctx.insert_shared(var.clone(), Arc::new(ContextValue::Scalar(3.0)));
        assert_eq!(ctx.scalar(var).unwrap(), 3.0);
    }

    #[test]
    fn supports_are_refused_until_they_are_set() {
        use crate::discretization::Discretization;
        use crate::mesh::UniformGrid1D;

        let ctx = ComputeContext::new(0.0, 0.1);
        assert!(matches!(
            ctx.supports(),
            Err(OxiflowError::PreconditionFailed { .. })
        ));

        let mesh = Arc::new(UniformGrid1D::new(4, 0.0, 1.0).unwrap());
        let ctx = ctx.with_supports(FieldSupports::new(mesh));
        assert_eq!(ctx.supports().unwrap().of("pressure").n_dof(), 4);
    }
}
