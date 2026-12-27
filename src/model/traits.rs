//! # Module `model::traits`
//!
//! Core traits for physical model components ([DA-005](https://github.com/biface/oxiflow/issues/5), issue [#29](https://github.com/biface/oxiflow/issues/29), [#32](https://github.com/biface/oxiflow/issues/32)).
//!
//! ## `RequiresContext`
//!
//! Standalone trait — `required_variables()` is mandatory ([DA-005](https://github.com/biface/oxiflow/issues/5)).
//!
//! ## `PhysicalModel`
//!
//! Supertrait of `RequiresContext`. Declares the physical equations and computes
//! field derivatives. The method is named `compute_physics` — the `_v2` suffix
//! from chrom-rs is dropped because oxiflow never had a v1 ([DA-006](https://github.com/biface/oxiflow/issues/6)).

use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::context::variable::ContextVariable;
use crate::mesh::Mesh;
use crate::model::fields::FieldDefinition;

/// Declares context variable requirements for any engine component.
///
/// Implemented by `PhysicalModel`, `BoundaryCondition` (J2), `SourceTerm`,
/// and `CouplingOperator` (J3). The solver aggregates declarations from all
/// components before solving and guarantees every required variable is available.
///
/// `required_variables()` has no default — every implementor must declare
/// its requirements explicitly, even if that declaration is `vec![]`.
pub trait RequiresContext {
    /// Variables this component **must** have. Solver raises
    /// `OxiflowError::MissingCalculator` if any is absent.
    ///
    /// No default — explicit declaration is mandatory.
    fn required_variables(&self) -> Vec<ContextVariable>;

    /// Variables used when available but not strictly required.
    fn optional_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }

    /// Variables that must be computed before this component runs.
    ///
    /// Used by `chain.rs` for topological ordering ([DD-009](https://github.com/biface/oxiflow/issues/9), J2).
    fn depends_on(&self) -> Vec<ContextVariable> {
        vec![]
    }

    /// Execution priority within the calculator chain (lower = earlier).
    ///
    /// Reserved ranges: 0 = system (Time, TimeStep), 50 = external data,
    /// 100 = default for derived quantities.
    fn priority(&self) -> u32 {
        100
    }
}

/// Value of a field at a position and a time: `(x, t, out)`, with one entry
/// of `x` per spatial dimension and one of `out` per component of the field.
///
/// Returned by [`PhysicalModel::initial_condition`]. An error stops the
/// initialisation; that of an
/// [`Expression`](crate::expression::Expression) is reported with the field,
/// the position and the time.
pub type PointwiseField<'a> =
    Box<dyn Fn(&[f64], f64, &mut [f64]) -> Result<(), OxiflowError> + Send + Sync + 'a>;

/// Physical model — declares needs and computes field derivatives.
///
/// Supertrait of `RequiresContext`. A model declares *what* context variables
/// it needs and *how* to compute the time derivative of the primary field:
///
/// $$\frac{\partial u}{\partial t} = -\nabla \cdot F(u, \nabla u) + S(u, \mathbf{x}, t)$$
/// It does not configure solving nor orchestrate the time loop — those are
/// the responsibilities of `SolverConfiguration` and `Solver`.
///
/// # Naming
///
/// The method is named `compute_physics` (not `compute_physics_v2`).
/// oxiflow never had a v1 API — the `_v2` suffix was a chrom-rs migration
/// artifact that does not apply here ([DA-006](https://github.com/biface/oxiflow/issues/6)).
///
/// # Examples
///
/// ```rust
/// use oxiflow::model::traits::{PhysicalModel, RequiresContext};
/// use oxiflow::context::variable::ContextVariable;
/// use oxiflow::context::value::ContextValue;
/// use oxiflow::context::compute::ComputeContext;
/// use oxiflow::context::error::OxiflowError;
/// use oxiflow::mesh::Mesh;
/// use nalgebra::DVector;
///
/// struct PureDecay { rate: f64 }
///
/// impl RequiresContext for PureDecay {
///     fn required_variables(&self) -> Vec<ContextVariable> {
///         vec![ContextVariable::Time]
///     }
/// }
///
/// impl PhysicalModel for PureDecay {
///     fn compute_physics(
///         &self,
///         state: &ContextValue,
///         _ctx: &ComputeContext,
///     ) -> Result<ContextValue, OxiflowError> {
///         let u = state.as_scalar_field()?;
///         let du_dt = u.map(|v| -self.rate * v);
///         Ok(ContextValue::ScalarField(du_dt))
///     }
///
///     fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
///         ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 1.0))
///     }
///
///     fn name(&self) -> &str { "pure_decay" }
/// }
/// ```
pub trait PhysicalModel: RequiresContext + Send + Sync {
    /// Computes the time derivative `du/dt` of the primary field.
    ///
    /// # Arguments
    ///
    /// - `state` — current field `u`, typically `ContextValue::ScalarField`
    ///   for 1D problems or `ContextValue::VectorField` for multi-component.
    /// - `ctx`   — fully populated context for this time step; all variables
    ///   declared in `required_variables()` are guaranteed present.
    ///
    /// # Returns
    ///
    /// The derivative field $\partial u / \partial t$, same shape as `state`.
    fn compute_physics(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError>;

    /// Returns the initial condition `u(x, t_start)` on `mesh`, for a model
    /// with one field on the nodes of the domain mesh.
    ///
    /// A model that gives its [`initial_condition`](Self::initial_condition)
    /// does not need this method, which is then not called. The default
    /// returns a state without a field, which the solvers refuse: a model
    /// gives one or the other.
    fn initial_state(&self, _mesh: &dyn Mesh) -> ContextValue {
        ContextValue::Fields(vec![])
    }

    /// Physical initial condition of `field`, one of the fields the model
    /// [defines](Self::fields): its value at a position and a time,
    /// independent of the support and of the dimension
    /// ([DA-074](https://github.com/biface/oxiflow/issues/233), item 6).
    ///
    /// The engine evaluates it at the unknowns of the support the domain
    /// gives the field; see
    /// [`solver::initialisation`](crate::solver::initialisation). `None` by
    /// default, for every field: the state then comes from
    /// [`initial_state`](Self::initial_state). A model that gives the
    /// condition of one evolutive field gives it for all of them.
    ///
    /// # Decorators
    ///
    /// A model that wraps another `PhysicalModel` must forward this method,
    /// unless it prescribes the initial state itself.
    fn initial_condition(&self, _field: &FieldDefinition) -> Option<PointwiseField<'_>> {
        None
    }

    /// The state the run starts from, when it is prescribed from outside the
    /// physics of the model: a snapshot, or a state computed elsewhere.
    ///
    /// It takes precedence over every other source, the expressions of the
    /// domain included; see
    /// [`solver::initialisation`](crate::solver::initialisation).
    /// [`PrescribedInitialState`](crate::model::PrescribedInitialState) is
    /// the way to prescribe one: a physical model keeps the default, `None`.
    ///
    /// # Decorators
    ///
    /// A model that wraps another `PhysicalModel` must forward this method,
    /// or an expression of the domain would replace the prescribed state.
    fn prescribed_state(&self) -> Option<&ContextValue> {
        None
    }

    /// Human-readable identifier for logging and `SimulationResult` metadata.
    fn name(&self) -> &str;

    /// Optional longer description.
    fn description(&self) -> Option<&str> {
        None
    }

    /// The fields the model evolves, in the order of its state
    /// ([DA-074](https://github.com/biface/oxiflow/issues/233)).
    ///
    /// Empty by default: the state is then one field on the nodes of the
    /// domain mesh, a `ScalarField` or a `VectorField`. A model defines its
    /// fields when it has several of them, or when a domain may place its
    /// field elsewhere than on those nodes.
    ///
    /// # Decorators
    ///
    /// A model that wraps another `PhysicalModel` must forward this method,
    /// as it forwards `compute_physics`.
    /// [`PrescribedInitialState`](crate::model::PrescribedInitialState)
    /// does, [`CompositeModel`](crate::model::CompositeModel) requires the
    /// same definitions from all its contributions, and
    /// [`DiscretizedModel`](crate::model::DiscretizedModel), which wraps a
    /// scheme, takes the definitions of its fields from
    /// [`with_fields`](crate::model::DiscretizedModel::with_fields).
    fn fields(&self) -> Vec<FieldDefinition> {
        vec![]
    }

    /// Maximum absolute wave speed of the advective terms of the model on
    /// `state`, if the model declares one ([DA-073](https://github.com/biface/oxiflow/issues/229)).
    ///
    /// The explicit integrators derive their advective step limit from it.
    /// `None` by default: a model without an advective term, or one that
    /// does not declare it, has no advective limit. The value, when given,
    /// must be finite and non-negative.
    ///
    /// The models of this crate that wrap or combine other models forward
    /// it: [`DiscretizedModel`](crate::model::DiscretizedModel) returns the
    /// speed of its scheme
    /// ([`FluxDivergenceOperator::max_wave_speed`](crate::operators::FluxDivergenceOperator::max_wave_speed)),
    /// [`CompositeModel`](crate::model::CompositeModel) the sum of the speeds
    /// its contributions declare, a bound for a sum of advective terms, and
    /// [`PrescribedInitialState`](crate::model::PrescribedInitialState) the
    /// speed of the model it wraps.
    ///
    /// # Decorators
    ///
    /// A model that wraps another `PhysicalModel` must forward this method,
    /// as it forwards `compute_physics`. The default would hide the speed of
    /// the wrapped model, whose advective limit would then not be checked.
    ///
    /// # Errors
    ///
    /// Whatever reading `state` or `ctx` raises.
    fn max_wave_speed(
        &self,
        _state: &ContextValue,
        _ctx: &ComputeContext,
    ) -> Result<Option<f64>, OxiflowError> {
        Ok(None)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::structured::UniformGrid1D;
    use crate::model::FullModel;
    use nalgebra::DVector;

    // ── Fixtures ──────────────────────────────────────────────────────────────

    struct MinimalModel;
    impl RequiresContext for MinimalModel {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![]
        }
    }
    impl PhysicalModel for MinimalModel {
        fn compute_physics(
            &self,
            state: &ContextValue,
            _ctx: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            Ok(state.clone())
        }
        fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
            ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 1.0))
        }
        fn name(&self) -> &str {
            "minimal"
        }
    }

    // ── RequiresContext ───────────────────────────────────────────────────────

    #[test]
    fn required_variables_returns_declared() {
        let vars = FullModel.required_variables();
        assert_eq!(vars.len(), 2);
        assert!(vars.contains(&ContextVariable::Time));
    }

    #[test]
    fn empty_required_variables_is_valid() {
        assert!(MinimalModel.required_variables().is_empty());
    }

    #[test]
    fn optional_and_depends_on_defaults_are_empty() {
        assert!(MinimalModel.optional_variables().is_empty());
        assert!(MinimalModel.depends_on().is_empty());
    }

    #[test]
    fn priority_default_is_100() {
        assert_eq!(MinimalModel.priority(), 100);
    }

    #[test]
    fn priority_custom_value() {
        assert_eq!(FullModel.priority(), 200);
    }

    // ── PhysicalModel ─────────────────────────────────────────────────────────

    #[test]
    fn compute_physics_returns_derivative() {
        let ctx = ComputeContext::new(0.0, 0.01);
        let state = ContextValue::ScalarField(DVector::from_vec(vec![1.0, 2.0, 3.0]));
        let result = FullModel.compute_physics(&state, &ctx).unwrap();
        assert!(result.is_scalar_field());
        assert_eq!(result.as_scalar_field().unwrap().len(), 3);
    }

    #[test]
    fn compute_physics_wrong_state_type_returns_error() {
        let ctx = ComputeContext::new(0.0, 0.01);
        let state = ContextValue::Scalar(1.0);
        let err = FullModel.compute_physics(&state, &ctx).unwrap_err();
        assert!(matches!(err, OxiflowError::TypeMismatch { .. }));
    }

    #[test]
    fn initial_state_matches_mesh_n_dof() {
        let mesh = UniformGrid1D::new(10, 0.0, 1.0).unwrap();
        let state = FullModel.initial_state(&mesh);
        assert_eq!(state.as_scalar_field().unwrap().len(), 10);
    }

    #[test]
    fn name_returns_identifier() {
        assert_eq!(FullModel.name(), "full_model");
    }

    #[test]
    fn description_returns_some_or_none() {
        assert_eq!(FullModel.description(), Some("test model"));
        assert_eq!(MinimalModel.description(), None);
    }

    // ── Object safety ─────────────────────────────────────────────────────────

    #[test]
    fn physical_model_is_object_safe() {
        let models: Vec<Box<dyn PhysicalModel>> = vec![Box::new(FullModel), Box::new(MinimalModel)];
        assert_eq!(models[0].name(), "full_model");
        assert_eq!(models[1].name(), "minimal");
    }
}
