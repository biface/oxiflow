//! # Module `model::discretized`
//!
//! `DiscretizedModel<Op>` — wraps a [`FluxDivergenceOperator`] scheme (FV,
//! WENO) as an ordinary [`PhysicalModel`], returning only the `-∇·F(u, ∇u)`
//! contribution of the canonical form ([DA-038](https://github.com/biface/oxiflow/issues/92), [#93](https://github.com/biface/oxiflow/issues/93)).
//!
//! ## Why
//!
//! FD (gradient/Laplacian, [DA-012](https://github.com/biface/oxiflow/issues/12)) is consumed transparently through
//! [`crate::context::ContextCalculator`] — a model declares a required
//! context variable and never knows which scheme produced it. FV ([#48](https://github.com/biface/oxiflow/issues/48)) and
//! WENO/limiters ([#49](https://github.com/biface/oxiflow/issues/49)) are different: they compute the complete `∇·F` term
//! directly — exactly what `PhysicalModel::compute_physics` must return.
//! `DiscretizedModel<Op>` is the insertion point for that case: a spatial
//! composite, cousin of
//! [`crate::solver::methods::imex::SplitOperator`] ([DA-037](https://github.com/biface/oxiflow/issues/90), temporal
//! composition) but for wiring a single spatial scheme into the engine.
//!
//! A trait `SourceTerm` mirroring `DiscreteOperator`'s `S(u, x, t)` was
//! considered and rejected ([DA-038](https://github.com/biface/oxiflow/issues/92), amendment 1) — nothing in the v0.5.0
//! scope ([#48](https://github.com/biface/oxiflow/issues/48), [#49](https://github.com/biface/oxiflow/issues/49)) needs a source term richer than an ordinary
//! `PhysicalModel` already expresses. When a source term exists, it composes
//! with `DiscretizedModel<Op>` through
//! [`crate::model::CompositeModel`] ([DA-037](https://github.com/biface/oxiflow/issues/90)) — already delivered, already
//! tested, no new trait:
//!
//! ```rust
//! # use std::sync::Arc;
//! # use oxiflow::mesh::UniformGrid1D;
//! # use oxiflow::model::{CompositeModel, DiscretizedModel};
//! # use oxiflow::operators::{fv::FVUpwindFlux, FluxBoundary};
//! # use nalgebra::DVector;
//! # use oxiflow::context::{ComputeContext, ContextValue, ContextVariable, OxiflowError};
//! # use oxiflow::mesh::Mesh;
//! # use oxiflow::model::{PhysicalModel, RequiresContext};
//! # struct Decay;
//! # impl RequiresContext for Decay {
//! #     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
//! # }
//! # impl PhysicalModel for Decay {
//! #     fn compute_physics(
//! #         &self,
//! #         state: &ContextValue,
//! #         _ctx: &ComputeContext,
//! #     ) -> Result<ContextValue, OxiflowError> {
//! #         Ok(ContextValue::ScalarField(-state.as_scalar_field()?.clone()))
//! #     }
//! #     fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
//! #         ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 1.0))
//! #     }
//! #     fn name(&self) -> &str { "decay" }
//! # }
//! # let scheme = Arc::new(FVUpwindFlux::new(1.0, 0.0, FluxBoundary::Periodic));
//! # let mesh = Arc::new(UniformGrid1D::new(50, 0.0, 1.0)?);
//! # let my_source_model = Decay;
//! let full_model = CompositeModel::new(
//!     vec![
//!         Box::new(DiscretizedModel::new(scheme, mesh, "advection")),
//!         Box::new(my_source_model), // ordinary PhysicalModel, S(u, x, t)
//!     ],
//!     "advection_reaction",
//! )?;
//! # Ok::<(), OxiflowError>(())
//! ```
//!
//! `Op` is bound to [`FluxDivergenceOperator`] ([DA-039](https://github.com/biface/oxiflow/issues/95)), not
//! `DiscreteOperator` ([DA-038](https://github.com/biface/oxiflow/issues/92), amendment 2) — an FD scheme cannot be plugged
//! in here; that is a compile error, not a silent runtime bug.

use std::borrow::Cow;
use std::sync::Arc;

use nalgebra::DVector;

use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::context::variable::ContextVariable;
use crate::mesh::Mesh;
use crate::model::fields::FieldDefinition;
use crate::model::traits::{PhysicalModel, RequiresContext};
use crate::operators::FluxDivergenceOperator;

/// Negates a [`ContextValue`] element-wise.
///
/// `Boolean` does not support negation as a numeric operation.
fn negate_context_value(value: ContextValue) -> Result<ContextValue, OxiflowError> {
    use ContextValue::*;
    match value {
        Scalar(x) => Ok(Scalar(-x)),
        Vector(x) => Ok(Vector(-x)),
        Matrix(x) => Ok(Matrix(-x)),
        ScalarField(x) => Ok(ScalarField(-x)),
        VectorField(x) => Ok(VectorField(-x)),
        Fields(x) => x
            .into_iter()
            .map(negate_context_value)
            .collect::<Result<_, _>>()
            .map(Fields),
        other => Err(OxiflowError::TypeMismatch {
            expected:
                "negatable ContextValue (Scalar/Vector/Matrix/ScalarField/VectorField/Fields)",
            actual: other.variant_name(),
        }),
    }
}

/// Computes the flux via `scheme` — not yet registered in any
/// `ContextCalculator` chain ([DA-038](https://github.com/biface/oxiflow/issues/92): private posture). `instance_id` is
/// reserved, unused today, to allow multi-instance naming ([DA-031](https://github.com/biface/oxiflow/issues/82), [DA-037](https://github.com/biface/oxiflow/issues/90))
/// the day [DT-027](https://github.com/biface/oxiflow/issues/75) requires publication into `ComputeContext` (VTK/HDF5
/// export, v0.6.0). No concrete need justifies publishing it sooner.
#[allow(dead_code)]
struct FluxDivergenceCalculator<Op: FluxDivergenceOperator> {
    scheme: Arc<Op>,
    mesh: Arc<Op::MeshType>,
    instance_id: Cow<'static, str>,
}

/// Wraps a spatial discretization scheme as an ordinary [`PhysicalModel`] —
/// the `-∇·F(u, ∇u)` contribution of the canonical form, nothing else.
/// Cousin of [`crate::solver::methods::imex::SplitOperator`] ([DA-037](https://github.com/biface/oxiflow/issues/90)), but
/// spatial rather than temporal.
///
/// See the module documentation for how to compose a source term via
/// [`crate::model::CompositeModel`].
pub struct DiscretizedModel<Op: FluxDivergenceOperator> {
    scheme: Arc<Op>,
    mesh: Arc<Op::MeshType>,
    // Not read yet — reserved for DT-027 (VTK/HDF5 export, v0.6.0). See
    // FluxDivergenceCalculator's doc comment for why publication is deferred.
    #[allow(dead_code)]
    flux_calculator: FluxDivergenceCalculator<Op>,
    name: String,
    fields: Vec<FieldDefinition>,
}

impl<Op: FluxDivergenceOperator> DiscretizedModel<Op> {
    /// Wraps `scheme` evaluated on `mesh` as a `PhysicalModel` named `name`.
    pub fn new(scheme: Arc<Op>, mesh: Arc<Op::MeshType>, name: impl Into<String>) -> Self {
        let name = name.into();
        let flux_calculator = FluxDivergenceCalculator {
            scheme: Arc::clone(&scheme),
            mesh: Arc::clone(&mesh),
            instance_id: Cow::Owned(name.clone()),
        };
        Self {
            scheme,
            mesh,
            flux_calculator,
            name,
            fields: Vec::new(),
        }
    }

    /// Defines the fields of the state the scheme receives
    /// ([`PhysicalModel::fields`]), in the order of that state.
    ///
    /// A [`CompositeModel`](crate::model::CompositeModel) sums models that
    /// define the same fields: give every field of the sum, those the scheme
    /// leaves alone included. For several fields, the scheme receives and
    /// returns a [`ContextValue::Fields`], with a zero divergence for a field
    /// it does not transport.
    ///
    /// Without this call, the model defines no field.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use std::sync::Arc;
    /// # use oxiflow::context::{OxiflowError, PhysicalQuantity};
    /// # use oxiflow::mesh::UniformGrid1D;
    /// # use oxiflow::model::{DiscretizedModel, FieldDefinition, FieldRank, PhysicalModel};
    /// # use oxiflow::operators::{fv::FVUpwindFlux, FluxBoundary};
    /// # let grid = Arc::new(UniformGrid1D::new(50, 0.0, 1.0)?);
    /// # let scheme = Arc::new(FVUpwindFlux::new(1.0, 0.0, FluxBoundary::Conditions));
    /// let solute =
    ///     FieldDefinition::new("c", PhysicalQuantity::concentration(), FieldRank::Scalar);
    /// let model = DiscretizedModel::new(scheme, grid, "advection").with_fields(vec![solute]);
    /// assert_eq!(model.fields().len(), 1);
    /// # Ok::<(), OxiflowError>(())
    /// ```
    pub fn with_fields(mut self, fields: Vec<FieldDefinition>) -> Self {
        self.fields = fields;
        self
    }
}

impl<Op: FluxDivergenceOperator> RequiresContext for DiscretizedModel<Op> {
    fn required_variables(&self) -> Vec<ContextVariable> {
        self.scheme.required_variables()
    }

    fn optional_variables(&self) -> Vec<ContextVariable> {
        self.scheme.optional_variables()
    }

    fn depends_on(&self) -> Vec<ContextVariable> {
        self.scheme.depends_on()
    }

    fn priority(&self) -> u32 {
        self.scheme.priority()
    }
}

impl<Op: FluxDivergenceOperator> PhysicalModel for DiscretizedModel<Op> {
    fn compute_physics(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        negate_context_value(self.scheme.apply(state, &self.mesh, ctx)?)
    }

    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        // DiscretizedModel represents the flux term only, not the physical
        // initial condition — delegates to the mesh for sizing, zero
        // elsewhere. The real initial condition comes from whichever
        // PhysicalModel composed alongside it (CompositeModel::initial_state
        // uses its first operand).
        ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 0.0))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> Option<&str> {
        Some("discretized model — wraps a FluxDivergenceOperator as -∇·F(u, ∇u) (DA-038)")
    }

    fn fields(&self) -> Vec<FieldDefinition> {
        self.fields.clone()
    }

    /// The speed of the wrapped scheme
    /// ([DA-073](https://github.com/biface/oxiflow/issues/229)): always declared, since every
    /// [`FluxDivergenceOperator`] states one.
    fn max_wave_speed(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<Option<f64>, OxiflowError> {
        self.scheme.max_wave_speed(state, ctx).map(Some)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::structured::UniformGrid1D;
    use crate::operators::fv::FVUpwindFlux;
    use crate::operators::FluxBoundary;

    /// Minimal `FluxDivergenceOperator` fixture: returns a constant field,
    /// declares one required variable to exercise delegation.
    struct ConstantFlux(f64);

    impl RequiresContext for ConstantFlux {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![ContextVariable::Time]
        }
    }

    impl FluxDivergenceOperator for ConstantFlux {
        type MeshType = UniformGrid1D;

        fn apply(
            &self,
            field: &ContextValue,
            _mesh: &Self::MeshType,
            _ctx: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            let n = field.as_scalar_field()?.len();
            Ok(ContextValue::ScalarField(DVector::from_element(n, self.0)))
        }

        fn stencil_radius(&self) -> usize {
            // Constant output, no neighbor access at all.
            0
        }

        fn max_wave_speed(
            &self,
            _field: &ContextValue,
            _ctx: &ComputeContext,
        ) -> Result<f64, OxiflowError> {
            // Constant output, nothing is transported.
            Ok(0.0)
        }
    }

    fn fixture(value: f64) -> DiscretizedModel<ConstantFlux> {
        let mesh = Arc::new(UniformGrid1D::new(4, 0.0, 1.0).unwrap());
        DiscretizedModel::new(Arc::new(ConstantFlux(value)), mesh, "constant_flux_test")
    }

    #[test]
    fn compute_physics_negates_scheme_output() {
        let model = fixture(3.0);
        let state = ContextValue::ScalarField(DVector::from_element(4, 0.0));
        let ctx = ComputeContext::new(0.0, 0.01);
        let result = model.compute_physics(&state, &ctx).unwrap();
        assert!(result
            .as_scalar_field()
            .unwrap()
            .iter()
            .all(|&v| (v + 3.0).abs() < 1e-12));
    }

    #[test]
    fn max_wave_speed_is_that_of_the_scheme() {
        let mesh = Arc::new(UniformGrid1D::new(4, 0.0, 1.0).unwrap());
        let scheme = Arc::new(FVUpwindFlux::new(-2.0, 0.1, FluxBoundary::Periodic));
        let model = DiscretizedModel::new(scheme, mesh, "upwind_speed_test");
        let state = ContextValue::ScalarField(DVector::from_element(4, 1.0));
        let ctx = ComputeContext::new(0.0, 0.01);
        assert_eq!(model.max_wave_speed(&state, &ctx).unwrap(), Some(2.0));
    }

    #[test]
    fn required_variables_delegates_to_scheme() {
        let model = fixture(1.0);
        assert_eq!(model.required_variables(), vec![ContextVariable::Time]);
    }

    #[test]
    fn initial_state_is_zero_sized_from_mesh() {
        let model = fixture(1.0);
        let mesh = UniformGrid1D::new(6, 0.0, 1.0).unwrap();
        let state = model.initial_state(&mesh);
        let field = state.as_scalar_field().unwrap();
        assert_eq!(field.len(), 6);
        assert!(field.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn name_returns_identifier() {
        let model = fixture(1.0);
        assert_eq!(model.name(), "constant_flux_test");
    }

    #[test]
    fn negate_context_value_rejects_boolean() {
        let err = negate_context_value(ContextValue::Boolean(true)).unwrap_err();
        assert!(matches!(err, OxiflowError::TypeMismatch { .. }));
    }

    #[test]
    fn the_fields_are_those_given_in_their_order() {
        use crate::context::quantity::PhysicalQuantity;
        use crate::model::fields::FieldRank;

        let scalar = |name, quantity| FieldDefinition::new(name, quantity, FieldRank::Scalar);
        let fields = vec![
            scalar("t", PhysicalQuantity::temperature()),
            scalar("c", PhysicalQuantity::concentration()),
        ];
        assert!(fixture(1.0).fields().is_empty());
        assert_eq!(fixture(1.0).with_fields(fields.clone()).fields(), fields);
    }

    #[test]
    fn negate_context_value_reaches_every_field() {
        let field = |x| ContextValue::ScalarField(DVector::from_element(2, x));
        assert_eq!(
            negate_context_value(ContextValue::Fields(vec![field(1.0), field(-2.0)])).unwrap(),
            ContextValue::Fields(vec![field(-1.0), field(2.0)])
        );
        assert!(
            negate_context_value(ContextValue::Fields(vec![ContextValue::Boolean(true)])).is_err()
        );
    }
}
