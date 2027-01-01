//! # Module `solver::initialisation`
//!
//! Production of the initial state of a domain
//! ([DA-074](https://github.com/biface/oxiflow/issues/233), item 6).
//!
//! The solvers and the orchestrator run this step once, before the first
//! time step. It has three parts.
//!
//! 1. **Source**, in order of precedence:
//!    - values prescribed from outside the model, a snapshot included, by
//!      [`PrescribedInitialState`](crate::model::PrescribedInitialState);
//!    - an [`Expression`] given to the domain for a field
//!      ([`Domain::with_initial_expression`],
//!      [`Domain::with_field_initial_expression`]); the fields without one
//!      come from the two sources below;
//!    - the physical initial condition of the model
//!      ([`PhysicalModel::initial_condition`](crate::model::PhysicalModel::initial_condition)),
//!      a function of position and time, for the fields the model defines;
//!    - the state the model builds on the domain mesh
//!      ([`PhysicalModel::initial_state`](crate::model::PhysicalModel::initial_state)).
//! 2. **Method**: an expression and a physical initial condition are
//!    evaluated at the position of each unknown of the support of the field.
//!    A support whose unknowns have no position is refused.
//! 3. **Completion**: [`Solver::complete_initial_state`](crate::solver::Solver::complete_initial_state)
//!    lets the integrator give their values to the algebraic fields. By
//!    default, it refuses a model that defines one.
//!
//! Every size is derived from the field definitions and their supports, and
//! the state is checked against them where it is built: it is built once per
//! run.
//!
//! ## No parallel dispatch
//!
//! The evaluation of an initial condition is a loop over the unknowns run
//! once per run, and it stays sequential
//! ([DA-048](https://github.com/biface/oxiflow/issues/140)): it takes the
//! time of a few steps of the cheapest model, a three-point stencil, against
//! the thousands of steps of a run at the sizes where a dispatch would pay
//! ([#235](https://github.com/biface/oxiflow/issues/235)).

use std::borrow::Cow;

use nalgebra::{DMatrix, DVector};

use crate::context::error::OxiflowError;
use crate::context::quantity::PhysicalQuantity;
use crate::context::value::ContextValue;
use crate::discretization::{Discretization, FieldSupport};
use crate::expression::Expression;
use crate::model::fields::{Evolution, FieldDefinition, FieldRank};
use crate::model::traits::PointwiseField;
use crate::solver::scenario::Domain;

/// The initial state of `domain` at time `t`, checked against the supports
/// of its fields. See the [module docs](self) for where it comes from.
///
/// A caller that drives
/// [`SteppableSolver::step`](crate::solver::methods::SteppableSolver::step)
/// in its own loop starts from this state. The boundary conditions are not
/// applied to it.
///
/// # Errors
///
/// `OxiflowError::InvalidDomain`, naming the domain and the field, if:
///
/// - two fields of the model share a name or a quantity;
/// - a support is bound to a field the model does not define, or two are
///   bound to the same field;
/// - a support is empty, or has another spatial dimension than the mesh;
/// - a field has no component;
/// - the initial state does not have the shape derived from the supports;
/// - an evolutive field has neither an expression nor an initial condition,
///   when another one has;
/// - an expression is given for a field the model does not define, twice for
///   the same field, without naming one of several, or reads a coordinate
///   the support does not have;
/// - a field does not have one expression per component.
///
/// `OxiflowError::PreconditionFailed` if the initial condition of a field
/// must be evaluated on a support without positions.
///
/// `OxiflowError::Expression` if an expression has no value at an unknown,
/// naming the field, the position and the time; the error of the initial
/// condition of the model, if it returns one.
///
/// # Examples
///
/// The same condition on two supports:
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::context::{ComputeContext, ContextValue, ContextVariable, OxiflowError, PhysicalQuantity};
/// use oxiflow::discretization::FieldSupport;
/// use oxiflow::mesh::UniformGrid1D;
/// use oxiflow::model::{FieldDefinition, FieldRank, PhysicalModel, PointwiseField, RequiresContext};
/// use oxiflow::solver::{initialisation::initial_state, Domain};
///
/// struct Heat;
///
/// impl RequiresContext for Heat {
///     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
/// }
///
/// impl PhysicalModel for Heat {
///     fn compute_physics(&self, state: &ContextValue, _: &ComputeContext)
///         -> Result<ContextValue, OxiflowError> { Ok(state.clone()) }
///
///     fn fields(&self) -> Vec<FieldDefinition> {
///         vec![FieldDefinition::new("temperature", PhysicalQuantity::temperature(), FieldRank::Scalar)]
///     }
///
///     fn initial_condition(&self, _field: &FieldDefinition) -> Option<PointwiseField<'_>> {
///         Some(Box::new(|x, _t, out| { out[0] = 300.0 + 10.0 * x[0]; Ok(()) }))
///     }
///
///     fn name(&self) -> &str { "heat" }
/// }
///
/// let bar = Domain::new("bar", Box::new(Heat), Box::new(UniformGrid1D::new(3, 0.0, 1.0)?));
/// assert_eq!(initial_state(&bar, 0.0)?.as_scalar_field()?.as_slice(), &[300.0, 305.0, 310.0]);
///
/// let centres = Arc::new(UniformGrid1D::new(2, 0.25, 0.75)?);
/// let bar = bar.with_field_support("temperature", FieldSupport::Mesh(centres));
/// assert_eq!(initial_state(&bar, 0.0)?.as_scalar_field()?.as_slice(), &[302.5, 307.5]);
/// # Ok::<(), OxiflowError>(())
/// ```
pub fn initial_state(domain: &Domain, t: f64) -> Result<ContextValue, OxiflowError> {
    let definitions = domain.model.fields();
    let fields = resolve_fields(domain, &definitions)?;
    let nodes = FieldDefinition::new("", PhysicalQuantity::custom(""), FieldRank::Scalar);
    let undefined = [ResolvedField {
        definition: &nodes,
        defined: false,
        support: FieldSupport::Mesh(domain.mesh.clone()),
        components: 1,
    }];
    let starting = if fields.is_empty() {
        &undefined[..]
    } else {
        &fields[..]
    };
    let expressions = resolve_expressions(domain, starting)?;
    let state = match domain.model.prescribed_state() {
        Some(state) => state.clone(),
        None => evaluate_conditions(domain, starting, &expressions, t)?
            .unwrap_or_else(|| domain.model.initial_state(domain.mesh.as_ref())),
    };
    check_state(domain, &fields, &state)?;
    Ok(state)
}

/// What a field of a domain starts from, written as data.
pub(crate) struct InitialExpression {
    /// Name of the field; `None` for the only one of the domain.
    pub(crate) field: Option<Cow<'static, str>>,
    /// One expression per component.
    pub(crate) components: Vec<Expression>,
}

/// A field with the support its domain places it on, and the number of
/// components it has there.
struct ResolvedField<'a> {
    definition: &'a FieldDefinition,
    /// `false` for the state of a model that defines no field: a scalar on
    /// the nodes of the mesh, of which only an expression makes use.
    defined: bool,
    support: FieldSupport,
    components: usize,
}

/// Places the fields of the model of `domain` on their supports, and checks
/// the definitions and the bindings.
fn resolve_fields<'a>(
    domain: &Domain,
    definitions: &'a [FieldDefinition],
) -> Result<Vec<ResolvedField<'a>>, OxiflowError> {
    for (i, field) in definitions.iter().enumerate() {
        for other in &definitions[..i] {
            if other.name == field.name {
                return Err(invalid(domain, &field.name, "defined twice by the model"));
            }
            if other.quantity == field.quantity {
                let message = format!("same quantity as field '{}'", other.name);
                return Err(invalid(domain, &field.name, message));
            }
        }
    }

    let bound = domain.bound_supports();
    for (i, (name, _)) in bound.iter().enumerate() {
        if !definitions.iter().any(|field| field.name == *name) {
            let message = "bound to a support, but the model does not define it";
            return Err(invalid(domain, name, message));
        }
        if bound[..i].iter().any(|(other, _)| other == name) {
            return Err(invalid(domain, name, "bound to a support twice"));
        }
    }

    let supports = domain.supports();
    let dimension = domain.mesh.spatial_dimension();
    definitions
        .iter()
        .map(|definition| {
            let support = supports.of(&definition.name);
            if support.spatial_dimension() != dimension {
                let message = format!(
                    "its support has {} spatial dimension(s), the mesh has {dimension}",
                    support.spatial_dimension()
                );
                return Err(invalid(domain, &definition.name, message));
            }
            if support.n_dof() == 0 {
                return Err(invalid(domain, &definition.name, "its support is empty"));
            }
            let components = definition.rank.components(dimension);
            if components == 0 {
                return Err(invalid(domain, &definition.name, "it has no component"));
            }
            Ok(ResolvedField {
                definition,
                defined: true,
                support,
                components,
            })
        })
        .collect()
}

/// The expressions the domain gives for each of `fields`, checked against
/// them.
fn resolve_expressions<'a>(
    domain: &'a Domain,
    fields: &[ResolvedField],
) -> Result<Vec<Option<&'a [Expression]>>, OxiflowError> {
    let mut resolved = vec![None; fields.len()];
    for InitialExpression { field, components } in domain.initial_expressions() {
        let i = match (field, fields) {
            (Some(name), _) => fields
                .iter()
                .position(|field| field.defined && field.definition.name == *name)
                .ok_or_else(|| {
                    let message = "starts from an expression, but the model does not define it";
                    invalid(domain, name, message)
                })?,
            (None, [_]) => 0,
            (None, _) => {
                let names: Vec<_> = fields.iter().map(|f| &*f.definition.name).collect();
                return Err(OxiflowError::InvalidDomain(format!(
                    "domain '{}': an initial expression names no field, the model defines \
                     several: {}",
                    domain.id,
                    names.join(", ")
                )));
            }
        };
        let field = &fields[i];
        let refuse = |message: String| Err(field.refused(domain, message));
        if components.len() != field.components {
            return refuse(format!(
                "it has {} component(s), {} initial expression(s) are given",
                field.components,
                components.len()
            ));
        }
        for expression in components {
            match expression.check_dimension(field.support.spatial_dimension()) {
                Err(OxiflowError::Expression { error, .. }) => {
                    return refuse(format!("initial expression: {error}"))
                }
                other => other?,
            }
        }
        if resolved[i].replace(&components[..]).is_some() {
            return refuse("two initial expressions are given".to_string());
        }
    }
    Ok(resolved)
}

/// The initial condition `components` describe.
fn from_expressions<'a>(
    domain: &'a Domain,
    field: &'a ResolvedField,
    components: &'a [Expression],
) -> PointwiseField<'a> {
    Box::new(move |x, t, out| {
        for (k, (value, expression)) in out.iter_mut().zip(components).enumerate() {
            *value = expression
                .evaluate(x, t)
                .map_err(|error| error.evaluated_for(|| field.place(domain, Some(k), x, t)))?;
        }
        Ok(())
    })
}

/// Evaluates `expressions` and the initial conditions the model gives for the
/// other `fields`; `None` if there are none.
///
/// If the model gives no condition, a field without an expression comes from
/// the state the model builds. An algebraic field without any source starts
/// from zero: the integrator that accepts it computes its values.
fn evaluate_conditions(
    domain: &Domain,
    fields: &[ResolvedField],
    expressions: &[Option<&[Expression]>],
    t: f64,
) -> Result<Option<ContextValue>, OxiflowError> {
    let own: Vec<_> = fields
        .iter()
        .map(|field| {
            let condition = || domain.model.initial_condition(field.definition);
            field.defined.then(condition).flatten()
        })
        .collect();
    let model_gives_conditions = own.iter().any(Option::is_some);
    let conditions: Vec<_> = own
        .into_iter()
        .zip(fields.iter().zip(expressions))
        .map(|(own, (field, expressions))| match expressions {
            Some(components) => Some(from_expressions(domain, field, components)),
            None => own,
        })
        .collect();
    if conditions.iter().all(Option::is_none) {
        return Ok(None);
    }

    let mut built = None;
    if !model_gives_conditions && conditions.iter().any(Option::is_none) {
        let state = domain.model.initial_state(domain.mesh.as_ref());
        if !matches!(state.as_fields(), Ok([])) {
            check_state(domain, fields, &state)?;
            built = Some(state);
        }
    }

    let mut values = fields
        .iter()
        .zip(&conditions)
        .enumerate()
        .map(|(i, (field, condition))| match (condition, &built) {
            (Some(condition), _) => evaluate(domain, field, condition, t),
            (None, Some(state)) => Ok(state.as_fields()?[i].clone()),
            (None, None) if field.definition.evolution == Evolution::Algebraic => Ok(field.zeros()),
            (None, None) => {
                let message = "other fields have an initial condition or an expression, not it";
                Err(field.refused(domain, message))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(if values.len() == 1 {
        values.remove(0)
    } else {
        ContextValue::Fields(values)
    }))
}

/// Values of `condition` at the positions of the unknowns of `field`.
fn evaluate(
    domain: &Domain,
    field: &ResolvedField,
    condition: &PointwiseField,
    t: f64,
) -> Result<ContextValue, OxiflowError> {
    let condition = |x: &[f64], out: &mut [f64]| {
        condition(x, t, out)
            .map_err(|error| error.evaluated_for(|| field.place(domain, None, x, t)))
    };
    let mut value = field.zeros();
    match &mut value {
        ContextValue::ScalarField(v) => field
            .support
            .try_for_each_position(|i, x| condition(x, &mut v.as_mut_slice()[i..=i]))?,
        ContextValue::VectorField(m) => {
            let mut row = vec![0.0; field.components];
            field.support.try_for_each_position(|i, x| {
                condition(x, &mut row)?;
                for (entry, component) in m.row_mut(i).iter_mut().zip(&row) {
                    *entry = *component;
                }
                Ok(())
            })?;
        }
        _ => unreachable!("ResolvedField::zeros returns a ScalarField or a VectorField"),
    }
    Ok(value)
}

impl ResolvedField<'_> {
    fn is_scalar(&self) -> bool {
        self.definition.rank == FieldRank::Scalar
    }

    /// Where a condition is evaluated, for the error of an expression.
    fn place(&self, domain: &Domain, component: Option<usize>, x: &[f64], t: f64) -> String {
        let field = if self.defined {
            format!(" of field '{}'", self.definition.name)
        } else {
            String::new()
        };
        let component = match component {
            Some(k) if self.components > 1 => format!(", component {k}"),
            _ => String::new(),
        };
        let domain = &domain.id;
        format!("domain '{domain}', initial condition{field}{component} at {x:?}, t = {t}")
    }

    /// An error about this field, or about the state of a model that defines
    /// none.
    fn refused(&self, domain: &Domain, message: impl std::fmt::Display) -> OxiflowError {
        if self.defined {
            invalid(domain, &self.definition.name, message)
        } else {
            OxiflowError::InvalidDomain(format!("domain '{}': {message}", domain.id))
        }
    }

    /// The field, zero everywhere.
    fn zeros(&self) -> ContextValue {
        let rows = self.support.n_dof();
        if self.is_scalar() {
            ContextValue::ScalarField(DVector::zeros(rows))
        } else {
            ContextValue::VectorField(DMatrix::zeros(rows, self.components))
        }
    }

    /// Checks that `value` has the variant and the shape of the field.
    fn check(&self, domain: &Domain, value: &ContextValue) -> Result<(), OxiflowError> {
        let name = &self.definition.name;
        let (rows, columns) = match value {
            ContextValue::ScalarField(v) if self.is_scalar() => (v.len(), 1),
            ContextValue::VectorField(m) if !self.is_scalar() => m.shape(),
            other => {
                let expected = if self.is_scalar() {
                    "ScalarField"
                } else {
                    "VectorField"
                };
                let message = format!(
                    "its initial state is a {}, a {expected} is expected",
                    other.variant_name()
                );
                return Err(invalid(domain, name, message));
            }
        };
        let n_dof = self.support.n_dof();
        if rows != n_dof {
            let message =
                format!("its initial state has {rows} rows, its support has {n_dof} unknowns");
            return Err(invalid(domain, name, message));
        }
        if columns != self.components {
            let message = format!(
                "its initial state has {columns} component(s), its definition gives {}",
                self.components
            );
            return Err(invalid(domain, name, message));
        }
        Ok(())
    }
}

/// Checks that `state` has the shape of `fields`; for a model that defines
/// none, that it has one row per node of the mesh.
fn check_state(
    domain: &Domain,
    fields: &[ResolvedField],
    state: &ContextValue,
) -> Result<(), OxiflowError> {
    let fail = |message: String| {
        Err(OxiflowError::InvalidDomain(format!(
            "domain '{}': {message}",
            domain.id
        )))
    };
    let n_dof = domain.mesh.n_dof();
    match (fields, state) {
        ([], ContextValue::Fields(values)) if values.is_empty() => fail(format!(
            "model '{}' gives no initial state, and defines no field to evaluate an initial \
             condition for",
            domain.model.name()
        )),
        (_, ContextValue::Fields(values)) if values.is_empty() => fail(format!(
            "model '{}' gives neither an initial condition nor an initial state",
            domain.model.name()
        )),
        ([field], state) => field.check(domain, state),
        ([], ContextValue::ScalarField(v)) if v.len() != n_dof => fail(format!(
            "initial state has {} rows, its mesh has {n_dof} nodes",
            v.len()
        )),
        ([], ContextValue::VectorField(m)) if m.nrows() != n_dof => fail(format!(
            "initial state has {} rows, its mesh has {n_dof} nodes",
            m.nrows()
        )),
        // `Scalar`, `Matrix`…: not sized by the mesh.
        ([], state) if !state.is_fields() => Ok(()),
        (fields, ContextValue::Fields(values)) if values.len() == fields.len() => fields
            .iter()
            .zip(values)
            .try_for_each(|(field, value)| field.check(domain, value)),
        (fields, state) => fail(format!(
            "the initial state holds {} field(s), the model defines {}",
            state.as_fields().map_or(1, <[_]>::len),
            fields.len()
        )),
    }
}

/// Refuses a model that defines an algebraic field: the default of
/// [`Solver::complete_initial_state`](crate::solver::Solver::complete_initial_state).
pub(crate) fn refuse_algebraic_fields(domain: &Domain) -> Result<(), OxiflowError> {
    match domain
        .model
        .fields()
        .iter()
        .find(|field| field.evolution == Evolution::Algebraic)
    {
        Some(field) => Err(invalid(
            domain,
            &field.name,
            "algebraic, which this integrator does not support",
        )),
        None => Ok(()),
    }
}

fn invalid(domain: &Domain, field: &str, message: impl std::fmt::Display) -> OxiflowError {
    OxiflowError::InvalidDomain(format!(
        "domain '{}', field '{field}': {message}",
        domain.id
    ))
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;
    use crate::boundary::{BoundaryCondition, Outflow, Target};
    use crate::context::{ComputeContext, ContextVariable, PhysicalQuantity};
    use crate::discretization::support::tests::{Midpoints, Modes};
    use crate::mesh::BoundaryRegion;
    use crate::mesh::{Mesh, UniformGrid1D};
    use crate::model::Transport;
    use crate::model::{DefinedFields, PhysicalModel, PrescribedInitialState, RequiresContext};
    use crate::solver::config::{IntegratorKind, StepControl, TimeConfiguration};
    use crate::solver::methods::{DoPri45Solver, ForwardEulerSolver};
    use crate::solver::{Scenario, Solver, SolverConfiguration};

    /// `DefinedFields` with a condition for its first `given` fields:
    /// component `k` of the field starts from `x + 10·k + t`.
    struct Conditions {
        model: DefinedFields,
        given: usize,
    }

    impl RequiresContext for Conditions {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![]
        }
    }

    impl PhysicalModel for Conditions {
        fn compute_physics(
            &self,
            state: &ContextValue,
            ctx: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            self.model.compute_physics(state, ctx)
        }

        fn name(&self) -> &str {
            "conditions"
        }

        fn fields(&self) -> Vec<FieldDefinition> {
            self.model.fields()
        }

        fn initial_condition(&self, field: &FieldDefinition) -> Option<PointwiseField<'_>> {
            let k = self.model.fields.iter().position(|f| f == field)?;
            (k < self.given).then(|| -> PointwiseField<'_> {
                Box::new(|x, t, out| {
                    for (k, value) in out.iter_mut().enumerate() {
                        *value = x[0] + 10.0 * k as f64 + t;
                    }
                    Ok(())
                })
            })
        }
    }

    fn grid(n: usize) -> UniformGrid1D {
        UniformGrid1D::new(n, 0.0, 1.0).unwrap()
    }

    fn midpoints() -> FieldSupport {
        FieldSupport::Nodal(Arc::new(Midpoints(Arc::new(grid(5)))))
    }

    /// Pressure on 5 nodes, velocity on the 4 midpoints.
    fn staggered(model: impl PhysicalModel + 'static) -> Domain {
        Domain::new("pipe", Box::new(model), Box::new(grid(5)))
            .with_field_support("velocity", midpoints())
    }

    fn acoustic(given: usize) -> Conditions {
        Conditions {
            model: DefinedFields::acoustic(),
            given,
        }
    }

    fn scalar(n: usize) -> ContextValue {
        ContextValue::ScalarField(DVector::zeros(n))
    }

    fn vector(n: usize, components: usize) -> ContextValue {
        ContextValue::VectorField(DMatrix::zeros(n, components))
    }

    fn prescribed(state: ContextValue) -> Domain {
        staggered(PrescribedInitialState::new(
            Box::new(DefinedFields::acoustic()),
            state,
        ))
    }

    /// Checks that `domain` is refused, by `Scenario::validate` too, with an
    /// error that names it and `field`, and holds `reason`.
    fn assert_refused(domain: Domain, field: &str, reason: &str) {
        let err = initial_state(&domain, 0.0).unwrap_err();
        let OxiflowError::InvalidDomain(message) = &err else {
            panic!("{err:?}");
        };
        let place = format!("domain '{}', field '{field}'", domain.id);
        assert!(
            message.contains(&place) && message.contains(reason),
            "{message}"
        );
        let scenario = Scenario::multi(vec![domain]).unwrap();
        assert!(matches!(
            scenario.validate(),
            Err(OxiflowError::InvalidDomain(other)) if other == *message
        ));
    }

    // ── Evaluation ───────────────────────────────────────────────────────────

    #[test]
    fn a_condition_is_evaluated_at_the_unknowns_of_each_field() {
        let state = initial_state(&staggered(acoustic(2)), 100.0).unwrap();
        let [pressure, velocity] = state.as_fields().unwrap() else {
            panic!("{state:?}");
        };
        assert_eq!(
            pressure.as_scalar_field().unwrap().as_slice(),
            &[100.0, 100.25, 100.5, 100.75, 101.0]
        );
        let velocity = velocity.as_vector_field().unwrap();
        assert_eq!(velocity.shape(), (4, 1));
        assert_eq!(velocity.as_slice(), &[100.125, 100.375, 100.625, 100.875]);
    }

    #[test]
    fn the_components_of_a_field_are_evaluated_together() {
        let species = FieldDefinition::new(
            "species",
            PhysicalQuantity::concentration(),
            FieldRank::Components(2),
        );
        let model = Conditions {
            model: DefinedFields {
                fields: vec![species],
            },
            given: 1,
        };
        let domain = Domain::new("column", Box::new(model), Box::new(grid(3)));
        assert_eq!(
            initial_state(&domain, 0.0).unwrap(),
            ContextValue::VectorField(DMatrix::from_row_slice(
                3,
                2,
                &[0.0, 10.0, 0.5, 10.5, 1.0, 11.0]
            ))
        );
    }

    /// A model that describes the same start both ways, or one.
    struct Bump {
        condition: bool,
        built: Arc<AtomicUsize>,
    }

    impl Bump {
        fn at(x: f64) -> f64 {
            (-100.0 * (x - 0.3).powi(2)).exp()
        }
    }

    impl RequiresContext for Bump {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![]
        }
    }

    impl PhysicalModel for Bump {
        fn compute_physics(
            &self,
            state: &ContextValue,
            _ctx: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            Ok(state.clone())
        }

        fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
            self.built.fetch_add(1, Ordering::Relaxed);
            ContextValue::ScalarField(DVector::from_fn(mesh.n_dof(), |i, _| {
                Self::at(mesh.coordinates(i)[0])
            }))
        }

        fn name(&self) -> &str {
            "bump"
        }

        fn fields(&self) -> Vec<FieldDefinition> {
            vec![
                FieldDefinition::new("u", PhysicalQuantity::temperature(), FieldRank::Scalar)
                    .with_transport(Transport::Local),
            ]
        }

        fn initial_condition(&self, _field: &FieldDefinition) -> Option<PointwiseField<'_>> {
            self.condition.then(|| -> PointwiseField<'_> {
                Box::new(|x, _t, out| {
                    out[0] = Self::at(x[0]);
                    Ok(())
                })
            })
        }
    }

    #[test]
    fn condition_and_initial_state_describe_the_same_start() {
        let built = Arc::new(AtomicUsize::new(0));
        let state = |condition| {
            let model = Bump {
                condition,
                built: Arc::clone(&built),
            };
            let domain = Domain::new("bar", Box::new(model), Box::new(grid(33)));
            initial_state(&domain, 0.0).unwrap()
        };
        let from_condition = state(true);
        assert_eq!(built.load(Ordering::Relaxed), 0);
        assert_eq!(from_condition, state(false));
        assert_eq!(built.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_run_builds_the_initial_state_once() {
        let fixed = StepControl::Fixed { dt: 0.1 };
        let adaptive = StepControl::Adaptive {
            dt_init: 0.1,
            dt_min: 1e-6,
            dt_max: 0.1,
            rtol: 1e-3,
            atol: 1e-3,
        };
        let solvers: [(&dyn Solver, IntegratorKind, StepControl); 2] = [
            (&ForwardEulerSolver, IntegratorKind::Euler, fixed),
            (&DoPri45Solver, IntegratorKind::DoPri45, adaptive),
        ];
        for (solver, kind, control) in solvers {
            let built = Arc::new(AtomicUsize::new(0));
            let model = Bump {
                condition: false,
                built: Arc::clone(&built),
            };
            let scenario = Scenario::single(Box::new(model), Box::new(grid(5)));
            let config = SolverConfiguration::new(TimeConfiguration::new(0.2, control), kind);
            solver.solve(&scenario, &config).unwrap();
            assert_eq!(built.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn the_error_of_a_condition_names_the_field_the_position_and_the_time() {
        use crate::expression::Expression;

        /// Starts from 1 / (x − 0.5) + t.
        struct Pole;
        impl RequiresContext for Pole {
            fn required_variables(&self) -> Vec<ContextVariable> {
                vec![]
            }
        }
        impl PhysicalModel for Pole {
            fn compute_physics(
                &self,
                state: &ContextValue,
                _ctx: &ComputeContext,
            ) -> Result<ContextValue, OxiflowError> {
                Ok(state.clone())
            }
            fn name(&self) -> &str {
                "pole"
            }
            fn fields(&self) -> Vec<FieldDefinition> {
                let u = PhysicalQuantity::temperature();
                vec![FieldDefinition::new("u", u, FieldRank::Components(2))]
            }
            fn initial_condition(&self, _: &FieldDefinition) -> Option<PointwiseField<'_>> {
                let pole = 1.0 / (Expression::Coord(0) - 0.5) + Expression::Time;
                Some(Box::new(move |x, t, out| {
                    out.fill(pole.evaluate(x, t)?);
                    Ok(())
                }))
            }
        }
        let domain = Domain::new("bar", Box::new(Pole), Box::new(grid(5)));
        let err = initial_state(&domain, 2.0).unwrap_err().to_string();
        let place = "domain 'bar', initial condition of field 'u' at [0.5], t = 2:";
        assert!(err.contains(place), "{err}");
        assert!(err.contains("division is not defined"), "{err}");
    }

    // ── Precedence ───────────────────────────────────────────────────────────

    #[test]
    fn a_prescribed_state_takes_precedence_over_the_condition() {
        let state = ContextValue::Fields(vec![scalar(5), vector(4, 1)]);
        let model = PrescribedInitialState::new(Box::new(acoustic(2)), state.clone());
        assert_eq!(initial_state(&staggered(model), 0.0).unwrap(), state);
    }

    #[test]
    fn a_model_that_gives_no_start_is_refused() {
        for (model, reason) in [
            (acoustic(0), "neither an initial condition nor"),
            (
                Conditions {
                    model: DefinedFields::default(),
                    given: 0,
                },
                "defines no field",
            ),
        ] {
            let domain = Domain::new("pipe", Box::new(model), Box::new(grid(5)));
            let err = initial_state(&domain, 0.0).unwrap_err().to_string();
            assert!(
                err.contains("'pipe'") && err.contains("'conditions'") && err.contains(reason),
                "{err}"
            );
        }
        assert_refused(staggered(acoustic(1)), "velocity", "not it");
    }

    // ── Expressions ──────────────────────────────────────────────────────────

    fn x() -> Expression {
        Expression::Coord(0)
    }

    /// The conditions of `Conditions`, written as expressions.
    fn condition(component: usize) -> Expression {
        x() + 10.0 * component as f64 + Expression::Time
    }

    /// One field of `components` components on the nodes of `mesh`, without
    /// an initial condition of its own.
    fn one_field(rank: FieldRank, mesh: impl Mesh + 'static) -> Domain {
        let u = FieldDefinition::new("u", PhysicalQuantity::temperature(), rank);
        let model = DefinedFields { fields: vec![u] };
        Domain::new("bar", Box::new(model), Box::new(mesh))
    }

    #[test]
    fn an_expression_starts_a_field_as_the_condition_of_the_model() {
        // Two supports; the time of the start read by both.
        let expected = initial_state(&staggered(acoustic(2)), 0.3).unwrap();
        let expressed = staggered(acoustic(0))
            .with_field_initial_expression("velocity", [condition(0)])
            .with_field_initial_expression("pressure", [condition(0)]);
        assert_eq!(initial_state(&expressed, 0.3).unwrap(), expected);

        let several = |given| Conditions {
            model: DefinedFields {
                fields: vec![FieldDefinition::new(
                    "species",
                    PhysicalQuantity::concentration(),
                    FieldRank::Components(3),
                )],
            },
            given,
        };
        let domain = |given| Domain::new("tank", Box::new(several(given)), Box::new(grid(4)));
        let expressed = domain(0).with_field_initial_expression("species", (0..3).map(condition));
        let expected = initial_state(&domain(1), 0.3).unwrap();
        assert_eq!(expected.as_vector_field().unwrap().shape(), (4, 3));
        assert_eq!(initial_state(&expressed, 0.3).unwrap(), expected);
    }

    #[test]
    fn one_expression_describes_the_state_whatever_the_dimension() {
        let radius = |axes: usize| {
            (0..axes)
                .map(|axis| Expression::Coord(axis).powi(2))
                .reduce(|a, b| a + b)
                .unwrap()
        };
        use crate::mesh::{NodeCoordinates, UnstructuredMesh2D};
        let nodes = NodeCoordinates::new([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]]);
        let triangle = UnstructuredMesh2D::new(nodes, vec![[0, 1, 2]]).unwrap();
        let plane = one_field(FieldRank::Scalar, triangle).with_initial_expression(radius(2));
        let start = initial_state(&plane, 0.0).unwrap();
        assert_eq!(
            start.as_scalar_field().unwrap().as_slice(),
            [0.0, 9.0, 25.0]
        );

        let line = one_field(FieldRank::Scalar, grid(3)).with_initial_expression(radius(1));
        let start = initial_state(&line, 0.0).unwrap();
        assert_eq!(
            start.as_scalar_field().unwrap().as_slice(),
            [0.0, 0.25, 1.0]
        );
    }

    #[test]
    fn a_field_without_an_expression_keeps_the_start_of_the_model() {
        // Given as conditions...
        let expected = initial_state(&staggered(acoustic(2)), 1.0).unwrap();
        let domain = staggered(acoustic(2)).with_field_initial_expression("pressure", [7.0.into()]);
        let start = initial_state(&domain, 1.0).unwrap();
        let start = start.as_fields().unwrap();
        assert_eq!(start[0].as_scalar_field().unwrap().as_slice(), [7.0; 5]);
        assert_eq!(start[1], expected.as_fields().unwrap()[1]);

        // ... or as a state.
        struct Built(DefinedFields);
        impl RequiresContext for Built {
            fn required_variables(&self) -> Vec<ContextVariable> {
                vec![]
            }
        }
        impl PhysicalModel for Built {
            fn compute_physics(
                &self,
                state: &ContextValue,
                ctx: &ComputeContext,
            ) -> Result<ContextValue, OxiflowError> {
                self.0.compute_physics(state, ctx)
            }
            fn initial_state(&self, _mesh: &dyn Mesh) -> ContextValue {
                let velocity = DMatrix::from_element(4, 1, 3.0);
                ContextValue::Fields(vec![scalar(5), ContextValue::VectorField(velocity)])
            }
            fn name(&self) -> &str {
                "built"
            }
            fn fields(&self) -> Vec<FieldDefinition> {
                self.0.fields()
            }
        }
        let domain = staggered(Built(DefinedFields::acoustic()))
            .with_field_initial_expression("pressure", [7.0.into()]);
        let start = initial_state(&domain, 0.0).unwrap();
        let start = start.as_fields().unwrap();
        assert_eq!(start[0].as_scalar_field().unwrap().as_slice(), [7.0; 5]);
        assert_eq!(start[1].as_vector_field().unwrap().as_slice(), [3.0; 4]);
    }

    #[test]
    fn a_field_with_neither_an_expression_nor_a_start_is_refused_unless_algebraic() {
        let pressure = |model| staggered(model).with_field_initial_expression("pressure", [x()]);
        assert_refused(pressure(acoustic(0)), "velocity", "not it");

        let domain =
            algebraic_pressure(0).with_field_initial_expression("velocity", [condition(0)]);
        let expected = initial_state(&algebraic_pressure(1), 0.0).unwrap();
        assert_eq!(initial_state(&domain, 0.0).unwrap(), expected);
    }

    #[test]
    fn a_model_without_fields_starts_from_an_expression_on_the_nodes() {
        let model = || crate::model::ZeroDerivative { initial: 9.0 };
        let bar = || Domain::new("bar", Box::new(model()), Box::new(grid(3)));
        let start = initial_state(&bar().with_initial_expression(x() * 2.0), 0.0).unwrap();
        assert_eq!(start.as_scalar_field().unwrap().as_slice(), [0.0, 1.0, 2.0]);

        let named = bar().with_field_initial_expression("u", [x()]);
        assert_refused(named, "u", "does not define it");
        let twice = bar()
            .with_initial_expression(1.0)
            .with_initial_expression(2.0);
        let err = initial_state(&twice, 0.0).unwrap_err().to_string();
        assert!(
            err.contains("domain 'bar': two initial expressions"),
            "{err}"
        );
    }

    #[test]
    fn a_condition_for_no_field_is_not_read() {
        // It answers whatever the field, but the model defines none.
        struct Undefined;
        impl RequiresContext for Undefined {
            fn required_variables(&self) -> Vec<ContextVariable> {
                vec![]
            }
        }
        impl PhysicalModel for Undefined {
            fn compute_physics(
                &self,
                state: &ContextValue,
                _ctx: &ComputeContext,
            ) -> Result<ContextValue, OxiflowError> {
                Ok(state.clone())
            }
            fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
                scalar(mesh.n_dof())
            }
            fn initial_condition(&self, _: &FieldDefinition) -> Option<PointwiseField<'_>> {
                Some(Box::new(|_x, _t, out| {
                    out[0] = 1.0;
                    Ok(())
                }))
            }
            fn name(&self) -> &str {
                "undefined"
            }
        }
        let domain = Domain::new("bar", Box::new(Undefined), Box::new(grid(3)));
        assert_eq!(initial_state(&domain, 0.0).unwrap(), scalar(3));
    }

    #[test]
    fn a_prescribed_state_takes_precedence_over_an_expression() {
        let state = ContextValue::Fields(vec![scalar(5), vector(4, 1)]);
        let domain =
            prescribed(state.clone()).with_field_initial_expression("pressure", [1.0.into()]);
        assert_eq!(initial_state(&domain, 0.0).unwrap(), state);

        // Also for a model that defines no field, and through a sum of models.
        let own = || Box::new(crate::model::ZeroDerivative { initial: 9.0 });
        let snapshot = PrescribedInitialState::new(own(), scalar(3));
        let sum = crate::model::CompositeModel::new(vec![Box::new(snapshot), own()], "sum");
        let domain = Domain::new("bar", Box::new(sum.unwrap()), Box::new(grid(3)))
            .with_initial_expression(1.0);
        assert_eq!(initial_state(&domain, 0.0).unwrap(), scalar(3));

        // The expression is checked all the same.
        let domain = prescribed(state).with_field_initial_expression("speed", [1.0.into()]);
        assert_refused(domain, "speed", "does not define it");
    }

    #[test]
    fn an_expression_that_does_not_suit_its_field_is_refused() {
        let pipe = || staggered(acoustic(2));
        let twice = pipe()
            .with_field_initial_expression("pressure", [x()])
            .with_field_initial_expression("pressure", [x()]);
        assert_refused(twice, "pressure", "two initial expressions");
        let components = pipe().with_field_initial_expression("velocity", [x(), x()]);
        assert_refused(components, "velocity", "has 1 component(s), 2 initial");
        let none = pipe().with_field_initial_expression("velocity", []);
        assert_refused(none, "velocity", "has 1 component(s), 0 initial");
        let axis = pipe().with_field_initial_expression("velocity", [Expression::Coord(1)]);
        assert_refused(axis, "velocity", "coordinate 1 in dimension 1");

        let err = initial_state(&pipe().with_initial_expression(x()), 0.0);
        let err = err.unwrap_err().to_string();
        assert!(err.contains("defines several: pressure, velocity"), "{err}");
    }

    #[test]
    fn an_expression_without_a_value_is_reported_with_its_place() {
        let pole = 1.0 / (x() - 0.5);
        let domain = one_field(FieldRank::Components(2), grid(5))
            .with_field_initial_expression("u", [x(), pole.clone()]);
        let err = initial_state(&domain, 2.0).unwrap_err();
        assert!(matches!(err, OxiflowError::Expression { .. }), "{err:?}");
        let place = "domain 'bar', initial condition of field 'u', component 1 at [0.5], t = 2:";
        assert!(err.to_string().contains(place), "{err}");

        let scalar = one_field(FieldRank::Scalar, grid(5)).with_initial_expression(pole.clone());
        let err = initial_state(&scalar, 2.0).unwrap_err().to_string();
        assert!(err.contains("of field 'u' at [0.5], t = 2:"), "{err}");

        let model = crate::model::ZeroDerivative { initial: 0.0 };
        let nodes = Domain::new("bar", Box::new(model), Box::new(grid(5)));
        let err = initial_state(&nodes.with_initial_expression(pole), 2.0);
        let err = err.unwrap_err().to_string();
        assert!(err.contains("initial condition at [0.5], t = 2:"), "{err}");
    }

    // ── Bindings ─────────────────────────────────────────────────────────────

    #[test]
    fn a_support_for_an_undefined_field_is_refused() {
        let domain = staggered(acoustic(2)).with_field_support("speed", midpoints());
        assert_refused(domain, "speed", "does not define it");
        // A model without definitions has no field to bind.
        let domain = Domain::new("bar", Box::new(DefinedFields::default()), Box::new(grid(5)))
            .with_field_support("u", midpoints());
        assert_refused(domain, "u", "does not define it");
    }

    #[test]
    fn a_field_bound_twice_is_refused() {
        let domain = staggered(acoustic(2)).with_field_support("velocity", midpoints());
        assert_refused(domain, "velocity", "twice");
    }

    #[test]
    fn a_support_of_another_dimension_or_without_unknowns_is_refused() {
        let bind = |count, dimension| {
            let modes = FieldSupport::General(Arc::new(Modes { count, dimension }));
            Domain::new("pipe", Box::new(acoustic(2)), Box::new(grid(5)))
                .with_field_support("velocity", modes)
        };
        assert_refused(bind(4, 2), "velocity", "2 spatial dimension(s)");
        assert_refused(bind(0, 1), "velocity", "empty");
    }

    #[test]
    fn a_condition_needs_a_support_with_positions() {
        let modes = || {
            FieldSupport::General(Arc::new(Modes {
                count: 4,
                dimension: 1,
            }))
        };
        let domain = Domain::new("pipe", Box::new(acoustic(2)), Box::new(grid(5)))
            .with_field_support("velocity", modes());
        assert!(matches!(
            initial_state(&domain, 0.0),
            Err(OxiflowError::PreconditionFailed { .. })
        ));

        // A prescribed state needs none.
        let state = ContextValue::Fields(vec![scalar(5), vector(4, 1)]);
        let model = PrescribedInitialState::new(Box::new(acoustic(2)), state);
        let domain = Domain::new("pipe", Box::new(model), Box::new(grid(5)))
            .with_field_support("velocity", modes());
        assert!(initial_state(&domain, 0.0).is_ok());
    }

    // ── Definitions ──────────────────────────────────────────────────────────

    #[test]
    fn two_fields_cannot_share_a_name_or_a_quantity() {
        let define = |name: &'static str, quantity| {
            let mut model = DefinedFields::acoustic();
            model
                .fields
                .push(FieldDefinition::new(name, quantity, FieldRank::Scalar));
            staggered(Conditions { model, given: 3 })
        };
        let heat = PhysicalQuantity::temperature();
        assert_refused(define("pressure", heat), "pressure", "defined twice");
        let pressure = PhysicalQuantity::pressure();
        assert_refused(define("p", pressure), "p", "same quantity as");
    }

    #[test]
    fn a_field_without_component_is_refused() {
        let mut model = DefinedFields::acoustic();
        model.fields[0].rank = FieldRank::Components(0);
        let domain = staggered(Conditions { model, given: 2 });
        assert_refused(domain, "pressure", "no component");
    }

    // ── Shape of the state ───────────────────────────────────────────────────

    #[test]
    fn a_field_with_the_wrong_number_of_rows_is_refused() {
        // The velocity sized by the mesh instead of its support.
        let state = ContextValue::Fields(vec![scalar(5), vector(5, 1)]);
        assert_refused(prescribed(state), "velocity", "has 5 rows");
    }

    #[test]
    fn a_field_with_the_wrong_number_of_components_is_refused() {
        let state = ContextValue::Fields(vec![scalar(5), vector(4, 2)]);
        assert_refused(prescribed(state), "velocity", "2 component(s)");
    }

    #[test]
    fn a_field_of_another_variant_is_refused() {
        let state = ContextValue::Fields(vec![scalar(5), scalar(4)]);
        assert_refused(prescribed(state), "velocity", "is a ScalarField");
        let state = ContextValue::Fields(vec![vector(5, 1), vector(4, 1)]);
        assert_refused(prescribed(state), "pressure", "is a VectorField");
    }

    #[test]
    fn a_state_with_another_number_of_fields_is_refused() {
        let undefined = Domain::new(
            "bar",
            Box::new(PrescribedInitialState::new(
                Box::new(DefinedFields::default()),
                ContextValue::Fields(vec![scalar(5)]),
            )),
            Box::new(grid(5)),
        );
        for (domain, count) in [
            (prescribed(scalar(5)), "holds 1 field(s)"),
            (undefined, "defines 0"),
        ] {
            let err = initial_state(&domain, 0.0).unwrap_err().to_string();
            assert!(err.contains(count), "{err}");
        }
    }

    // ── Algebraic fields ─────────────────────────────────────────────────────

    /// The velocity evolves, the pressure is algebraic.
    fn algebraic_pressure(given: usize) -> Domain {
        let mut model = DefinedFields::acoustic();
        model.fields.reverse();
        model.fields[1].evolution = Evolution::Algebraic;
        staggered(Conditions { model, given })
    }

    #[test]
    fn an_algebraic_field_without_a_condition_starts_from_zero() {
        let state = initial_state(&algebraic_pressure(1), 0.0).unwrap();
        assert_eq!(state.as_fields().unwrap()[1], scalar(5));
    }

    #[test]
    fn the_integrators_refuse_an_algebraic_field() {
        let open = |field: &'static str| -> Box<dyn BoundaryCondition> {
            Box::new(Outflow::new(BoundaryRegion::Rest).targeting(Target::field(field)))
        };
        let domain = algebraic_pressure(2)
            .with_boundary_conditions(vec![open("pressure"), open("velocity")]);
        let scenario = Scenario::multi(vec![domain]).unwrap();
        // The scenario itself is valid: the integrator is what is missing.
        scenario.validate().unwrap();
        let config = SolverConfiguration::new(
            TimeConfiguration::new(0.2, StepControl::Fixed { dt: 0.1 }),
            IntegratorKind::Euler,
        );
        let err = ForwardEulerSolver.solve(&scenario, &config).unwrap_err();
        assert!(
            matches!(&err, OxiflowError::InvalidDomain(message)
                if message.contains("'pressure'") && message.contains("algebraic")),
            "{err}"
        );
    }
}
