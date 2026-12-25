//! # Module `solver::prepared`
//!
//! What a solver works out once about a domain, before its first step.
//!
//! A [`Domain`] says what is solved: a geometry, a model, conditions that
//! each designate a region of the boundary. An integrator needs something
//! else: which nodes those regions are, and which calculators run before
//! the conditions. [`PreparedDomain`] holds these answers for the duration
//! of a run, on the side of the solver: neither the domain nor the model
//! stores them (INV-8), and no evaluation works them out again (INV-9).
//!
//! The answers are those of a mesh that does not move. A moving mesh
//! ([DD-062](https://github.com/biface/oxiflow/issues/164)) has to be
//! prepared again when its nodes move.

use crate::boundary::DomainConditions;
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::context::variable::ContextVariable;
use crate::context::ContextCalculator;
use crate::mesh::BoundaryRegion;
use crate::model::traits::RequiresContext;
use crate::solver::scenario::{check_derived, Domain, Scenario};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// A domain ready to be integrated: the domain itself, the calculators of
/// the run and its boundary conditions, each with the nodes it acts on.
///
/// The solvers of this crate build it at the start of a run. A caller that
/// drives [`SteppableSolver::step`](crate::solver::methods::SteppableSolver::step)
/// itself builds it once, and passes it to every step.
///
/// # Examples
///
/// ```rust
/// use oxiflow::mesh::UniformGrid1D;
/// use oxiflow::solver::chain::build_calculator_chain;
/// use oxiflow::solver::methods::{ForwardEulerSolver, SteppableSolver};
/// use oxiflow::solver::{Domain, PreparedDomain};
/// # use nalgebra::DVector;
/// # use oxiflow::context::{ComputeContext, ContextValue, ContextVariable, OxiflowError};
/// # use oxiflow::mesh::Mesh;
/// # use oxiflow::model::{PhysicalModel, RequiresContext};
/// # struct Decay;
/// # impl RequiresContext for Decay {
/// #     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
/// # }
/// # impl PhysicalModel for Decay {
/// #     fn compute_physics(
/// #         &self,
/// #         state: &ContextValue,
/// #         _ctx: &ComputeContext,
/// #     ) -> Result<ContextValue, OxiflowError> {
/// #         Ok(ContextValue::ScalarField(-state.as_scalar_field()?.clone()))
/// #     }
/// #     fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
/// #         ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 1.0))
/// #     }
/// #     fn name(&self) -> &str { "decay" }
/// # }
/// let grid = UniformGrid1D::new(3, 0.0, 1.0)?;
/// let domain = Domain::new("bar", Box::new(Decay), Box::new(grid));
/// let mut state = domain.model.initial_state(domain.mesh.as_ref());
///
/// let chain = build_calculator_chain(&domain.model.required_variables(), &[])?;
/// let prepared = PreparedDomain::new(&domain, &chain)?;
/// for n in 0..2 {
///     let t = 0.1 * n as f64;
///     state = ForwardEulerSolver.step(&prepared, &mut state, &[], t, 0.1)?;
/// }
/// assert!((state.as_scalar_field()?[0] - 0.81).abs() < 1e-15);
/// # Ok::<(), OxiflowError>(())
/// ```
pub struct PreparedDomain<'a> {
    domain: &'a Domain,
    chain: &'a [&'a dyn ContextCalculator],
    /// Shared with every context built during the run.
    conditions: Arc<DomainConditions>,
    /// For each calculator of `chain`, whether it runs before the conditions.
    before_conditions: Vec<bool>,
    /// For each calculator of `chain`, whether it runs after the conditions,
    /// for the model. One that nothing in the domain reads runs in neither.
    after_conditions: Vec<bool>,
    /// Whether every condition was found to take effect, see
    /// `DomainConditions::check_applied`.
    conditions_checked: AtomicBool,
}

impl<'a> PreparedDomain<'a> {
    /// Prepares `domain` for a run with the calculators of `chain`, in
    /// execution order as
    /// [`build_calculator_chain`](crate::solver::chain::build_calculator_chain)
    /// returns them.
    ///
    /// # Errors
    ///
    /// Those of [`DomainConditions::with_fields`], for a condition on a
    /// region or a field the domain does not have;
    /// `OxiflowError::InvalidDomain` if the model defines a field and a part
    /// of the boundary has no condition for it, or if a calculator the domain
    /// reads does not suit its mesh
    /// ([`ContextCalculator::check_supports`]).
    pub fn new(
        domain: &'a Domain,
        chain: &'a [&'a dyn ContextCalculator],
    ) -> Result<Self, OxiflowError> {
        Self::build(domain, chain, domain_conditions(domain, &[])?, vec![])
    }

    /// As [`new`](Self::new), for a domain that `scenario` couples to others:
    /// the interfaces cover their part of its boundary.
    pub(crate) fn in_scenario(
        scenario: &Scenario,
        domain: &'a Domain,
        chain: &'a [&'a dyn ContextCalculator],
    ) -> Result<Self, OxiflowError> {
        let conditions = domain_conditions(domain, &scenario.interface_regions(&domain.id))?;
        let coupled = scenario.domain_requirements(&domain.id);
        Self::build(domain, chain, conditions, coupled)
    }

    /// As [`new`](Self::new), for one operator of a split model: the boundary
    /// is covered by the conditions of the whole, and an operator without
    /// spatial derivatives has none.
    pub(crate) fn of_operator(
        domain: &'a Domain,
        chain: &'a [&'a dyn ContextCalculator],
    ) -> Result<Self, OxiflowError> {
        let (fields, supports) = (domain.model.fields(), domain.supports());
        let conditions =
            DomainConditions::with_fields(&domain.boundary_conditions, &fields, &supports, &[])?;
        Self::build(domain, chain, conditions, vec![])
    }

    /// `coupled` holds the variables read outside the evaluations, by the
    /// couplings: their calculators are checked with the others.
    fn build(
        domain: &'a Domain,
        chain: &'a [&'a dyn ContextCalculator],
        conditions: DomainConditions,
        coupled: Vec<ContextVariable>,
    ) -> Result<Self, OxiflowError> {
        let only = conditions.only_field();
        let marked = |needed| required_calculators(needed, chain, only);
        let before_conditions = marked(boundary_requirements(domain));
        let mut after_conditions = marked(read_by(domain.model.as_ref()));
        for (after, before) in after_conditions.iter_mut().zip(&before_conditions) {
            *after &= !before;
        }
        for (i, mark) in marked(coupled).into_iter().enumerate() {
            if mark || before_conditions[i] || after_conditions[i] {
                check_calculator(domain, chain[i])?;
            }
        }
        Ok(Self {
            domain,
            chain,
            conditions: Arc::new(conditions),
            before_conditions,
            after_conditions,
            conditions_checked: AtomicBool::new(false),
        })
    }

    /// The domain that was prepared.
    pub fn domain(&self) -> &'a Domain {
        self.domain
    }

    /// The calculators of the run, in execution order.
    pub fn chain(&self) -> &'a [&'a dyn ContextCalculator] {
        self.chain
    }

    /// Builds the context at time `t`, step `dt`, holding the supports of
    /// the fields, the boundary conditions and the values of `requirements` computed on `state`: only
    /// the calculators that provide them, with their dependencies, run, in
    /// the order of the chain.
    ///
    /// Used for each side of a coupling
    /// ([DA-011](https://github.com/biface/oxiflow/issues/11) amendment 1,
    /// [#231](https://github.com/biface/oxiflow/issues/231)). No calculator
    /// runs when `requirements` holds only built-in variables, or nothing.
    pub(crate) fn context_for(
        &self,
        requirements: Vec<ContextVariable>,
        state: &ContextValue,
        t: f64,
        dt: f64,
    ) -> Result<ComputeContext, OxiflowError> {
        let mut ctx = self.empty_context(t, dt);
        let marked = required_calculators(requirements, self.chain, self.conditions.only_field());
        self.run_marked(&marked, state, &mut ctx)?;
        Ok(ctx)
    }

    /// Runs the calculators the boundary conditions require, then applies
    /// the conditions to `state`, at time `t`.
    ///
    /// The solver drivers call it on the initial state and at the end of
    /// each step ([DD-070](https://github.com/biface/oxiflow/issues/200)),
    /// so that every saved state satisfies the conditions, including a value
    /// that depends on time or on neighbouring nodes. No-op without
    /// conditions.
    pub(crate) fn enforce_boundary_conditions(
        &self,
        state: &mut ContextValue,
        t: f64,
        dt: f64,
    ) -> Result<(), OxiflowError> {
        if self.conditions.is_empty() {
            return Ok(());
        }
        let mut ctx = self.empty_context(t, dt);
        self.run_marked(&self.before_conditions, state, &mut ctx)?;
        self.conditions.apply(state, &ctx)
    }

    /// Evaluates `du/dt` at time `t`, following the contractual order
    /// ([DD-070](https://github.com/biface/oxiflow/issues/200)):
    ///
    /// 1. the calculators providing the variables the boundary conditions
    ///    require (with their dependencies);
    /// 2. the boundary conditions, applied to `state`;
    /// 3. the other calculators providing the variables the model reads,
    ///    which therefore see the constrained state;
    /// 4. `compute_physics`;
    /// 5. the derivative set to zero at the nodes the conditions declare.
    ///
    /// The first evaluation also checks that every condition takes effect.
    ///
    /// A calculator that neither the conditions nor the model read, directly
    /// or through another calculator, does not run (INV-9): it may serve
    /// another domain, a coupling, or another operator of a split model.
    ///
    /// `state` is changed in place by the conditions. Callers pass either
    /// the persisted solution state (single-stage methods) or a transient
    /// intermediate stage state (multi-stage methods); in both cases the
    /// corrected state is also what `compute_physics` reads. The context the
    /// derivative was computed in is returned along with it.
    pub(crate) fn evaluate(
        &self,
        state: &mut ContextValue,
        t: f64,
        dt: f64,
    ) -> Result<(ContextValue, ComputeContext), OxiflowError> {
        let mut ctx = self.empty_context(t, dt);
        if !self.conditions.is_empty() {
            self.run_marked(&self.before_conditions, state, &mut ctx)?;
            self.conditions.apply(state, &ctx)?;
        }
        self.run_marked(&self.after_conditions, state, &mut ctx)?;
        let mut derivative = self.domain.model.compute_physics(state, &ctx)?;
        if !self.conditions_checked.load(Ordering::Relaxed) {
            self.conditions.check_applied(&ctx)?;
            self.conditions_checked.store(true, Ordering::Relaxed);
        }
        self.conditions.hold(&mut derivative)?;
        Ok((derivative, ctx))
    }

    pub(crate) fn empty_context(&self, t: f64, dt: f64) -> ComputeContext {
        ComputeContext::new(t, dt)
            .with_supports(self.domain.supports())
            .with_boundary_conditions(Arc::clone(&self.conditions))
    }

    /// Runs the marked calculators, in the order of the chain.
    fn run_marked(
        &self,
        marked: &[bool],
        state: &ContextValue,
        ctx: &mut ComputeContext,
    ) -> Result<(), OxiflowError> {
        self.chain
            .iter()
            .zip(marked)
            .filter(|(_, &mark)| mark)
            .try_for_each(|(calculator, _)| run_calculator(*calculator, state, ctx))
    }

    /// For each calculator of the chain, whether it runs before the
    /// conditions.
    #[cfg(test)]
    pub(crate) fn before_conditions(&self) -> &[bool] {
        &self.before_conditions
    }
}

/// The boundary conditions of `domain`, which meets others on the regions
/// `interfaces`, with its whole boundary covered.
pub(crate) fn domain_conditions(
    domain: &Domain,
    interfaces: &[BoundaryRegion],
) -> Result<DomainConditions, OxiflowError> {
    let (fields, supports) = (domain.model.fields(), domain.supports());
    DomainConditions::with_fields(&domain.boundary_conditions, &fields, &supports, interfaces)
        .and_then(|conditions| {
            conditions.check_coverage(&fields, &supports, interfaces)?;
            Ok(conditions)
        })
        .map_err(|error| match error {
            OxiflowError::InvalidDomain(message) => {
                OxiflowError::InvalidDomain(format!("domain '{}': {message}", domain.id))
            }
            other => other,
        })
}

/// Checks that `calculator` suits the meshes of `domain`, and that the derived
/// quantities it provides and reads exist there.
fn check_calculator(
    domain: &Domain,
    calculator: &dyn ContextCalculator,
) -> Result<(), OxiflowError> {
    let mut variables = calculator.required_variables();
    variables.extend(calculator.depends_on());
    variables.push(calculator.provides());
    check_derived(domain, &variables)?;
    calculator
        .check_supports(&domain.supports())
        .map_err(|error| {
            let reason = match error {
                OxiflowError::InvalidDomain(message) => message,
                other => other.to_string(),
            };
            OxiflowError::InvalidDomain(format!(
                "domain '{}': the calculator of {} does not suit it: {reason}",
                domain.id,
                calculator.provides()
            ))
        })
}

/// Runs one calculator on `state` and stores its value in `ctx`, through
/// [`ContextCalculator::compute_shared`]: a calculator that keeps its value
/// hands over the same allocation at every evaluation, without a copy
/// ([DT-068](https://github.com/biface/oxiflow/issues/195)).
fn run_calculator(
    calc: &dyn ContextCalculator,
    state: &ContextValue,
    ctx: &mut ComputeContext,
) -> Result<(), OxiflowError> {
    let value = calc
        .compute_shared(state, ctx)
        .map_err(|e| OxiflowError::ComputationFailed {
            variable: calc.provides(),
            source: Box::new(e),
        })?;
    ctx.insert_shared(calc.provides(), value);
    Ok(())
}

/// The variables `component` reads: those it requires, and those it uses if
/// a calculator provides them.
fn read_by<R: RequiresContext + ?Sized>(component: &R) -> Vec<ContextVariable> {
    let mut variables = component.required_variables();
    variables.extend(component.optional_variables());
    variables
}

/// Marks the calculators of `chain` that provide a variable of `needed`,
/// and those that provide what these read or depend on.
///
/// `chain` is in execution order, so a calculator's dependencies come
/// before it; scanning it backwards collects them transitively in one pass.
/// Built-in variables (`Time`, `TimeStep`) have no calculator and mark
/// nothing. Where `only` names the only field of the state, the keys are
/// compared without that name.
fn required_calculators(
    needed: Vec<ContextVariable>,
    chain: &[&dyn ContextCalculator],
    only: Option<&str>,
) -> Vec<bool> {
    let keys = |variables: Vec<ContextVariable>| variables.into_iter().map(|v| v.unnamed(only));
    let mut needed: Vec<_> = keys(needed).collect();
    let mut marked = vec![false; chain.len()];
    for (i, calc) in chain.iter().enumerate().rev() {
        if needed.contains(&calc.provides().unnamed(only)) {
            marked[i] = true;
            needed.extend(keys(calc.depends_on()));
            needed.extend(keys(read_by(*calc)));
        }
    }
    marked
}

/// The variables the boundary conditions of `domain` read.
fn boundary_requirements(domain: &Domain) -> Vec<ContextVariable> {
    domain
        .boundary_conditions
        .iter()
        .flat_map(|bc| read_by(bc.as_ref()))
        .collect()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::boundary::{DanckwertsInlet, Dirichlet};
    use crate::mesh::{BoundaryRegion, Discretization, FaceSide, Mesh, UniformGrid1D};
    use crate::model::traits::PhysicalModel;
    use crate::solver::methods::{BDF2Solver, DoPri45Solver, RK4Solver};
    use crate::solver::{
        IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl, TimeConfiguration,
    };
    use nalgebra::DVector;

    const LOWER: BoundaryRegion = BoundaryRegion::Face {
        axis: 0,
        side: FaceSide::Lower,
    };

    /// Relaxes towards zero, from one, and counts its evaluations.
    struct Relaxation(Arc<AtomicUsize>);

    impl RequiresContext for Relaxation {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![]
        }
    }

    impl PhysicalModel for Relaxation {
        fn compute_physics(
            &self,
            state: &ContextValue,
            _ctx: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(ContextValue::ScalarField(-1.0 * state.as_scalar_field()?))
        }
        fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
            ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 1.0))
        }
        fn name(&self) -> &str {
            "relaxation"
        }
    }

    /// A grid that counts how often its regions are resolved.
    struct CountingGrid(UniformGrid1D, Arc<AtomicUsize>);

    impl Discretization for CountingGrid {
        fn n_dof(&self) -> usize {
            self.0.n_dof()
        }
        fn spatial_dimension(&self) -> usize {
            1
        }
    }

    impl Mesh for CountingGrid {
        fn coordinates(&self, i: usize) -> &[f64] {
            self.0.coordinates(i)
        }
        fn characteristic_length(&self) -> f64 {
            self.0.characteristic_length()
        }
        fn boundary_nodes(&self, region: &BoundaryRegion) -> Result<Vec<usize>, OxiflowError> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.boundary_nodes(region)
        }
    }

    #[test]
    fn a_region_is_resolved_once_per_run() {
        let fixed = StepControl::Fixed { dt: 0.1 };
        let adaptive = StepControl::Adaptive {
            dt_init: 0.1,
            dt_min: 1e-6,
            dt_max: 0.2,
            rtol: 1e-6,
            atol: 1e-9,
        };
        let cases: [(&dyn Solver, IntegratorKind, StepControl); 3] = [
            (&RK4Solver, IntegratorKind::RK4, fixed.clone()),
            (&BDF2Solver::new(), IntegratorKind::BDF2, fixed),
            (&DoPri45Solver, IntegratorKind::DoPri45, adaptive),
        ];
        for (solver, kind, control) in cases {
            let (evaluations, resolutions) = <(Arc<AtomicUsize>, Arc<AtomicUsize>)>::default();
            let grid = CountingGrid(
                UniformGrid1D::new(5, 0.0, 1.0).unwrap(),
                Arc::clone(&resolutions),
            );
            let model = Relaxation(Arc::clone(&evaluations));
            let domain = Domain::new("bar", Box::new(model), Box::new(grid))
                .with_boundary_conditions(vec![Box::new(Dirichlet::constant(LOWER, 3.0))]);
            let config = SolverConfiguration::new(TimeConfiguration::new(1.0, control), kind);
            let scenario = Scenario::multi(vec![domain]).unwrap();
            let result = solver.solve(&scenario, &config).unwrap();
            assert_eq!(
                result.states.last().unwrap().as_scalar_field().unwrap()[0],
                3.0
            );
            assert!(evaluations.load(Ordering::Relaxed) > 10);
            assert_eq!(resolutions.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn a_region_the_mesh_does_not_have_is_refused_before_any_evaluation() {
        let evaluations = Arc::<AtomicUsize>::default();
        let absent = BoundaryRegion::Group(4);
        let domain = Domain::new(
            "bar",
            Box::new(Relaxation(Arc::clone(&evaluations))),
            Box::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap()),
        )
        .with_boundary_conditions(vec![Box::new(Dirichlet::constant(absent, 0.0))]);
        assert!(matches!(
            PreparedDomain::new(&domain, &[]),
            Err(OxiflowError::PreconditionFailed { .. })
        ));
        assert_eq!(evaluations.load(Ordering::Relaxed), 0);
    }

    // ── Calculators nothing reads ─────────────────────────────────────────────

    fn external(name: &'static str) -> ContextVariable {
        ContextVariable::External { name: name.into() }
    }

    /// Provides `name` as one more than the variable it requires, zero
    /// without one, and counts its evaluations.
    #[derive(Debug)]
    struct Successor {
        name: &'static str,
        requires: Option<&'static str>,
        evaluations: Arc<AtomicUsize>,
    }

    impl RequiresContext for Successor {
        fn required_variables(&self) -> Vec<ContextVariable> {
            self.requires.map(external).into_iter().collect()
        }
    }

    impl ContextCalculator for Successor {
        fn provides(&self) -> ContextVariable {
            external(self.name)
        }
        fn compute(
            &self,
            _state: &ContextValue,
            ctx: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            self.evaluations.fetch_add(1, Ordering::Relaxed);
            let previous = self.requires.map(|name| ctx.scalar(external(name)));
            Ok(ContextValue::Scalar(
                previous.transpose()?.unwrap_or(-1.0) + 1.0,
            ))
        }
    }

    /// Requires `rate` and adds `source` to it when a calculator gives one.
    struct Fed;

    impl RequiresContext for Fed {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![external("rate")]
        }
        fn optional_variables(&self) -> Vec<ContextVariable> {
            vec![external("source")]
        }
    }

    impl PhysicalModel for Fed {
        fn compute_physics(
            &self,
            state: &ContextValue,
            ctx: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            let source = ctx.try_get(external("source"));
            let source = source.map_or(Ok(0.0), ContextValue::as_scalar)?;
            let rate = ctx.scalar(external("rate"))? + source;
            let n = state.as_scalar_field()?.len();
            Ok(ContextValue::ScalarField(DVector::from_element(n, rate)))
        }
        fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
            ContextValue::ScalarField(DVector::zeros(mesh.n_dof()))
        }
        fn name(&self) -> &str {
            "fed"
        }
    }

    #[test]
    fn an_evaluation_runs_the_calculators_the_domain_reads_and_no_other() {
        let counts: [Arc<AtomicUsize>; 4] = Default::default();
        let calculator = |i: usize, name, requires| Successor {
            name,
            requires,
            evaluations: Arc::clone(&counts[i]),
        };
        // `rate` reads `base` without declaring an order; `source` is
        // optional; nothing reads `unread`.
        let calculators = [
            calculator(0, "base", None),
            calculator(1, "rate", Some("base")),
            calculator(2, "source", None),
            calculator(3, "unread", None),
        ];
        let chain: Vec<&dyn ContextCalculator> = calculators.iter().map(|c| c as _).collect();
        let inlet = DanckwertsInlet::new(0.1, 1.0, external("rate"));

        // Then with a condition that reads what the model reads as well: the
        // calculators it needs run before it, and not again after.
        for conditions in [vec![], vec![Box::new(inlet) as _]] {
            let grid = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
            let domain = Domain::new("bar", Box::new(Fed), Box::new(grid))
                .with_boundary_conditions(conditions);
            let prepared = PreparedDomain::new(&domain, &chain).unwrap();

            let mut state = domain.model.initial_state(domain.mesh.as_ref());
            let (derivative, ctx) = prepared.evaluate(&mut state, 0.0, 0.1).unwrap();
            assert_eq!(derivative.as_scalar_field().unwrap()[1], 1.0);
            assert!(ctx.try_get(external("unread")).is_none());
            let ran = counts
                .each_ref()
                .map(|count| count.swap(0, Ordering::Relaxed));
            assert_eq!(ran, [1, 1, 1, 0]);
        }
    }
}
