//! # Time settings a run refuses
//!
//! Every time loop of the crate refuses, before its first step, a step, an end
//! time or a save frequency it cannot follow: the fixed-step solvers, the
//! operator splitting, the adaptive solver and the multi-domain orchestrator.

use nalgebra::DVector;
use oxiflow::context::{
    ComputeContext, ContextValue, ContextVariable, OxiflowError, PhysicalQuantity,
};
use oxiflow::mesh::{Mesh, UniformGrid1D};
use oxiflow::model::{PhysicalModel, RequiresContext};
use oxiflow::solver::methods::{
    DoPri45Solver, ForwardEulerSolver, OperatorSplittingSolver, RK4Solver,
};
use oxiflow::solver::orchestrator::{MultiDomainOrchestrator, OrchestratorConfig};
use oxiflow::solver::{
    Domain, DomainId, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl,
    TimeConfiguration,
};

/// `du/dt = -u`, from `u = 1`.
struct Decay;

impl RequiresContext for Decay {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl PhysicalModel for Decay {
    fn compute_physics(
        &self,
        state: &ContextValue,
        _ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        Ok(ContextValue::ScalarField(-state.as_scalar_field()?.clone()))
    }

    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 1.0))
    }

    fn name(&self) -> &str {
        "decay"
    }
}

fn domain() -> Domain {
    let grid = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
    Domain::new("rod", Box::new(Decay), Box::new(grid))
}

/// The number of states a run saves, or the reason it refuses its settings.
type Outcome = Result<usize, OxiflowError>;

/// Runs `Decay` from `t_start` through one time loop of the crate.
type Run = fn(TimeConfiguration, f64) -> Outcome;

fn solve(solver: &dyn Solver, time: TimeConfiguration, t_start: f64) -> Outcome {
    let scenario = Scenario::multi(vec![domain()])?.with_t_start(t_start);
    let config = SolverConfiguration::new(time, IntegratorKind::Euler);
    Ok(solver.solve(&scenario, &config)?.len())
}

fn fixed_step(time: TimeConfiguration, t_start: f64) -> Outcome {
    solve(&ForwardEulerSolver, time, t_start)
}

fn splitting(time: TimeConfiguration, t_start: f64) -> Outcome {
    let half = || Box::new(RK4Solver);
    let solver = OperatorSplittingSolver::strang(domain(), half(), domain(), half())?;
    solve(&solver, time, t_start)
}

fn adaptive(time: TimeConfiguration, t_start: f64) -> Outcome {
    solve(&DoPri45Solver, time, t_start)
}

fn orchestrated(time: TimeConfiguration, t_start: f64) -> Outcome {
    let scenario = Scenario::multi(vec![domain()])?.with_t_start(t_start);
    let result = MultiDomainOrchestrator::new()
        .with_domain(
            DomainId::new("rod"),
            Box::new(ForwardEulerSolver),
            PhysicalQuantity::temperature(),
        )
        .run(&scenario, &OrchestratorConfig::new(time))?;
    Ok(result.len())
}

const FIXED_STEP_LOOPS: [(&str, Run); 3] = [
    ("fixed step", fixed_step),
    ("splitting", splitting),
    ("orchestrator", orchestrated),
];

fn fixed(dt: f64) -> StepControl {
    StepControl::Fixed { dt }
}

fn steps_from(dt_init: f64, dt_min: f64, dt_max: f64) -> StepControl {
    StepControl::Adaptive {
        dt_init,
        dt_min,
        dt_max,
        rtol: 1e-6,
        atol: 1e-9,
    }
}

/// Each time loop, with a step control it accepts.
fn every_loop() -> Vec<(&'static str, Run, StepControl)> {
    let mut loops: Vec<_> = FIXED_STEP_LOOPS
        .into_iter()
        .map(|(name, run)| (name, run, fixed(0.1)))
        .collect();
    loops.push(("adaptive", adaptive, steps_from(0.1, 1e-8, 0.5)));
    loops
}

#[track_caller]
fn assert_refused(outcome: Outcome, setting: &str, case: &str) {
    assert!(
        matches!(&outcome, Err(OxiflowError::InvalidDomain(m)) if m.contains(setting)),
        "{case}: got {outcome:?}"
    );
}

#[test]
fn accepted_settings_save_the_expected_states() {
    for (name, run, control) in every_loop() {
        let time = TimeConfiguration::new(1.0, control);
        assert!(run(time.clone(), 0.0).unwrap() > 2, "{name}");
        // A frequency above the number of steps leaves the initial state.
        assert_eq!(run(time.saving_every(10_000), 0.0).unwrap(), 1, "{name}");
    }
}

#[test]
fn a_save_frequency_of_zero_is_refused() {
    for (name, run, control) in every_loop() {
        let time = TimeConfiguration::new(1.0, control).saving_every(0);
        assert_refused(run(time, 0.0), "save_every", name);
    }
}

#[test]
fn a_time_range_that_is_not_finite_or_not_increasing_is_refused() {
    let ranges = [
        (0.0, f64::NAN),
        (f64::NAN, 1.0),
        (0.0, f64::INFINITY),
        (f64::NEG_INFINITY, 1.0),
        (1.0, 1.0),
        (2.0, 1.0),
    ];
    for (name, run, control) in every_loop() {
        for (t_start, t_end) in ranges {
            let time = TimeConfiguration::new(t_end, control.clone());
            let case = format!("{name}, from {t_start} to {t_end}");
            assert_refused(run(time, t_start), "t_end", &case);
        }
    }
}

#[test]
fn a_fixed_step_that_is_not_finite_and_positive_is_refused() {
    for (name, run) in FIXED_STEP_LOOPS {
        for dt in [f64::NAN, f64::INFINITY, 0.0, -0.1] {
            let time = TimeConfiguration::new(1.0, fixed(dt));
            assert_refused(run(time, 0.0), "dt", &format!("{name}, dt = {dt}"));
        }
    }
}

#[test]
fn a_fixed_step_too_long_to_be_taken_once_is_refused() {
    // From 1 to 2: the duration counts, not the end time.
    for (name, run) in FIXED_STEP_LOOPS {
        for dt in [2.1, 5.0] {
            let time = TimeConfiguration::new(2.0, fixed(dt));
            assert_refused(run(time, 1.0), "dt", &format!("{name}, dt = {dt}"));
        }
        // The nearest number of steps, whether the run ends before or after 2.
        for (dt, states) in [(2.0, 2), (0.7, 2), (0.4, 4), (0.3, 4)] {
            let time = TimeConfiguration::new(2.0, fixed(dt));
            assert_eq!(run(time, 1.0).unwrap(), states, "{name}, dt = {dt}");
        }
    }
}

#[test]
fn adaptive_bounds_that_are_not_a_number_are_refused() {
    let nan = f64::NAN;
    for (dt_init, dt_min, dt_max) in [(nan, 1e-8, 0.5), (0.1, nan, 0.5), (0.1, 1e-8, nan)] {
        let time = TimeConfiguration::new(1.0, steps_from(dt_init, dt_min, dt_max));
        assert_refused(adaptive(time, 0.0), "dt_init", "adaptive");
    }
}
