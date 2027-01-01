//! # Snapshot of a run stopped by Newton's method
//!
//! A step whose Newton iteration does not converge stops the run with
//! `OxiflowError::NewtonNotConverged`. `Solver::on_divergence` is called
//! first, with the state the step started from: the run resumes from there
//! with other settings
//! ([DD-044](https://github.com/biface/oxiflow/issues/109)).

use std::sync::Mutex;

use nalgebra::DVector;
use oxiflow::context::{ComputeContext, ContextValue, ContextVariable, OxiflowError};
use oxiflow::mesh::{Mesh, UniformGrid1D};
use oxiflow::model::{PhysicalModel, PrescribedInitialState, RequiresContext};
use oxiflow::solver::methods::{
    BDF2Solver, BackwardEulerSolver, CrankNicolsonSolver, JacobianStrategy, SteppableSolver,
};
use oxiflow::solver::{
    IntegratorKind, PreparedDomain, Scenario, SimulationResult, SimulationSnapshot, Solver,
    SolverConfiguration, StepControl, TimeConfiguration,
};

const DT: f64 = 0.5;

/// `du/dt = -u` up to `t = 1.25`, `du/dt = -100 u³` after it: affine, then
/// nonlinear. A single Newton correction is exact for the steps up to `t = 1`
/// and leaves a residual on the third one.
struct StiffeningDecay;

impl RequiresContext for StiffeningDecay {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![ContextVariable::Time]
    }
}

impl PhysicalModel for StiffeningDecay {
    fn compute_physics(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let u = state.as_scalar_field()?;
        let nonlinear = ctx.time() > 1.25;
        Ok(ContextValue::ScalarField(u.map(|u| {
            if nonlinear {
                -100.0 * u * u * u
            } else {
                -u
            }
        })))
    }

    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 2.0))
    }

    fn name(&self) -> &str {
        "stiffening decay"
    }
}

/// The solver it wraps, with the snapshots handed to `on_divergence`.
struct Recording<S> {
    solver: S,
    snapshots: Mutex<Vec<SimulationSnapshot>>,
}

impl<S> Recording<S> {
    fn new(solver: S) -> Self {
        let snapshots = Mutex::default();
        Self { solver, snapshots }
    }
}

impl<S: SteppableSolver> Solver for Recording<S> {
    fn solve(
        &self,
        scenario: &Scenario,
        config: &SolverConfiguration,
    ) -> Result<SimulationResult, OxiflowError> {
        self.solve_fixed_step(scenario, config)
    }

    fn on_divergence(&self, snapshot: &SimulationSnapshot) {
        self.snapshots.lock().unwrap().push(snapshot.clone());
    }
}

impl<S: SteppableSolver> SteppableSolver for Recording<S> {
    fn history_depth(&self) -> usize {
        self.solver.history_depth()
    }

    fn step(
        &self,
        prepared: &PreparedDomain<'_>,
        state: &mut ContextValue,
        history: &[ContextValue],
        t: f64,
        dt: f64,
    ) -> Result<ContextValue, OxiflowError> {
        self.solver.step(prepared, state, history, t, dt)
    }
}

fn grid() -> Box<dyn Mesh> {
    Box::new(UniformGrid1D::new(3, 0.0, 1.0).unwrap())
}

fn config(t_end: f64) -> SolverConfiguration {
    let time = TimeConfiguration::new(t_end, StepControl::Fixed { dt: DT });
    SolverConfiguration::new(time, IntegratorKind::BackwardEuler)
}

fn scenario() -> Scenario {
    Scenario::single(Box::new(StiffeningDecay), grid())
}

/// Runs `solver` over three steps, the third of which its Newton budget does
/// not let converge, and returns the snapshot handed to `on_divergence`.
fn snapshot_of_the_failure(solver: impl SteppableSolver) -> SimulationSnapshot {
    let solver = Recording::new(solver);
    let error = solver.solve(&scenario(), &config(1.5)).unwrap_err();
    assert!(
        matches!(error, OxiflowError::NewtonNotConverged { .. }),
        "got {error:?}"
    );
    let mut snapshots = solver.snapshots.into_inner().unwrap();
    assert_eq!(snapshots.len(), 1, "on_divergence is called once");
    let snapshot = snapshots.remove(0);
    assert_eq!(snapshot.error, Some(error.to_string()));
    snapshot
}

#[test]
fn a_step_newton_does_not_solve_hands_over_the_state_it_started_from() {
    for snapshot in [
        snapshot_of_the_failure(BackwardEulerSolver::new()),
        snapshot_of_the_failure(CrankNicolsonSolver::new()),
        snapshot_of_the_failure(BDF2Solver::new()),
    ] {
        assert_eq!((snapshot.t, snapshot.n_steps), (2.0 * DT, 2));
        let saved = snapshot.partial.unwrap();
        assert_eq!(saved.times, [0.0, DT, 2.0 * DT]);
        assert_eq!(saved.states.last(), Some(&snapshot.state));
    }
}

#[test]
fn a_run_resumes_from_the_snapshot_with_a_larger_newton_budget() {
    let robust = || {
        BackwardEulerSolver::new()
            .with_max_newton_iterations(50)
            .with_jacobian_strategy(JacobianStrategy::FullNewton)
    };
    let snapshot = snapshot_of_the_failure(BackwardEulerSolver::new());
    let model = PrescribedInitialState::new(Box::new(StiffeningDecay), snapshot.state);
    let rest = Scenario::single(Box::new(model), grid()).with_t_start(snapshot.t);

    let resumed = robust().solve(&rest, &config(2.5)).unwrap();
    let whole = robust().solve(&scenario(), &config(2.5)).unwrap();
    assert_eq!(resumed.n_steps, 3);
    assert_eq!(resumed.states.last(), whole.states.last());
}
