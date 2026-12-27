//! 1D staggered acoustics: the validation case of field definitions and
//! supports ([DA-074](https://github.com/biface/oxiflow/issues/233),
//! [#235](https://github.com/biface/oxiflow/issues/235)).
//!
//! $$\partial_t p = -K\,\partial_x u, \qquad \rho\,\partial_t u = -\partial_x p,
//! \qquad p = 0 \text{ at both ends}$$
//!
//! The pressure sits on the n nodes of the grid, the velocity on the n − 1
//! midpoints: a state of two fields with different numbers of unknowns.
//! Centred differences between the two sets are second-order accurate in
//! space.
//!
//! Two references:
//!
//! - the d'Alembert solution, for the error in space: a pulse of any shape
//!   `g` that travels at `c = √(K/ρ)` and comes back with the opposite sign
//!   from the end where the pressure is held;
//! - the first mode of the semi-discrete system, for the integrators:
//!   `p = sin(πx)·cos(ωt)` solves it exactly with `ω = (2c/h)·sin(πh/2)`, so
//!   that the only error left is the one in time.

use std::f64::consts::PI;
use std::sync::Arc;

use nalgebra::{DMatrix, DVector};
use oxiflow::boundary::{BoundaryCondition, Dirichlet, Outflow, Target};
use oxiflow::context::{
    ComputeContext, ContextValue, ContextVariable, MultiDomainState, OxiflowError, PhysicalQuantity,
};
use oxiflow::coupling::{CouplingContext, CouplingOperator, Interface};
use oxiflow::discretization::{Discretization, FieldSupport, NodalSupport};
use oxiflow::mesh::{BoundaryRegion, Mesh, UniformGrid1D};
use oxiflow::model::{
    FieldDefinition, FieldRank, PhysicalModel, PointwiseField, RequiresContext, Transport,
};
use oxiflow::solver::methods::{
    BDF2Solver, BackwardEulerSolver, CrankNicolsonSolver, DoPri45Solver, ForwardEulerSolver,
    RK4Solver, SteppableSolver,
};
use oxiflow::solver::orchestrator::{MultiDomainOrchestrator, OrchestratorConfig};
use oxiflow::solver::{
    Domain, DomainId, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl,
    TimeConfiguration,
};

const DENSITY: f64 = 1.25;
const CELERITY: f64 = 2.0;
const BULK_MODULUS: f64 = DENSITY * CELERITY * CELERITY;

/// Midpoints of the cells of a grid, computed from its nodes.
struct Midpoints(Arc<dyn Mesh>);

impl Discretization for Midpoints {
    fn n_dof(&self) -> usize {
        self.0.n_dof() - 1
    }

    fn spatial_dimension(&self) -> usize {
        1
    }
}

impl NodalSupport for Midpoints {
    fn position(&self, i: usize, out: &mut [f64]) {
        out[0] = 0.5 * (self.0.coordinates(i)[0] + self.0.coordinates(i + 1)[0]);
    }
}

/// Exact pressure and velocity at `(x, t)`.
type Solution = fn(f64, f64) -> (f64, f64);

/// Linear acoustics, started from `exact` at the initial time.
struct Acoustics {
    exact: Solution,
}

impl RequiresContext for Acoustics {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl PhysicalModel for Acoustics {
    fn compute_physics(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let [pressure, velocity] = state.as_fields()? else {
            unreachable!("the engine checks the number of fields")
        };
        let p = pressure.as_scalar_field()?;
        let u = velocity.as_vector_field()?;
        let h = ctx.supports()?.mesh().characteristic_length();

        // The balance of a node needs the velocity on both sides: the ends
        // have none, and the conditions of the domain hold them.
        let last = p.len() - 1;
        let dp = DVector::from_fn(p.len(), |i, _| {
            let i = i.clamp(1, last - 1);
            -BULK_MODULUS * (u[i] - u[i - 1]) / h
        });
        let du = DMatrix::from_fn(u.nrows(), 1, |i, _| -(p[i + 1] - p[i]) / (DENSITY * h));
        Ok(ContextValue::Fields(vec![
            ContextValue::ScalarField(dp),
            ContextValue::VectorField(du),
        ]))
    }

    fn name(&self) -> &str {
        "acoustics"
    }

    fn fields(&self) -> Vec<FieldDefinition> {
        vec![
            FieldDefinition::new("pressure", PhysicalQuantity::pressure(), FieldRank::Scalar),
            FieldDefinition::new("velocity", PhysicalQuantity::velocity(), FieldRank::Vector),
        ]
    }

    fn initial_condition(&self, field: &FieldDefinition) -> Option<PointwiseField<'_>> {
        match field.quantity {
            PhysicalQuantity::Pressure => Some(Box::new(|x, t, out| {
                out[0] = (self.exact)(x[0], t).0;
                Ok(())
            })),
            _ => Some(Box::new(|x, t, out| {
                out[0] = (self.exact)(x[0], t).1;
                Ok(())
            })),
        }
    }
}

/// A pipe of length 1 with `n` pressure nodes, open at both ends: the
/// pressure is zero there, and the velocity, at the midpoints, is free.
fn pipe(n: usize, exact: Solution) -> Domain {
    let mesh = Box::new(UniformGrid1D::new(n, 0.0, 1.0).unwrap());
    let domain = Domain::new("pipe", Box::new(Acoustics { exact }), mesh);
    let midpoints = Midpoints(Arc::clone(&domain.mesh));
    let zero = Dirichlet::constant(BoundaryRegion::Rest, 0.0);
    domain
        .with_field_support("velocity", FieldSupport::Nodal(Arc::new(midpoints)))
        .with_boundary_conditions(vec![
            Box::new(zero.targeting(Target::field("pressure"))),
            free("velocity"),
        ])
}

/// `field` is left as it is at both ends.
fn free(field: &'static str) -> Box<dyn BoundaryCondition> {
    Box::new(Outflow::new(BoundaryRegion::Rest).targeting(Target::field(field)))
}

fn time(t_end: f64, dt: f64) -> TimeConfiguration {
    TimeConfiguration::new(t_end, StepControl::Fixed { dt })
}

fn run(solver: &dyn Solver, domain: Domain, time: TimeConfiguration) -> ContextValue {
    let scenario = Scenario::multi(vec![domain]).unwrap();
    let config = SolverConfiguration::new(time, IntegratorKind::RK4);
    let result = solver.solve(&scenario, &config).unwrap();
    result.states.last().unwrap().clone()
}

/// Largest error of each field of `state`, at `t`, on a pipe of `n` nodes.
fn errors(
    state: &ContextValue,
    n: usize,
    t: f64,
    exact: impl Fn(f64, f64) -> (f64, f64),
) -> [f64; 2] {
    let h = 1.0 / (n - 1) as f64;
    let [pressure, velocity] = state.as_fields().unwrap() else {
        panic!("{state:?}");
    };
    let p = pressure.as_scalar_field().unwrap();
    let u = velocity.as_vector_field().unwrap();
    assert_eq!((p.len(), u.shape()), (n, (n - 1, 1)));
    let largest = |errors: &mut dyn Iterator<Item = f64>| errors.fold(0.0, f64::max);
    [
        largest(&mut (0..n).map(|i| (p[i] - exact(i as f64 * h, t).0).abs())),
        largest(&mut (0..n - 1).map(|i| (u[i] - exact((i as f64 + 0.5) * h, t).1).abs())),
    ]
}

// ── d'Alembert ────────────────────────────────────────────────────────────────

fn pulse(x: f64) -> f64 {
    (-((x - 0.3) / 0.05).powi(2)).exp()
}

/// The pulse travelling to the right, and its reflection on the end x = 1.
fn dalembert(x: f64, t: f64) -> (f64, f64) {
    let (incident, reflected) = (pulse(x - CELERITY * t), pulse(2.0 - x - CELERITY * t));
    (
        incident - reflected,
        (incident + reflected) / (DENSITY * CELERITY),
    )
}

#[test]
fn a_pulse_follows_dalembert_to_second_order_in_space() {
    // At t = 0.2 the pulse is at x = 0.7; at t = 0.5, it is back there from
    // the end, with the opposite sign.
    for t_end in [0.2, 0.5] {
        let error = |n: usize| {
            // A Courant number of 0.2: the error of RK4 is negligible.
            let dt = 0.1 / (n - 1) as f64;
            let state = run(&RK4Solver, pipe(n, dalembert), time(t_end, dt));
            errors(&state, n, t_end, dalembert)
        };
        let (coarse, fine) = (error(201), error(401));
        for (field, (coarse, fine)) in coarse.iter().zip(&fine).enumerate() {
            let order = (coarse / fine).log2();
            println!("t = {t_end}, field {field}: {coarse:.3e} -> {fine:.3e}, order {order:.3}");
            assert!((order - 2.0).abs() < 0.1, "order {order} for field {field}");
            assert!(*fine < 1e-2, "error {fine} for field {field}");
        }
    }
}

// ── Integrators ───────────────────────────────────────────────────────────────

const N: usize = 11;

/// The first mode of the semi-discrete system on `N` nodes.
fn mode(x: f64, t: f64) -> (f64, f64) {
    let h = 1.0 / (N - 1) as f64;
    let omega = 2.0 * CELERITY / h * (PI * h / 2.0).sin();
    (
        (PI * x).sin() * (omega * t).cos(),
        -(PI * x).cos() * (omega * t).sin() / (DENSITY * CELERITY),
    )
}

#[test]
fn every_integrator_advances_both_fields_at_its_order() {
    let solvers: [(&str, Box<dyn Solver>, f64); 5] = [
        ("Euler", Box::new(ForwardEulerSolver), 1.0),
        ("RK4", Box::new(RK4Solver), 4.0),
        ("backward Euler", Box::new(BackwardEulerSolver::new()), 1.0),
        ("Crank-Nicolson", Box::new(CrankNicolsonSolver::new()), 2.0),
        ("BDF2", Box::new(BDF2Solver::new()), 2.0),
    ];
    let t_end = 0.32;
    for (name, solver, expected) in solvers {
        let error = |dt: f64| {
            let state = run(solver.as_ref(), pipe(N, mode), time(t_end, dt));
            errors(&state, N, t_end, mode)
        };
        let (coarse, fine) = (error(5e-3), error(2.5e-3));
        for (field, (coarse, fine)) in coarse.iter().zip(&fine).enumerate() {
            let order = (coarse / fine).log2();
            println!("{name}, field {field}: {coarse:.3e} -> {fine:.3e}, order {order:.3}");
            assert!((order - expected).abs() < 0.2, "{name}: order {order}");
        }
    }
}

#[test]
fn an_adaptive_integrator_controls_the_error_of_both_fields() {
    let control = StepControl::Adaptive {
        dt_init: 1e-3,
        dt_min: 1e-8,
        dt_max: 0.1,
        rtol: 1e-7,
        atol: 1e-9,
    };
    let state = run(
        &DoPri45Solver,
        pipe(N, mode),
        TimeConfiguration::new(0.32, control),
    );
    let error = errors(&state, N, 0.32, mode);
    assert!(error.iter().all(|&e| e < 1e-5), "{error:?}");
}

#[test]
fn a_pipe_that_does_not_hold_its_pressure_is_not_the_same_problem() {
    let open = pipe(N, mode).with_boundary_conditions(vec![free("pressure"), free("velocity")]);
    let state = run(&RK4Solver, open, time(0.32, 1e-3));
    let [pressure, _] = errors(&state, N, 0.32, mode);
    assert!(pressure > 1e-2, "{pressure:e}");
}

// ── Orchestrator ──────────────────────────────────────────────────────────────

fn quantities() -> [PhysicalQuantity; 2] {
    [PhysicalQuantity::pressure(), PhysicalQuantity::velocity()]
}

#[test]
fn a_domain_of_two_fields_runs_the_same_in_the_orchestrator() {
    // BDF2 keeps a history of whole states.
    let solvers: [fn() -> Box<dyn SteppableSolver>; 2] =
        [|| Box::new(RK4Solver), || Box::new(BDF2Solver::new())];
    for solver in solvers {
        let id = DomainId::new("pipe");
        let scenario = Scenario::multi(vec![pipe(N, mode)]).unwrap();
        let orchestrator = MultiDomainOrchestrator::new().with_solver(id.clone(), solver());
        let config = OrchestratorConfig::new(time(0.1, 0.01));
        let coupled = orchestrator.run(&scenario, &config).unwrap();

        let config = SolverConfiguration::new(time(0.1, 0.01), IntegratorKind::RK4);
        let single = solver().solve(&scenario, &config).unwrap();
        assert_eq!(coupled.times, single.times);
        for (states, state) in coupled.states.iter().zip(&single.states) {
            assert_eq!(states.len(), 2);
            for (quantity, field) in quantities().iter().zip(state.as_fields().unwrap()) {
                assert_eq!(states.get(&id, quantity), Some(field));
            }
        }
    }
}

/// A volume per unit area, changed by couplings only.
struct Tank;

impl RequiresContext for Tank {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl PhysicalModel for Tank {
    fn compute_physics(
        &self,
        state: &ContextValue,
        _ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        Ok(ContextValue::ScalarField(
            state.as_scalar_field()?.map(|_| 0.0),
        ))
    }

    fn initial_condition(&self, _field: &FieldDefinition) -> Option<PointwiseField<'_>> {
        Some(Box::new(|_x, _t, out| {
            out[0] = 0.0;
            Ok(())
        }))
    }

    fn fields(&self) -> Vec<FieldDefinition> {
        let volume = PhysicalQuantity::custom("volume");
        vec![FieldDefinition::new("volume", volume, FieldRank::Scalar)
            .with_transport(Transport::Local)]
    }

    fn name(&self) -> &str {
        "tank"
    }
}

/// Adds to the tank what leaves the pipe during a step, read in the velocity
/// at its last midpoint.
struct Filling(Interface);

impl RequiresContext for Filling {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl CouplingOperator for Filling {
    fn apply(
        &self,
        states: &MultiDomainState,
        ctx: &CouplingContext,
        interface: &Interface,
    ) -> Result<MultiDomainState, OxiflowError> {
        let velocity = states
            .get(interface.source(), &PhysicalQuantity::velocity())
            .unwrap()
            .as_vector_field()?;
        let support = ctx.source().supports()?.of("velocity");
        let outflow = velocity[(support.n_dof() - 1, 0)] * ctx.time_step();

        let mut next = states.clone();
        let volume = next
            .get_mut(interface.target(), &PhysicalQuantity::custom("volume"))
            .unwrap();
        volume.as_scalar_field_mut()?.add_scalar_mut(outflow);
        Ok(next)
    }

    fn interface(&self) -> &Interface {
        &self.0
    }
}

#[test]
fn a_coupling_reads_one_field_of_a_domain_of_two() {
    let (source, target) = (DomainId::new("pipe"), DomainId::new("tank"));
    let mesh = Box::new(UniformGrid1D::new(2, 1.0, 2.0).unwrap());
    let tank = Domain::new(target.clone(), Box::new(Tank), mesh);
    let scenario = Scenario::multi(vec![pipe(N, mode), tank])
        .unwrap()
        .with_coupling(Box::new(Filling(Interface::new(
            source.clone(),
            target.clone(),
        ))));
    // The tank defines its field: its quantity can be given or not.
    let volume = PhysicalQuantity::custom("volume");
    let orchestrator = MultiDomainOrchestrator::new()
        .with_solver(source, Box::new(RK4Solver))
        .with_domain(target.clone(), Box::new(ForwardEulerSolver), volume.clone());

    let (t_end, dt) = (0.2, 1e-4);
    let result = orchestrator
        .run(&scenario, &OrchestratorConfig::new(time(t_end, dt)))
        .unwrap();
    let state = result.states.last().unwrap();
    let stored = state
        .get(&target, &volume)
        .unwrap()
        .as_scalar_field()
        .unwrap()[0];

    // ∫ u dt at the last midpoint, for the mode.
    let h = 1.0 / (N - 1) as f64;
    let omega = 2.0 * CELERITY / h * (PI * h / 2.0).sin();
    let x = 1.0 - 0.5 * h;
    let expected = -(PI * x).cos() * (1.0 - (omega * t_end).cos()) / (omega * DENSITY * CELERITY);
    assert!((stored - expected).abs() < 1e-4, "{stored} vs {expected}");
}
