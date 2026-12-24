//! A model on a ring
//! ([DA-075](https://github.com/biface/oxiflow/issues/234),
//! [#239](https://github.com/biface/oxiflow/issues/239)): the operators wrap
//! around a periodic grid, and nothing of the model says so.

use std::f64::consts::TAU;
use std::sync::Arc;

use nalgebra::{DMatrix, DVector};
use oxiflow::boundary::Neumann;
use oxiflow::context::calculators::{FDGradientCalculator, FDLaplacianCalculator, FDScheme};
use oxiflow::context::{
    ComputeContext, ContextCalculator, ContextValue, ContextVariable, OxiflowError,
};
use oxiflow::mesh::{BoundaryRegion, FaceSide, Mesh, UniformGrid1D};
use oxiflow::model::{PhysicalModel, RequiresContext};
use oxiflow::operators::fd::{CenteredGradient, CenteredLaplacian, Direction, UpwindGradient};
use oxiflow::operators::DiscreteOperator;
use oxiflow::solver::methods::{CrankNicolsonSolver, RK4Solver};
use oxiflow::solver::{
    Domain, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl, TimeConfiguration,
};

const N: usize = 40;
const LENGTH: f64 = 2.5;
const H: f64 = LENGTH / N as f64;
/// Phase between two neighbouring nodes, for a mode of three waves.
const PHASE: f64 = TAU * 3.0 / N as f64;
const VELOCITY: f64 = 0.7;
const DIFFUSION: f64 = 0.02;

fn ring() -> Arc<UniformGrid1D> {
    Arc::new(UniformGrid1D::periodic(N, 0.0, LENGTH).unwrap())
}

/// `amplitude · cos(PHASE·i + shift)`: an eigenfunction of every stencil that
/// does not depend on the node.
fn mode(amplitude: f64, shift: f64) -> DVector<f64> {
    DVector::from_iterator(
        N,
        (0..N).map(|i| amplitude * (PHASE * i as f64 + shift).cos()),
    )
}

fn assert_close(computed: &DVector<f64>, expected: &DVector<f64>, tolerance: f64) {
    for (i, (c, e)) in computed.iter().zip(expected).enumerate() {
        assert!((c - e).abs() < tolerance, "node {i}: {c} instead of {e}");
    }
}

fn laplacian() -> ContextVariable {
    ContextVariable::External {
        name: "laplacian".into(),
    }
}

fn gradient() -> ContextVariable {
    ContextVariable::SpatialGradient {
        dimension: 0,
        component: None,
    }
}

/// du/dt = -v du/dx + D d²u/dx².
struct Transport;

impl RequiresContext for Transport {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![gradient(), laplacian()]
    }
}

impl PhysicalModel for Transport {
    fn compute_physics(
        &self,
        _state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let gradient = ctx.gradient(0)?;
        let laplacian = ctx.external(laplacian())?.as_scalar_field()?;
        Ok(ContextValue::ScalarField(
            DIFFUSION * laplacian - VELOCITY * gradient,
        ))
    }

    fn initial_state(&self, _mesh: &dyn Mesh) -> ContextValue {
        ContextValue::ScalarField(mode(1.0, 0.0))
    }

    fn name(&self) -> &str {
        "transport"
    }
}

#[test]
fn a_mode_is_transported_and_damped_at_the_rates_of_the_stencils() {
    let t_end = 0.5;
    let rate = DIFFUSION * 2.0 * (1.0 - PHASE.cos()) / (H * H);
    let turned = VELOCITY * PHASE.sin() / H * t_end;
    let exact = mode((-rate * t_end).exp(), -turned);

    let solve = |solver: &dyn Solver, kind, dt, tolerance| {
        let time = TimeConfiguration::new(t_end, StepControl::Fixed { dt });
        let central = FDGradientCalculator::new(ring(), 0, None, FDScheme::Central);
        let config = SolverConfiguration::new(time, kind)
            .with_calculator(Box::new(central))
            .with_calculator(Box::new(FDLaplacianCalculator::new(ring(), laplacian())));
        let scenario = Scenario::single(Box::new(Transport), Box::new(ring()));
        let result = solver.solve(&scenario, &config).unwrap();
        let last = result.states.last().unwrap();
        assert_close(last.as_scalar_field().unwrap(), &exact, tolerance);
    };
    solve(&RK4Solver, IntegratorKind::RK4, 2.5e-3, 1e-8);
    solve(
        &CrankNicolsonSolver::new(),
        IntegratorKind::CrankNicolson,
        1e-3,
        1e-5,
    );
}

#[test]
fn every_difference_wraps_around() {
    let grid = ring();
    let (u, w) = (mode(1.0, 0.4), mode(3.0, -1.1));
    let forward = |shift: f64, a: f64| (mode(a, shift + PHASE) - mode(a, shift)) / H;
    let central = |shift: f64, a: f64| mode(-a * PHASE.sin() / H, shift - TAU / 4.0);
    let second = |shift: f64, a: f64| mode(-a * 2.0 * (1.0 - PHASE.cos()) / (H * H), shift);

    let scalar = ContextValue::ScalarField(u.clone());
    let apply = |value: Result<ContextValue, OxiflowError>| {
        value.unwrap().as_scalar_field().unwrap().clone()
    };
    let upwind = |direction| apply(UpwindGradient::new(direction).apply(&scalar, &grid));
    assert_close(&upwind(Direction::Forward), &forward(0.4, 1.0), 1e-11);
    assert_close(
        &upwind(Direction::Backward),
        &forward(0.4 - PHASE, 1.0),
        1e-11,
    );
    let gradient = apply(CenteredGradient::new().apply(&scalar, &grid));
    assert_close(&gradient, &central(0.4, 1.0), 1e-11);
    let laplace = apply(CenteredLaplacian::new().apply(&scalar, &grid));
    assert_close(&laplace, &second(0.4, 1.0), 1e-10);

    // The components of a field with several values per node too.
    let columns = ContextValue::VectorField(DMatrix::from_columns(&[u, w]));
    let ctx = ComputeContext::new(0.0, 0.1);
    let calculator = FDLaplacianCalculator::new(ring(), laplacian()).with_component(1);
    let laplace = apply(calculator.compute(&columns, &ctx));
    assert_close(&laplace, &second(-1.1, 3.0), 1e-10);
}

#[test]
fn a_condition_on_an_end_of_a_ring_is_refused() {
    let end = BoundaryRegion::Face {
        axis: 0,
        side: FaceSide::Lower,
    };
    let domain = Domain::new("ring", Box::new(Transport), Box::new(ring()))
        .with_boundary_conditions(vec![Box::new(Neumann::constant(end, 0.0))]);
    let error = Scenario::multi(vec![domain])
        .unwrap()
        .validate()
        .unwrap_err();
    assert!(error.to_string().contains("periodic"), "{error}");
}
