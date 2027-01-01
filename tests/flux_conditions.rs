//! Neumann and Robin conditions as fluxes
//! ([DA-075](https://github.com/biface/oxiflow/issues/234),
//! [#239](https://github.com/biface/oxiflow/issues/239)): order of
//! convergence, conservation, and refusal of a condition nothing applies.

use std::sync::Arc;

use nalgebra::DVector;
use oxiflow::boundary::{BoundaryCondition, Dirichlet, Neumann, Robin};
use oxiflow::context::calculators::FDLaplacianCalculator;
use oxiflow::context::{ComputeContext, ContextValue, ContextVariable, OxiflowError};
use oxiflow::expression::Expression;
use oxiflow::mesh::{BoundaryRegion, FaceSide, Mesh, UniformGrid1D};
use oxiflow::model::{DiscretizedModel, PhysicalModel, PrescribedInitialState, RequiresContext};
use oxiflow::operators::fv::FVCenteredFlux;
use oxiflow::operators::FluxBoundary;
use oxiflow::solver::methods::{CrankNicolsonSolver, RK4Solver};
use oxiflow::solver::{
    Domain, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl, TimeConfiguration,
};

const LOWER: BoundaryRegion = BoundaryRegion::Face {
    axis: 0,
    side: FaceSide::Lower,
};
const UPPER: BoundaryRegion = BoundaryRegion::Face {
    axis: 0,
    side: FaceSide::Upper,
};
const T_END: f64 = 0.1;

fn laplacian() -> ContextVariable {
    ContextVariable::External {
        name: "laplacian".into(),
    }
}

/// du/dt = d²u/dx², from `initial`.
struct Diffusion {
    initial: fn(f64) -> f64,
}

impl RequiresContext for Diffusion {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![laplacian()]
    }
}

impl PhysicalModel for Diffusion {
    fn compute_physics(
        &self,
        _state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        ctx.external(laplacian()).cloned()
    }

    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        ContextValue::ScalarField(DVector::from_iterator(
            mesh.n_dof(),
            (0..mesh.n_dof()).map(|i| (self.initial)(mesh.coordinates(i)[0])),
        ))
    }

    fn name(&self) -> &str {
        "diffusion"
    }
}

type Conditions = Vec<Box<dyn BoundaryCondition>>;

fn solve(
    solver: &dyn Solver,
    kind: IntegratorKind,
    n: usize,
    dt: f64,
    initial: fn(f64) -> f64,
    conditions: Conditions,
) -> Result<DVector<f64>, OxiflowError> {
    let states = saved_states(solver, kind, n, dt, initial, conditions)?;
    states.last().unwrap().as_scalar_field().cloned()
}

fn saved_states(
    solver: &dyn Solver,
    kind: IntegratorKind,
    n: usize,
    dt: f64,
    initial: fn(f64) -> f64,
    conditions: Conditions,
) -> Result<Vec<ContextValue>, OxiflowError> {
    let grid = UniformGrid1D::new(n, 0.0, 1.0)?;
    let mesh: Arc<dyn Mesh> = Arc::new(UniformGrid1D::new(n, 0.0, 1.0)?);
    let domain = Domain::new("bar", Box::new(Diffusion { initial }), Box::new(grid))
        .with_boundary_conditions(conditions);
    let time = TimeConfiguration::new(T_END, StepControl::Fixed { dt });
    let config = SolverConfiguration::new(time, kind)
        .with_calculator(Box::new(FDLaplacianCalculator::new(mesh, laplacian())));
    let result = solver.solve(&Scenario::multi(vec![domain])?, &config)?;
    Ok(result.states)
}

// ── Order ─────────────────────────────────────────────────────────────────────

/// u = exp(-4t) cos(2x + 0.7) solves the equation.
fn exact(x: f64, t: f64) -> f64 {
    (-4.0 * t).exp() * (2.0 * x + 0.7).cos()
}

fn slope(x: f64, t: f64) -> f64 {
    -2.0 * (-4.0 * t).exp() * (2.0 * x + 0.7).sin()
}

fn neumann() -> Conditions {
    vec![
        Box::new(Neumann::of_t(LOWER, |t| -slope(0.0, t))),
        Box::new(Neumann::of_t(UPPER, |t| slope(1.0, t))),
    ]
}

fn robin() -> Conditions {
    let (alpha, beta) = (3.0, 0.5);
    vec![
        Box::new(Robin::of_t(LOWER, alpha, beta, move |t| {
            alpha * exact(0.0, t) - beta * slope(0.0, t)
        })),
        Box::new(Robin::of_t(UPPER, alpha, beta, move |t| {
            alpha * exact(1.0, t) + beta * slope(1.0, t)
        })),
    ]
}

fn error(u: &DVector<f64>) -> f64 {
    let dx = 1.0 / (u.len() - 1) as f64;
    u.iter()
        .enumerate()
        .map(|(i, u)| (u - exact(i as f64 * dx, T_END)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn fluxes_keep_the_second_order_of_the_interior() {
    for (name, conditions) in [("Neumann", neumann as fn() -> Conditions), ("Robin", robin)] {
        let errors: Vec<f64> = [(21, 1e-3), (41, 2.5e-4), (81, 6.25e-5)]
            .into_iter()
            .map(|(n, dt)| {
                let kind = IntegratorKind::RK4;
                error(&solve(&RK4Solver, kind, n, dt, |x| exact(x, 0.0), conditions()).unwrap())
            })
            .collect();
        assert!(errors[2] < 1e-4, "{name}: {errors:?}");
        for pair in errors.windows(2) {
            let order = (pair[0] / pair[1]).log2();
            assert!((1.95..2.1).contains(&order), "{name}: order {order}");
        }
    }
}

#[test]
fn an_implicit_solver_brings_the_flux_into_its_jacobian() {
    // A step a hundred times the explicit limit.
    let solver = CrankNicolsonSolver::new();
    let kind = IntegratorKind::CrankNicolson;
    for conditions in [neumann(), robin()] {
        let u = solve(
            &solver,
            kind.clone(),
            101,
            5e-3,
            |x| exact(x, 0.0),
            conditions,
        )
        .unwrap();
        assert!(error(&u) < 5e-4, "{}", error(&u));
    }
}

#[test]
fn a_steady_wall_between_a_held_face_and_a_convective_one_is_exact() {
    // u = 1 - 0.6 x: held at 1, and u + (2/3) du/dn = 0 on the other face.
    let conditions: Conditions = vec![
        Box::new(Dirichlet::constant(LOWER, 1.0)),
        Box::new(Robin::constant(UPPER, 1.0, 2.0 / 3.0, 0.0)),
    ];
    let u = solve(
        &RK4Solver,
        IntegratorKind::RK4,
        11,
        1e-3,
        |x| 1.0 - 0.6 * x,
        conditions,
    )
    .unwrap();
    for (i, u) in u.iter().enumerate() {
        assert!((u - (1.0 - 0.06 * i as f64)).abs() < 1e-13, "node {i}: {u}");
    }
}

// ── Expressions ───────────────────────────────────────────────────────────────

#[test]
fn an_expression_of_time_runs_as_the_same_function() {
    let g = |t: f64| 1.0 + 0.5 * (30.0 * t).sin();
    let expression = || 1.0 + 0.5 * (30.0 * Expression::Time).sin();
    let pairs: [(&str, Conditions, Conditions); 2] = [
        (
            "Dirichlet and Neumann",
            vec![
                Box::new(Dirichlet::of_t(LOWER, g)),
                Box::new(Neumann::of_t(UPPER, g)),
            ],
            vec![
                Box::new(Dirichlet::from_expression(LOWER, expression())),
                Box::new(Neumann::from_expression(UPPER, expression())),
            ],
        ),
        (
            "Robin and Dirichlet",
            vec![
                Box::new(Robin::of_t(LOWER, 3.0, 0.5, g)),
                Box::new(Dirichlet::of_t(UPPER, g)),
            ],
            // The upper face is at x = 1: reading it changes nothing.
            vec![
                Box::new(Robin::from_expression(LOWER, 3.0, 0.5, expression())),
                Box::new(Dirichlet::from_expression(
                    UPPER,
                    expression() * Expression::Coord(0),
                )),
            ],
        ),
    ];
    let bits = |solver: &dyn Solver, kind, dt, conditions| -> Vec<u64> {
        let states = saved_states(solver, kind, 21, dt, |x| 1.0 + x, conditions).unwrap();
        let fields = states.iter().map(|s| s.as_scalar_field().unwrap());
        fields.flat_map(|u| u.iter().map(|v| v.to_bits())).collect()
    };
    for (name, functions, expressions) in pairs {
        let expected = bits(&RK4Solver, IntegratorKind::RK4, 1e-3, functions);
        assert_eq!(expected.len(), 101 * 21);
        let found = bits(&RK4Solver, IntegratorKind::RK4, 1e-3, expressions);
        assert!(expected == found, "{name}");
    }
}

// ── Conservation ──────────────────────────────────────────────────────────────

/// Trapezoidal rule: the end nodes hold half a cell.
fn mass(u: &DVector<f64>) -> f64 {
    let dx = 1.0 / (u.len() - 1) as f64;
    dx * (u.sum() - 0.5 * (u[0] + u[u.len() - 1]))
}

#[test]
fn a_closed_bar_keeps_its_mass_and_a_flux_adds_exactly_what_enters() {
    let bump = |x: f64| (-((x - 0.2) / 0.15).powi(2)).exp();
    let start = DVector::from_iterator(41, (0..41).map(|i| bump(i as f64 / 40.0)));
    for (entering, leaving) in [(0.0, 0.0), (0.7, -0.3)] {
        let conditions: Conditions = vec![
            Box::new(Neumann::constant(LOWER, entering)),
            Box::new(Neumann::constant(UPPER, leaving)),
        ];
        let u = solve(&RK4Solver, IntegratorKind::RK4, 41, 2e-4, bump, conditions).unwrap();
        let expected = mass(&start) + (entering + leaving) * T_END;
        assert!(
            (mass(&u) - expected).abs() < 1e-13,
            "{} {expected}",
            mass(&u)
        );
        assert!((u[0] - start[0]).abs() > 0.1, "the end node must evolve");
    }
}

#[test]
fn a_closed_finite_volume_column_keeps_its_mass() {
    let grid = || UniformGrid1D::new(20, 0.0, 1.0).unwrap();
    let start = DVector::from_iterator(20, (0..20).map(|i| f64::from(i < 5)));
    let run = |closure| {
        let scheme = FVCenteredFlux::new(0.0, 1.0, closure);
        let model = DiscretizedModel::new(Arc::new(scheme), Arc::new(grid()), "column");
        let state = ContextValue::ScalarField(start.clone());
        let model = PrescribedInitialState::new(Box::new(model), state);
        let conditions: Conditions = vec![
            Box::new(Neumann::constant(LOWER, 0.0)),
            Box::new(Neumann::constant(UPPER, 0.0)),
        ];
        let domain = Domain::new("column", Box::new(model), Box::new(grid()))
            .with_boundary_conditions(conditions);
        let time = TimeConfiguration::new(T_END, StepControl::Fixed { dt: 5e-4 });
        let config = SolverConfiguration::new(time, IntegratorKind::RK4);
        RK4Solver.solve(&Scenario::multi(vec![domain])?, &config)
    };
    let result = run(FluxBoundary::Conditions).unwrap();
    let u = result.states.last().unwrap().as_scalar_field().unwrap();
    assert!((u.sum() - 5.0).abs() < 1e-12, "{}", u.sum());
    assert!(u[19] > 0.01);

    // The same conditions, closed by a scheme that does not read them.
    let Err(OxiflowError::PreconditionFailed { message, .. }) = run(FluxBoundary::Truncation)
    else {
        panic!("conditions that nothing applies must be refused");
    };
    assert!(message.contains("x_min"), "{message}");
}

#[test]
fn a_robin_condition_without_its_gradient_term_is_refused() {
    let conditions: Conditions = vec![Box::new(Robin::constant(UPPER, 1.0, 0.0, 1.0))];
    let run = solve(&RK4Solver, IntegratorKind::RK4, 11, 1e-3, |x| x, conditions);
    let Err(OxiflowError::ComputationFailed { source, .. }) = run else {
        panic!("accepted");
    };
    assert!(source.to_string().contains("Dirichlet"), "{source}");
}
