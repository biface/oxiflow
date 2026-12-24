//! Flux schemes closed with the boundary conditions of their domain
//! (`FluxBoundary::Conditions`,
//! [DA-075](https://github.com/biface/oxiflow/issues/234),
//! [#239](https://github.com/biface/oxiflow/issues/239)).

use std::sync::Arc;

use nalgebra::DVector;
use oxiflow::boundary::{BoundaryCondition, Dirichlet, InjectionInlet, Outflow, TemporalInjection};
use oxiflow::context::{ContextValue, OxiflowError};
use oxiflow::mesh::{BoundaryRegion, FaceSide, Mesh, UniformGrid1D};
use oxiflow::model::{DiscretizedModel, PhysicalModel, PrescribedInitialState};
use oxiflow::operators::adaptive::AdaptiveFlux;
use oxiflow::operators::fv::{FVCenteredFlux, FVUpwindFlux};
use oxiflow::operators::limiters::{LimitedFlux, Limiter};
use oxiflow::operators::weno::{WENO3, WENO5};
use oxiflow::operators::FluxBoundary;
use oxiflow::solver::methods::RK4Solver;
use oxiflow::solver::{
    Domain, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl, TimeConfiguration,
};

const N: usize = 11;
const D: f64 = 0.01;
const LOWER: BoundaryRegion = BoundaryRegion::Face {
    axis: 0,
    side: FaceSide::Lower,
};
const UPPER: BoundaryRegion = BoundaryRegion::Face {
    axis: 0,
    side: FaceSide::Upper,
};

fn grid() -> UniformGrid1D {
    UniformGrid1D::new(N, 0.0, 1.0).unwrap()
}

/// Every scheme of the crate as a model that starts from `initial`.
fn models(
    v: f64,
    closure: &FluxBoundary,
    initial: fn(f64) -> f64,
) -> Vec<(&'static str, Box<dyn PhysicalModel>)> {
    let b = || closure.clone();
    let limiter = Limiter::VanLeer;
    let mesh = Arc::new(grid());
    let start = ContextValue::ScalarField(DVector::from_iterator(
        N,
        (0..N).map(|i| initial(mesh.coordinates(i)[0])),
    ));
    macro_rules! model {
        ($name:literal, $scheme:expr) => {{
            let model = DiscretizedModel::new(Arc::new($scheme), Arc::clone(&mesh), $name);
            let model = PrescribedInitialState::new(Box::new(model), start.clone());
            ($name, Box::new(model) as Box<dyn PhysicalModel>)
        }};
    }
    vec![
        model!("centered", FVCenteredFlux::new(v, D, b())),
        model!("upwind", FVUpwindFlux::new(v, D, b())),
        model!("WENO3", WENO3::new(v, D, b())),
        model!("WENO5", WENO5::new(v, D, b())),
        model!("limited", LimitedFlux::new(v, D, limiter, b())),
        model!("adaptive", AdaptiveFlux::new(v, D, limiter, 1.0, b())),
    ]
}

fn run(
    model: Box<dyn PhysicalModel>,
    conditions: Vec<Box<dyn BoundaryCondition>>,
) -> Result<Vec<ContextValue>, OxiflowError> {
    let domain =
        Domain::new("column", model, Box::new(grid())).with_boundary_conditions(conditions);
    let time = TimeConfiguration::new(0.2, StepControl::Fixed { dt: 0.01 });
    let config = SolverConfiguration::new(time, IntegratorKind::RK4);
    Ok(RK4Solver
        .solve(&Scenario::multi(vec![domain])?, &config)?
        .states)
}

fn injection(concentration: f64) -> InjectionInlet {
    InjectionInlet::new(TemporalInjection::Gaussian {
        center: 0.1,
        width: 0.05,
        peak_concentration: concentration,
    })
}

#[test]
fn declared_conditions_close_a_scheme_like_the_ones_it_is_given() {
    let given = FluxBoundary::GhostCell(Arc::new(injection(1.0)), Arc::new(injection(0.3)));
    let bump = |x: f64| (-40.0 * (x - 0.5) * (x - 0.5)).exp();
    for v in [0.8, -0.8] {
        let pairs =
            models(v, &given, bump)
                .into_iter()
                .zip(models(v, &FluxBoundary::Conditions, bump));
        for ((name, given), (_, declared)) in pairs {
            let conditions: Vec<Box<dyn BoundaryCondition>> =
                vec![Box::new(injection(1.0)), Box::new(injection(0.3).on(UPPER))];
            let given = run(given, vec![]).unwrap();
            assert_ne!(given.first(), given.last());
            assert_eq!(given, run(declared, conditions).unwrap(), "{name}, v = {v}");
        }
    }
}

#[test]
fn a_moving_linear_profile_is_exact_between_two_held_ends() {
    // u = 1 + 2 (x - v t) solves the equation, D included. The held nodes
    // are on the boundary: a mirror through the outer faces would not be
    // exact for the wide stencils.
    for v in [0.8, -0.8] {
        for (name, model) in models(v, &FluxBoundary::Conditions, |x| 1.0 + 2.0 * x) {
            let conditions: Vec<Box<dyn BoundaryCondition>> = vec![
                Box::new(Dirichlet::of_t(LOWER, move |t| 1.0 - 2.0 * v * t)),
                Box::new(Dirichlet::of_t(UPPER, move |t| 3.0 - 2.0 * v * t)),
            ];
            let states = run(model, conditions).unwrap();
            let last = states.last().unwrap().as_scalar_field().unwrap();
            for (i, u) in last.iter().enumerate() {
                let exact = 1.0 + 2.0 * (0.1 * i as f64 - v * 0.2);
                assert!((u - exact).abs() < 1e-12, "{name}, v = {v}, node {i}: {u}");
            }
        }
    }
}

#[test]
fn an_end_without_a_condition_is_refused_and_named() {
    for (name, model) in models(0.8, &FluxBoundary::Conditions, |x| x) {
        let result = run(model, vec![Box::new(injection(1.0))]);
        let Err(OxiflowError::PreconditionFailed { message, .. }) = result else {
            panic!("{name}: accepted");
        };
        assert!(message.contains("Upper"), "{name}: {message}");
    }
}

#[test]
fn outflows_at_both_ends_are_a_truncated_stencil() {
    let bump = |x: f64| (-40.0 * (x - 0.5) * (x - 0.5)).exp();
    for v in [0.8, -0.8] {
        let pairs = models(v, &FluxBoundary::Truncation, bump)
            .into_iter()
            .zip(models(v, &FluxBoundary::Conditions, bump));
        for ((name, truncated), (_, declared)) in pairs {
            let conditions: Vec<Box<dyn BoundaryCondition>> =
                vec![Box::new(Outflow::new(LOWER)), Box::new(Outflow::new(UPPER))];
            assert_eq!(
                run(truncated, vec![]).unwrap(),
                run(declared, conditions).unwrap(),
                "{name}, v = {v}"
            );
        }
    }
}

#[test]
fn an_outflow_lets_a_linear_profile_out_past_a_held_inlet() {
    for (v, inlet, outlet) in [(0.8, LOWER, UPPER), (-0.8, UPPER, LOWER)] {
        let end = if v > 0.0 { 1.0 } else { 3.0 };
        for (name, model) in models(v, &FluxBoundary::Conditions, |x| 1.0 + 2.0 * x) {
            let conditions: Vec<Box<dyn BoundaryCondition>> = vec![
                Box::new(Dirichlet::of_t(inlet, move |t| end - 2.0 * v * t)),
                Box::new(Outflow::new(outlet)),
            ];
            let states = run(model, conditions).unwrap();
            let last = states.last().unwrap().as_scalar_field().unwrap();
            for (i, u) in last.iter().enumerate() {
                let exact = 1.0 + 2.0 * (0.1 * i as f64 - v * 0.2);
                assert!((u - exact).abs() < 1e-12, "{name}, v = {v}, node {i}: {u}");
            }
        }
    }
}
