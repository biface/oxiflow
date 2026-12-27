//! # Integration test: domains built from their spec ([#108](https://github.com/biface/oxiflow/issues/108))
//!
//! A [`DomainSpec`] is the external form of a [`Domain`]
//! ([DT-027](https://github.com/biface/oxiflow/issues/75) amendment 1). These
//! tests check, through the public API only, that a domain built from its
//! spec runs exactly as the same domain built in code, that the conversion
//! reports the errors of its parts, and, with the `serde` feature, that a
//! domain reads from a configuration file.

use std::sync::Arc;

use nalgebra::DVector;
use oxiflow::{
    boundary::{BoundaryConditionSpec, BoundaryValueSpec, Dirichlet},
    context::{calculators::Interpolation, error::OxiflowError, value::ContextValue},
    expression::Expression,
    mesh::{BoundaryRegion, BoundaryRegionSpec, FaceSide, Mesh, MeshSpec, UniformGrid1D},
    model::{DiscretizedModel, InitialStateSpec, ModelSpec, PrescribedInitialState},
    operators::{fv::FVUpwindFlux, FluxBoundary, FluxBoundarySpec, FluxSchemeSpec},
    solver::{
        config::{IntegratorKind, StepControl, TimeConfiguration},
        methods::ForwardEulerSolver,
        Domain, DomainSpec, Scenario, Solver, SolverConfiguration,
    },
};

const N_POINTS: usize = 51;
const VELOCITY: f64 = 1.0;
const DIFFUSION: f64 = 1e-3;
/// Courant number 0.5 on the grid below, Fourier number 0.025.
const DT: f64 = 0.01;
const T_END: f64 = 0.5;

const INLET: BoundaryRegion = BoundaryRegion::Face {
    axis: 0,
    side: FaceSide::Lower,
};
const OUTLET: BoundaryRegion = BoundaryRegion::Face {
    axis: 0,
    side: FaceSide::Upper,
};

fn mesh_spec(n_points: usize) -> MeshSpec {
    MeshSpec::UniformGrid1D {
        n_points,
        x_start: 0.0,
        x_end: 1.0,
    }
}

fn upwind_spec() -> ModelSpec {
    ModelSpec::Discretized {
        scheme: FluxSchemeSpec::FVUpwind {
            velocity: VELOCITY,
            diffusion: DIFFUSION,
            boundary: FluxBoundarySpec::Truncation,
        },
        name: None,
    }
}

/// An advected ramp: the inlet value rises linearly from 0 to 1 over the
/// first unit of time, as `value` describes it; the outlet is held at 0.
fn ramp_spec(value: BoundaryValueSpec) -> DomainSpec {
    DomainSpec::new("column", mesh_spec(N_POINTS), upwind_spec())
        .with_boundary_conditions(vec![
            BoundaryConditionSpec::Dirichlet {
                region: INLET.into(),
                value,
            },
            BoundaryConditionSpec::Dirichlet {
                region: OUTLET.into(),
                value: BoundaryValueSpec::Constant(0.0),
            },
        ])
        .with_initial_state(InitialStateSpec::Uniform(0.0))
}

fn tabulated_ramp() -> BoundaryValueSpec {
    BoundaryValueSpec::Tabulated {
        points: vec![(0.0, 0.0), (1.0, 1.0)],
        interpolation: Interpolation::Linear,
    }
}

/// The domain of [`ramp_spec`], built in code. Between the points (0, 0)
/// and (1, 1), linear interpolation computes `0 + (1 − 0)·(t − 0)/(1 − 0)`,
/// which is `t` exactly in floating point.
fn ramp_in_code() -> Result<Domain, OxiflowError> {
    let grid = Arc::new(UniformGrid1D::new(N_POINTS, 0.0, 1.0)?);
    let scheme = Arc::new(FVUpwindFlux::new(
        VELOCITY,
        DIFFUSION,
        FluxBoundary::Truncation,
    ));
    let model = PrescribedInitialState::new(
        Box::new(DiscretizedModel::new(
            scheme,
            Arc::clone(&grid),
            "fv_upwind",
        )),
        ContextValue::ScalarField(DVector::zeros(N_POINTS)),
    );
    Ok(
        Domain::new("column", Box::new(model), Box::new(grid)).with_boundary_conditions(vec![
            Box::new(Dirichlet::of_t(INLET, |t: f64| t.clamp(0.0, 1.0))),
            Box::new(Dirichlet::constant(OUTLET, 0.0)),
        ]),
    )
}

fn run(domain: Domain) -> Result<Vec<ContextValue>, OxiflowError> {
    run_from(domain, 0.0)
}

fn run_from(domain: Domain, t_start: f64) -> Result<Vec<ContextValue>, OxiflowError> {
    let scenario = Scenario::multi(vec![domain])?.with_t_start(t_start);
    let config = SolverConfiguration::new(
        TimeConfiguration::new(T_END, StepControl::Fixed { dt: DT }),
        IntegratorKind::Euler,
    );
    Ok(ForwardEulerSolver.solve(&scenario, &config)?.states)
}

#[test]
fn a_domain_from_its_spec_runs_as_the_domain_built_in_code() -> Result<(), OxiflowError> {
    let expected = run(ramp_in_code()?)?;
    assert!(expected.len() > 1);
    // The ramp has entered the column: the comparison is not between zeros.
    let last = expected.last().unwrap().as_scalar_field()?;
    assert!(last[1] > 0.0);

    let expression = BoundaryValueSpec::Expression(Expression::Time.min(1.0));
    for value in [tabulated_ramp(), expression] {
        let from_spec = Domain::try_from(ramp_spec(value))?;
        assert_eq!(from_spec.model.name(), "fv_upwind");
        assert_eq!(from_spec.boundary_conditions.len(), 2);
        assert_eq!(run(from_spec)?, expected);
    }
    Ok(())
}

#[test]
fn a_coordinate_the_mesh_does_not_have_is_refused_when_the_domain_is_built() {
    let value = BoundaryValueSpec::Expression(Expression::Coord(1));
    let Err(OxiflowError::InvalidDomain(message)) = Domain::try_from(ramp_spec(value)) else {
        panic!("coordinate 1 of a 1D grid must be refused");
    };
    assert!(message.contains("'column'"), "{message}");
    assert!(message.contains("x_min"), "{message}");
}

#[test]
fn a_condition_placed_by_name_acts_as_the_one_placed_by_its_region() -> Result<(), OxiflowError> {
    let on = |names: [BoundaryRegionSpec; 2]| {
        let mut spec = ramp_spec(tabulated_ramp());
        for (condition, name) in spec.boundary_conditions.iter_mut().zip(names) {
            let BoundaryConditionSpec::Dirichlet { region, .. } = condition else {
                panic!("the ramp has two Dirichlet conditions");
            };
            *region = name;
        }
        Domain::try_from(spec)
    };
    let expected = run(ramp_in_code()?)?;
    assert_eq!(run(on(["x_min".into(), "x_max".into()])?)?, expected);

    let Err(OxiflowError::InvalidDomain(message)) = on(["inlet".into(), "x_max".into()]) else {
        panic!("a name the mesh does not know must be refused");
    };
    for part in ["'column'", "'inlet'", "x_min, x_max"] {
        assert!(message.contains(part), "{message}");
    }
    Ok(())
}

#[test]
fn a_periodic_grid_runs_as_the_one_built_in_code() -> Result<(), OxiflowError> {
    let mut spec = spec_starting_from(wave().0).with_boundary_conditions(vec![]);
    spec.mesh = MeshSpec::PeriodicGrid1D {
        n_points: N_POINTS,
        x_start: 0.0,
        x_end: 1.0,
    };
    spec.model = ModelSpec::Discretized {
        scheme: FluxSchemeSpec::FVUpwind {
            velocity: VELOCITY,
            diffusion: DIFFUSION,
            boundary: FluxBoundarySpec::Periodic,
        },
        name: None,
    };
    let ring = Arc::new(UniformGrid1D::periodic(N_POINTS, 0.0, 1.0)?);
    let scheme = Arc::new(FVUpwindFlux::new(
        VELOCITY,
        DIFFUSION,
        FluxBoundary::Periodic,
    ));
    let model = DiscretizedModel::new(scheme, Arc::clone(&ring), "ring");
    let in_code =
        Domain::new("ring", Box::new(model), Box::new(ring)).with_initial_expression(wave().0);
    assert_eq!(run(Domain::try_from(spec)?)?, run(in_code)?);
    Ok(())
}

#[test]
fn a_mesh_of_elements_is_refused_for_a_model_that_needs_a_grid() {
    let mut spec = ramp_spec(tabulated_ramp());
    spec.mesh = MeshSpec::UnstructuredMesh2D {
        nodes: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        elements: vec![[0, 1, 2]],
        regions: vec![],
    };
    let Err(OxiflowError::InvalidDomain(message)) = Domain::try_from(spec) else {
        panic!("no model can be described on triangles");
    };
    assert!(message.contains("'column'"), "{message}");
    assert!(message.contains("needs a uniform 1D grid"), "{message}");
}

#[test]
fn an_invalid_mesh_is_reported_by_the_mesh() {
    let spec = DomainSpec::new("column", mesh_spec(1), upwind_spec());
    assert!(matches!(
        Domain::try_from(spec),
        Err(OxiflowError::PreconditionFailed {
            context: "UniformGrid1D",
            ..
        })
    ));
}

#[test]
fn an_initial_state_of_the_wrong_length_is_refused() {
    let spec = DomainSpec::new("column", mesh_spec(5), upwind_spec())
        .with_initial_state(InitialStateSpec::Values(vec![0.0, 1.0, 2.0]));
    let Err(OxiflowError::InvalidDomain(message)) = Domain::try_from(spec) else {
        panic!("a mis-sized initial state must be refused");
    };
    assert!(message.contains("'column'"), "{message}");
    assert!(message.contains("3 rows"), "{message}");
}

/// A wave sin(2πx)·(1 + t), as an expression and as its closure.
fn wave() -> (Expression, impl Fn(f64, f64) -> f64) {
    use std::f64::consts::TAU;
    let expression = (TAU * Expression::Coord(0)).sin() * (1.0 + Expression::Time);
    (expression, |x, t| (TAU * x).sin() * (1.0 + t))
}

fn spec_starting_from(expression: Expression) -> DomainSpec {
    ramp_spec(tabulated_ramp()).with_initial_state(InitialStateSpec::Expression(expression))
}

#[test]
fn an_initial_expression_runs_as_the_state_computed_in_code() -> Result<(), OxiflowError> {
    let (expression, closure) = wave();
    let t_start = 0.25;
    let grid = UniformGrid1D::new(N_POINTS, 0.0, 1.0)?;
    let state = DVector::from_fn(N_POINTS, |i, _| closure(grid.coordinates(i)[0], t_start));
    let mut in_code = ramp_in_code()?;
    in_code.model = Box::new(PrescribedInitialState::new(
        in_code.model,
        ContextValue::ScalarField(state.clone()),
    ));

    let from_spec = Domain::try_from(spec_starting_from(expression))?;
    let states = run_from(from_spec, t_start)?;
    // The conditions hold the two ends from the first state on.
    let interior = 1..N_POINTS - 1;
    let start = states[0].as_scalar_field()?;
    assert_eq!(
        start.as_slice()[interior.clone()],
        state.as_slice()[interior]
    );
    assert!(states.len() > 10);
    assert_eq!(states, run_from(in_code, t_start)?);
    Ok(())
}

#[test]
fn a_snapshot_replaces_the_initial_expression_of_a_file() -> Result<(), OxiflowError> {
    let mut domain = Domain::try_from(spec_starting_from(wave().0))?;
    let snapshot = ContextValue::ScalarField(DVector::from_element(N_POINTS, 0.5));
    domain.model = Box::new(PrescribedInitialState::new(domain.model, snapshot));
    // On a node that no condition holds.
    assert_eq!(run(domain)?[0].as_scalar_field()?[1], 0.5);
    Ok(())
}

#[test]
fn an_initial_expression_is_checked_when_the_domain_is_built() {
    let build = |expression| Domain::try_from(spec_starting_from(expression));
    let Err(OxiflowError::InvalidDomain(message)) = build(Expression::Coord(1)) else {
        panic!("coordinate 1 of a 1D grid must be refused");
    };
    assert!(message.contains("'column'"), "{message}");
    // ln x has no value on the first node.
    assert!(matches!(
        build(Expression::Coord(0).ln()),
        Err(OxiflowError::Expression { .. })
    ));
}

#[test]
fn an_initial_expression_without_a_value_at_zero_can_start_later() -> Result<(), OxiflowError> {
    // 1/t: refused by a run that starts at 0, not before.
    let spec = || spec_starting_from(1.0 / Expression::Time);
    let states = run_from(Domain::try_from(spec())?, 0.25)?;
    assert_eq!(states[0].as_scalar_field()?[1], 4.0);
    assert!(matches!(
        run(Domain::try_from(spec())?),
        Err(OxiflowError::Expression { .. })
    ));
    Ok(())
}

#[test]
fn an_unordered_tabulated_value_is_refused() {
    let spec =
        DomainSpec::new("column", mesh_spec(5), upwind_spec()).with_boundary_conditions(vec![
            BoundaryConditionSpec::Dirichlet {
                region: INLET.into(),
                value: BoundaryValueSpec::Tabulated {
                    points: vec![(0.0, 0.0), (0.0, 1.0)],
                    interpolation: Interpolation::Linear,
                },
            },
        ]);
    assert!(matches!(
        Domain::try_from(spec),
        Err(OxiflowError::ExternalData(_))
    ));
}

#[cfg(feature = "serde")]
#[test]
fn a_domain_reads_from_a_configuration_file() -> Result<(), OxiflowError> {
    let json = r#"{
        "id": "column",
        "mesh": { "UniformGrid1D": { "n_points": 200, "x_start": 0.0, "x_end": 0.25 } },
        "model": { "Discretized": { "scheme": {
            "FVUpwind": { "velocity": 1.0e-3, "diffusion": 1.0e-6, "boundary": "Truncation" }
        } } },
        "boundary_conditions": [
            { "DanckwertsInlet": { "dispersion": 1.0e-6, "velocity": 1.0e-3,
                                   "feed_variable": { "External": { "name": "feed" } } } },
            { "Outflow": { "region": "x_max" } }
        ],
        "initial_state": { "Expression": { "Mul": [ { "Constant": 2.0 }, { "Coord": 0 } ] } }
    }"#;
    let spec: DomainSpec = serde_json::from_str(json).expect("valid configuration");
    assert_eq!(
        spec.initial_state,
        Some(InitialStateSpec::Expression(2.0 * Expression::Coord(0)))
    );
    let domain = Domain::try_from(spec)?;
    assert_eq!(domain.id.to_string(), "column");
    assert_eq!(domain.mesh.n_dof(), 200);
    assert_eq!(domain.model.name(), "fv_upwind");
    assert_eq!(domain.boundary_conditions.len(), 2);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn optional_parts_of_a_domain_may_be_left_out() {
    let json = r#"{
        "id": "column",
        "mesh": { "UniformGrid1D": { "n_points": 5, "x_start": 0.0, "x_end": 1.0 } },
        "model": { "Discretized": { "scheme": {
            "WENO3": { "velocity": 1.0, "diffusion": 0.0, "boundary": "Periodic" }
        }, "name": "advection" } }
    }"#;
    let spec: DomainSpec = serde_json::from_str(json).expect("valid configuration");
    assert!(spec.boundary_conditions.is_empty());
    assert!(spec.initial_state.is_none());
    let domain = Domain::try_from(spec).unwrap();
    assert_eq!(domain.model.name(), "advection");
}
