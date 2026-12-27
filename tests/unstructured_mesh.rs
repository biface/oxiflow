//! A domain whose geometry is an unstructured mesh, run by the engine
//! ([DD-050](https://github.com/biface/oxiflow/issues/151),
//! [#237](https://github.com/biface/oxiflow/issues/237)).
//!
//! No spatial operator works on these meshes before v0.12.0: the model
//! relaxes towards zero at each node, `du/dt = -u`, which is enough to check
//! that the initial condition, the boundary conditions and the regions of
//! the mesh go through a run.

use std::sync::Arc;

use oxiflow::boundary::{BoundaryCondition, Dirichlet, Neumann, Outflow};
use oxiflow::context::{
    ComputeContext, ContextValue, ContextVariable, OxiflowError, PhysicalQuantity,
};
use oxiflow::expression::Expression;
use oxiflow::mesh::{
    BoundaryRegion, FiniteElementMesh, Mesh, NodeCoordinates, TetrahedralMesh3D, UnstructuredMesh2D,
};
use oxiflow::model::{FieldDefinition, FieldRank, PhysicalModel, PointwiseField, RequiresContext};
use oxiflow::solver::methods::RK4Solver;
use oxiflow::solver::{
    Domain, DomainId, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl,
    TimeConfiguration,
};

/// `du/dt = -u`, from the sum of the coordinates, in any dimension.
struct Relaxation;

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
        Ok(ContextValue::ScalarField(-1.0 * state.as_scalar_field()?))
    }

    fn fields(&self) -> Vec<FieldDefinition> {
        let quantity = PhysicalQuantity::temperature();
        vec![FieldDefinition::new("u", quantity, FieldRank::Scalar)]
    }

    fn initial_condition(&self, _field: &FieldDefinition) -> Option<PointwiseField<'_>> {
        Some(Box::new(|x, _t, out| {
            out[0] = x.iter().sum();
            Ok(())
        }))
    }

    fn name(&self) -> &str {
        "relaxation"
    }
}

/// A square of side 2 around its centre, node 4; `left` and `bottom` share
/// the corner, node 0.
fn square() -> UnstructuredMesh2D {
    let nodes = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [1.0, 1.0]];
    let elements = vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
    UnstructuredMesh2D::new(NodeCoordinates::new(nodes), elements)
        .unwrap()
        .with_boundary_regions([([0, 3], 1), ([0, 1], 2)])
        .unwrap()
        .with_region_name(1, "left")
        .unwrap()
        .with_region_name(2, "bottom")
        .unwrap()
}

/// Nothing on the rest of the boundary.
fn open() -> Box<dyn BoundaryCondition> {
    Box::new(Outflow::new(BoundaryRegion::Rest))
}

fn run(domain: Domain) -> Result<ContextValue, OxiflowError> {
    solve(&Scenario::multi(vec![domain])?)
}

fn solve(scenario: &Scenario) -> Result<ContextValue, OxiflowError> {
    let config = SolverConfiguration::new(
        TimeConfiguration::new(1.0, StepControl::Fixed { dt: 0.01 }),
        IntegratorKind::RK4,
    );
    let result = RK4Solver.solve(scenario, &config)?;
    Ok(result.states.last().unwrap().clone())
}

#[test]
fn conditions_hold_the_vertices_of_their_regions() {
    let mesh = Arc::new(square());
    let on = |name, value| -> Box<Dirichlet> {
        Box::new(Dirichlet::constant(mesh.region(name).unwrap(), value))
    };
    let conditions: Vec<Box<dyn BoundaryCondition>> =
        vec![open(), on("left", 5.0), on("bottom", 7.0)];
    let domain = Domain::new("plate", Box::new(Relaxation), Box::new(Arc::clone(&mesh)))
        .with_boundary_conditions(conditions);
    let scenario = Scenario::multi(vec![domain]).unwrap();
    let shared = scenario.shared_unknowns(&DomainId::new("plate")).unwrap();
    let state = solve(&scenario).unwrap();
    let u = state.as_scalar_field().unwrap();

    // The corner is in both regions: the condition declared last holds it.
    assert_eq!((u[0], u[1], u[3]), (7.0, 7.0, 5.0));
    let [corner] = &shared[..] else {
        panic!("only the corner is shared, not {shared:?}");
    };
    assert_eq!((corner.field.as_deref(), corner.node), (Some("u"), 0));
    let (left, bottom) = (BoundaryRegion::Group(1), BoundaryRegion::Group(2));
    assert_eq!(corner.regions, [Some(left), Some(bottom)]);
    // The others relax from x + y.
    let decay = (-1.0_f64).exp();
    assert!((u[2] - 4.0 * decay).abs() < 1e-9);
    assert!((u[4] - 2.0 * decay).abs() < 1e-9);
}

#[test]
fn a_condition_on_the_rest_holds_the_other_sides() {
    let mesh = Arc::new(square());
    let left = Dirichlet::constant(mesh.region("left").unwrap(), 5.0);
    let rest = Dirichlet::constant(BoundaryRegion::Rest, 0.5);
    let domain = Domain::new("plate", Box::new(Relaxation), Box::new(mesh))
        .with_boundary_conditions(vec![Box::new(rest), Box::new(left)]);
    let state = run(domain).unwrap();
    let u = state.as_scalar_field().unwrap();
    assert_eq!((u[0], u[1], u[2], u[3]), (5.0, 0.5, 0.5, 5.0));
}

/// The plate with `condition` on its left side, nothing on the others.
fn plate(condition: impl BoundaryCondition + 'static) -> Domain {
    Domain::new("plate", Box::new(Relaxation), Box::new(square()))
        .with_boundary_conditions(vec![open(), Box::new(condition)])
}

const LEFT: BoundaryRegion = BoundaryRegion::Group(1);
const BOTTOM: BoundaryRegion = BoundaryRegion::Group(2);

#[test]
fn a_value_follows_the_position_along_each_side() {
    let (x, y) = (Expression::Coord(0), Expression::Coord(1));
    let left = Dirichlet::from_expression(LEFT, 5.0 + y.clone() * Expression::Time);
    let bottom = Dirichlet::from_expression(BOTTOM, 7.0 - x.clone());
    let rest = Dirichlet::from_expression(BoundaryRegion::Rest, 10.0 * x + y);
    let domain = Domain::new("plate", Box::new(Relaxation), Box::new(square()))
        .with_boundary_conditions(vec![Box::new(rest), Box::new(left), Box::new(bottom)]);
    let state = run(domain).unwrap();
    let u = state.as_scalar_field().unwrap();
    // At t = 1. Node 0 is on both sides: the bottom is declared last. Node 2
    // is on neither.
    assert_eq!((u[0], u[1], u[2], u[3]), (7.0, 5.0, 22.0, 7.0));
}

#[test]
fn an_expression_that_loses_its_value_during_a_run_stops_it() {
    let pole = Expression::Coord(1) / (Expression::Time - 0.5);
    let error = run(plate(Dirichlet::from_expression(LEFT, pole))).unwrap_err();
    assert!(matches!(error, OxiflowError::Expression { .. }));
    let message = error.to_string();
    for part in ["left", "node 0 at [0.0, 0.0]", "t = 0.5", "division"] {
        assert!(message.contains(part), "{part}: {message}");
    }
}

#[test]
fn an_expression_beyond_the_dimension_of_the_mesh_is_refused_before_the_run() {
    let domain = plate(Dirichlet::from_expression(LEFT, Expression::Coord(2)));
    let scenario = Scenario::multi(vec![domain]).unwrap();
    for result in [scenario.validate(), solve(&scenario).map(drop)] {
        let Err(OxiflowError::InvalidDomain(message)) = result else {
            panic!("accepted: {result:?}");
        };
        assert!(message.contains("'plate'"), "{message}");
        assert!(message.contains("on left"), "{message}");
    }
}

#[test]
fn a_flux_that_no_operator_reads_is_refused() {
    let flux = Neumann::from_expression(LEFT, Expression::Coord(1));
    assert!(matches!(
        run(plate(flux)),
        Err(OxiflowError::PreconditionFailed { .. })
    ));
}

#[test]
fn a_region_the_mesh_does_not_have_stops_the_run() {
    let condition = Dirichlet::constant(BoundaryRegion::Group(9), 1.0);
    let domain = Domain::new("plate", Box::new(Relaxation), Box::new(square()))
        .with_boundary_conditions(vec![Box::new(condition)]);
    let scenario = Scenario::multi(vec![domain]).unwrap();
    assert!(scenario.validate().is_err());
    let domain =
        Domain::new("plate", Box::new(Relaxation), Box::new(square())).with_boundary_conditions(
            vec![Box::new(Dirichlet::constant(BoundaryRegion::Group(9), 1.0))],
        );
    assert!(matches!(
        run(domain),
        Err(OxiflowError::PreconditionFailed { .. })
    ));
}

#[test]
fn the_same_model_runs_in_space() {
    let nodes = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let elements = vec![[0, 1, 2, 3], [1, 2, 3, 4]];
    let mesh = TetrahedralMesh3D::new(NodeCoordinates::new(nodes), elements).unwrap();
    let solid = Domain::new("solid", Box::new(Relaxation), Box::new(mesh))
        .with_boundary_conditions(vec![open()]);
    let state = run(solid).unwrap();
    let u = state.as_scalar_field().unwrap();
    assert!((u[4] - 3.0 * (-1.0_f64).exp()).abs() < 1e-9);
}

#[test]
fn both_meshes_are_finite_element_trait_objects() {
    let square: Box<dyn FiniteElementMesh> = Box::new(square());
    assert_eq!((square.n_elements(), square.n_dof()), (4, 5));
    assert_eq!(square.element_nodes(3), [3, 0, 4]);
    assert_eq!(square.coordinates(4), [1.0, 1.0]);
}
