//! Every part of a boundary has a condition, or belongs to an interface
//! ([DA-075](https://github.com/biface/oxiflow/issues/234),
//! [#239](https://github.com/biface/oxiflow/issues/239)).

use std::sync::Arc;

use nalgebra::DVector;
use oxiflow::boundary::{BoundaryCondition, Dirichlet, Neumann, Outflow};
use oxiflow::context::calculators::FDLaplacianCalculator;
use oxiflow::context::{
    ComputeContext, ContextValue, ContextVariable, MultiDomainState, OxiflowError, PhysicalQuantity,
};
use oxiflow::coupling::{CouplingContext, CouplingOperator, Interface};
use oxiflow::mesh::{BoundaryRegion, Mesh, UniformGrid1D};
use oxiflow::model::{
    DiscretizedModel, FieldDefinition, FieldRank, PhysicalModel, PointwiseField, RequiresContext,
    Transport,
};
use oxiflow::operators::fv::FVUpwindFlux;
use oxiflow::operators::FluxBoundary;
use oxiflow::solver::methods::{ForwardEulerSolver, RK4Solver};
use oxiflow::solver::orchestrator::{MultiDomainOrchestrator, OrchestratorConfig};
use oxiflow::solver::{
    Domain, DomainId, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl,
    TimeConfiguration,
};

type Conditions = Vec<Box<dyn BoundaryCondition>>;

const N: usize = 6;

fn laplacian() -> ContextVariable {
    ContextVariable::External {
        name: "laplacian".into(),
    }
}

/// `du/dt = d²u/dx²`, from 0, for the fields given.
struct Heat(Vec<FieldDefinition>);

fn temperature() -> FieldDefinition {
    FieldDefinition::new("u", PhysicalQuantity::temperature(), FieldRank::Scalar)
}

impl RequiresContext for Heat {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![laplacian()]
    }
}

impl PhysicalModel for Heat {
    fn compute_physics(
        &self,
        _state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        Ok(ContextValue::ScalarField(
            ctx.external(laplacian())?.as_scalar_field()?.clone(),
        ))
    }

    fn fields(&self) -> Vec<FieldDefinition> {
        self.0.clone()
    }

    fn initial_condition(&self, _field: &FieldDefinition) -> Option<PointwiseField<'_>> {
        Some(Box::new(|_x, _t, out| {
            out.fill(0.0);
            Ok(())
        }))
    }

    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        ContextValue::ScalarField(DVector::zeros(mesh.n_dof()))
    }

    fn name(&self) -> &str {
        "heat"
    }
}

fn bar(id: &str, x_start: f64) -> UniformGrid1D {
    let grid = UniformGrid1D::new(N, x_start, x_start + 1.0).unwrap();
    match id {
        "left" => grid.with_region_name("x_max", "joint").unwrap(),
        _ => grid.with_region_name("x_min", "joint").unwrap(),
    }
}

fn end(name: &str) -> BoundaryRegion {
    bar("left", 0.0).region(name).unwrap()
}

fn domain(fields: Vec<FieldDefinition>, conditions: Conditions) -> Domain {
    Domain::new("left", Box::new(Heat(fields)), Box::new(bar("left", 0.0)))
        .with_boundary_conditions(conditions)
}

fn validate(domain: Domain) -> Result<(), OxiflowError> {
    Scenario::multi(vec![domain])?.validate()
}

fn message<T>(result: Result<T, OxiflowError>) -> String {
    match result {
        Ok(_) => panic!("accepted"),
        Err(error) => error.to_string(),
    }
}

// ── Coverage ──────────────────────────────────────────────────────────────────

#[test]
fn what_is_uncovered_is_listed_with_its_domain_field_and_region() {
    let error = message(validate(domain(vec![temperature()], vec![])));
    assert!(error.contains("domain 'left'"), "{error}");
    assert!(error.contains("u on x_min, u on joint"), "{error}");

    let hot = || Box::new(Dirichlet::constant(end("x_min"), 1.0));
    let error = message(validate(domain(vec![temperature()], vec![hot()])));
    assert!(error.contains("for u on joint;"), "{error}");
    assert!(!error.contains("x_min"), "{error}");

    // A run does not start either.
    let time = TimeConfiguration::new(0.1, StepControl::Fixed { dt: 0.01 });
    let config = SolverConfiguration::new(time, IntegratorKind::RK4).with_calculator(Box::new(
        FDLaplacianCalculator::new(Arc::new(bar("left", 0.0)), laplacian()),
    ));
    let scenario = Scenario::multi(vec![domain(vec![temperature()], vec![hot()])]).unwrap();
    assert!(message(RK4Solver.solve(&scenario, &config)).contains("joint"));

    let closed = Neumann::constant(BoundaryRegion::Rest, 0.0);
    let covered = domain(vec![temperature()], vec![hot(), Box::new(closed)]);
    assert!(validate(covered).is_ok());
}

#[test]
fn components_left_out_are_listed() {
    let species = FieldDefinition::new(
        "species",
        PhysicalQuantity::concentration(),
        FieldRank::Components(3),
    );
    let second = oxiflow::boundary::Target::components([1]);
    let open = Outflow::new(BoundaryRegion::Rest).targeting(second);
    let error = message(validate(domain(vec![species], vec![Box::new(open)])));
    let expected = "species (components [0, 2]) on x_min, species (components [0, 2]) on joint";
    assert!(error.contains(expected), "{error}");
}

#[test]
fn a_local_field_an_undefined_one_and_a_ring_need_nothing() {
    let local = temperature().with_transport(Transport::Local);
    assert!(validate(domain(vec![local], vec![])).is_ok());
    assert!(validate(domain(vec![], vec![])).is_ok());
    let ring = UniformGrid1D::periodic(N, 0.0, 1.0).unwrap();
    let ring = Domain::new("ring", Box::new(Heat(vec![temperature()])), Box::new(ring));
    assert!(validate(ring).is_ok());
}

#[test]
fn a_scheme_does_not_close_into_a_ring_ends_that_have_conditions() {
    let run = |defined: bool, grid: UniformGrid1D| {
        let grid = Arc::new(grid);
        let scheme = Arc::new(FVUpwindFlux::new(1.0, 0.0, FluxBoundary::Periodic));
        let mut model = DiscretizedModel::new(scheme, Arc::clone(&grid), "advection");
        if defined {
            model = model.with_fields(vec![temperature()]);
        }
        let mut domain = Domain::new("pipe", Box::new(model), Box::new(grid));
        if defined {
            let open: Conditions = vec![Box::new(Outflow::new(BoundaryRegion::Rest))];
            domain = domain.with_boundary_conditions(open);
        }
        let time = TimeConfiguration::new(0.1, StepControl::Fixed { dt: 0.01 });
        let config = SolverConfiguration::new(time, IntegratorKind::RK4);
        RK4Solver.solve(&Scenario::multi(vec![domain])?, &config)
    };
    let line = || UniformGrid1D::new(N, 0.0, 1.0).unwrap();
    assert!(message(run(true, line())).contains("UniformGrid1D::periodic"));
    assert!(run(false, line()).is_ok());
    assert!(run(true, UniformGrid1D::periodic(N, 0.0, 1.0).unwrap()).is_ok());
}

// ── Interfaces ────────────────────────────────────────────────────────────────

/// Two bars in contact: the same temperature on both sides, the one that
/// makes the heat flux continuous.
struct Contact(Interface);

impl RequiresContext for Contact {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl CouplingOperator for Contact {
    fn apply(
        &self,
        states: &MultiDomainState,
        ctx: &CouplingContext,
        interface: &Interface,
    ) -> Result<MultiDomainState, OxiflowError> {
        let quantity = PhysicalQuantity::temperature();
        let sites = [ctx.source_site(), ctx.target_site()].map(|site| site.expect("placed"));
        let ids = [interface.source(), interface.target()];

        let mut inner = 0.0;
        for (site, id) in sites.iter().zip(ids) {
            let u = states.get(id, &quantity).unwrap().as_scalar_field()?;
            inner += 0.5 * u[site.neighbours()?[0].inner];
        }
        let mut next = states.clone();
        for (site, id) in sites.iter().zip(ids) {
            let u = next.get_mut(id, &quantity).unwrap().as_scalar_field_mut()?;
            u[site.nodes()[0]] = inner;
        }
        Ok(next)
    }

    fn interface(&self) -> &Interface {
        &self.0
    }
}

/// The left bar at 0, the right one at 1, in contact in the middle.
fn contact(interface: Interface) -> Scenario {
    let side = |id: &str, x_start, held| {
        Domain::new(
            id,
            Box::new(Heat(vec![temperature()])),
            Box::new(bar(id, x_start)),
        )
        .with_boundary_conditions(vec![Box::new(Dirichlet::constant(
            BoundaryRegion::Rest,
            held,
        ))])
    };
    Scenario::multi(vec![side("left", 0.0, 0.0), side("right", 1.0, 1.0)])
        .unwrap()
        .with_coupling(Box::new(Contact(interface)))
}

fn unplaced() -> Interface {
    Interface::new(DomainId::new("left"), DomainId::new("right"))
}

fn joint() -> Interface {
    unplaced().with_regions(end("joint"), bar("right", 1.0).region("joint").unwrap())
}

#[test]
fn two_bars_in_contact_reach_the_profile_of_a_single_one() {
    let scenario = contact(joint());
    scenario.validate().unwrap();
    let orchestrator = MultiDomainOrchestrator::new()
        .with_solver(DomainId::new("left"), Box::new(ForwardEulerSolver))
        .with_solver(DomainId::new("right"), Box::new(ForwardEulerSolver));
    let time = TimeConfiguration::new(20.0, StepControl::Fixed { dt: 0.01 });
    let config = OrchestratorConfig::new(time).with_calculator(Box::new(
        FDLaplacianCalculator::new(Arc::new(bar("left", 0.0)), laplacian()),
    ));
    let result = orchestrator.run(&scenario, &config).unwrap();
    let last = result.states.last().unwrap();
    for (id, x_start) in [("left", 0.0), ("right", 1.0)] {
        let u = last
            .get(&DomainId::new(id), &PhysicalQuantity::temperature())
            .unwrap()
            .as_scalar_field()
            .unwrap();
        for i in 0..N {
            // The rest of each boundary is held, the interface is not.
            let expected = 0.5 * (x_start + i as f64 / (N - 1) as f64);
            assert!((u[i] - expected).abs() < 1e-9, "{id}, node {i}: {}", u[i]);
        }
    }
}

#[test]
fn an_interface_covers_its_region_only_where_it_is_placed() {
    let bare = |interface: Option<Interface>| {
        let side = |id: &str, x_start| {
            Domain::new(
                id,
                Box::new(Heat(vec![temperature()])),
                Box::new(bar(id, x_start)),
            )
        };
        let scenario = Scenario::multi(vec![side("left", 0.0), side("right", 1.0)]).unwrap();
        message(match interface {
            Some(interface) => scenario
                .with_coupling(Box::new(Contact(interface)))
                .validate(),
            None => scenario.validate(),
        })
    };
    assert!(bare(Some(joint())).contains("for u on x_min;"));
    for error in [bare(None), bare(Some(unplaced()))] {
        assert!(error.contains("for u on x_min, u on joint;"), "{error}");
    }
}

#[test]
fn an_interface_on_a_region_the_domain_does_not_have_is_refused() {
    for region in [BoundaryRegion::Group(4), BoundaryRegion::Rest] {
        let interface = unplaced().with_regions(end("joint"), region);
        let error = message(contact(interface).validate());
        assert!(error.contains("of domain 'right'"), "{error}");
    }
}

// ── Shared unknowns ───────────────────────────────────────────────────────────

#[test]
fn a_region_held_twice_is_listed_with_the_condition_that_prevails_last() {
    let hot = |value| Box::new(Dirichlet::constant(end("x_min"), value));
    let closed = Neumann::constant(end("x_min"), 0.0);
    let conditions: Conditions = vec![hot(1.0), Box::new(closed), hot(2.0)];
    // Without a definition of its field.
    let scenario = Scenario::multi(vec![domain(vec![], conditions)]).unwrap();
    let shared = scenario.shared_unknowns(&DomainId::new("left")).unwrap();
    assert_eq!(shared.len(), 1);
    assert_eq!((shared[0].field.clone(), shared[0].component), (None, 0));
    assert_eq!(shared[0].node, 0);
    assert_eq!(shared[0].regions, [Some(end("x_min")); 2]);
    assert!(scenario.shared_unknowns(&DomainId::new("lake")).is_err());
}
