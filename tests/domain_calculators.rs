//! Each domain of an orchestrated run reads the calculators of its own mesh
//! ([#210](https://github.com/biface/oxiflow/issues/210)).

use std::sync::{Arc, Mutex};

use nalgebra::DVector;
use oxiflow::boundary::Dirichlet;
use oxiflow::context::calculators::{
    CoefficientField, FDGradientCalculator, FDLaplacianCalculator, FDScheme, TrapezoidalIntegral,
};
use oxiflow::context::{
    ComputeContext, ContextCalculator, ContextValue, ContextVariable, MultiDomainState,
    OxiflowError, PhysicalQuantity,
};
use oxiflow::coupling::{CouplingContext, CouplingOperator, Interface};
use oxiflow::discretization::{Discretization, FieldSupport, FieldSupports};
use oxiflow::mesh::{Mesh, UniformGrid1D};
use oxiflow::model::{PhysicalModel, RequiresContext};
use oxiflow::solver::methods::{BDF2Solver, RK4Solver, SteppableSolver};
use oxiflow::solver::orchestrator::{
    MultiDomainOrchestrator, MultiDomainSimulationResult, OrchestratorConfig,
};
use oxiflow::solver::{
    Domain, DomainId, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl,
    TimeConfiguration,
};

fn external(name: &'static str) -> ContextVariable {
    ContextVariable::External { name: name.into() }
}

fn laplacian() -> ContextVariable {
    external("laplacian")
}

fn gradient() -> ContextVariable {
    ContextVariable::SpatialGradient {
        dimension: 0,
        component: None,
    }
}

/// `du/dt = d²u/dx²`, from `u = 0`.
struct Heat;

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
        Ok(ctx.external(laplacian())?.clone())
    }
    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        ContextValue::ScalarField(DVector::zeros(mesh.n_dof()))
    }
    fn name(&self) -> &str {
        "heat"
    }
}

/// A bar of length 1 from `start`, its ends named `left` and `right`.
#[derive(Clone, Copy)]
struct Bar {
    id: &'static str,
    nodes: usize,
    start: f64,
    /// Values held at the ends; `None` leaves the end free.
    held: [Option<f64>; 2],
}

const COARSE: Bar = Bar {
    id: "coarse",
    nodes: 6,
    start: 0.0,
    held: [Some(0.0), None],
};
const FINE: Bar = Bar {
    id: "fine",
    nodes: 16,
    start: 1.0,
    held: [None, Some(1.0)],
};

impl Bar {
    fn grid(&self) -> UniformGrid1D {
        UniformGrid1D::new(self.nodes, self.start, self.start + 1.0).unwrap()
    }

    fn domain(&self) -> Domain {
        let grid = self.grid();
        let ends = ["x_min", "x_max"].map(|name| grid.region(name).unwrap());
        let conditions = ends.into_iter().zip(self.held).filter_map(|(end, held)| {
            held.map(|value| Box::new(Dirichlet::constant(end, value)) as _)
        });
        let conditions = conditions.collect();
        Domain::new(self.id, Box::new(Heat), Box::new(grid)).with_boundary_conditions(conditions)
    }

    fn laplacian(&self) -> Box<dyn ContextCalculator> {
        Box::new(FDLaplacianCalculator::new(
            Arc::new(self.grid()),
            laplacian(),
        ))
    }

    fn gradient(&self) -> Box<dyn ContextCalculator> {
        let grid = Arc::new(self.grid());
        Box::new(FDGradientCalculator::new(grid, 0, None, FDScheme::Forward))
    }
}

/// Provides `variable`, and fails if it runs.
#[derive(Debug)]
struct Unusable(ContextVariable);

impl RequiresContext for Unusable {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl ContextCalculator for Unusable {
    fn provides(&self) -> ContextVariable {
        self.0.clone()
    }
    fn compute(
        &self,
        _state: &ContextValue,
        _ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        Err(OxiflowError::ExternalData("this calculator ran".into()))
    }
}

fn time(t_end: f64) -> TimeConfiguration {
    TimeConfiguration::new(t_end, StepControl::Fixed { dt: 0.001 })
}

fn bars() -> Scenario {
    Scenario::multi(vec![COARSE.domain(), FINE.domain()]).unwrap()
}

fn own_laplacians(t_end: f64) -> OrchestratorConfig {
    OrchestratorConfig::new(time(t_end))
        .with_domain_calculator(COARSE.id, COARSE.laplacian())
        .with_domain_calculator(FINE.id, FINE.laplacian())
}

fn run(
    scenario: &Scenario,
    config: &OrchestratorConfig,
) -> Result<MultiDomainSimulationResult, OxiflowError> {
    let solvers: [Box<dyn SteppableSolver>; 2] = [Box::new(RK4Solver), Box::new(BDF2Solver::new())];
    [COARSE, FINE]
        .iter()
        .zip(solvers)
        .fold(MultiDomainOrchestrator::new(), |all, (bar, solver)| {
            all.with_domain(bar.id.into(), solver, PhysicalQuantity::temperature())
        })
        .run(scenario, config)
}

fn field<'a>(states: &'a MultiDomainState, bar: &Bar) -> &'a ContextValue {
    states
        .get(&bar.id.into(), &PhysicalQuantity::temperature())
        .unwrap()
}

#[test]
fn each_domain_gets_the_result_of_a_run_of_its_own_bit_for_bit() {
    let together = run(&bars(), &own_laplacians(0.1)).unwrap();
    let alone: [(Bar, &dyn Solver, _); 2] = [
        (COARSE, &RK4Solver, IntegratorKind::RK4),
        (FINE, &BDF2Solver::new(), IntegratorKind::BDF2),
    ];
    for (bar, solver, kind) in alone {
        let scenario = Scenario::multi(vec![bar.domain()]).unwrap();
        let config = SolverConfiguration::new(time(0.1), kind).with_calculator(bar.laplacian());
        let result = solver.solve(&scenario, &config).unwrap();
        assert_eq!(result.states.len(), together.states.len());
        for (expected, states) in result.states.iter().zip(&together.states) {
            assert_eq!(field(states, &bar), expected, "{}", bar.id);
        }
    }
}

#[test]
fn a_calculator_of_a_domain_replaces_the_shared_one_there_only() {
    let expected = run(&bars(), &own_laplacians(0.01)).unwrap();
    // The coarse laplacian is shared; the fine bar has its own. Nothing
    // reads the gradient, which would fail.
    let config = OrchestratorConfig::new(time(0.01))
        .with_calculator(COARSE.laplacian())
        .with_calculator(Box::new(Unusable(gradient())))
        .with_domain_calculator(FINE.id, FINE.laplacian());
    let result = run(&bars(), &config).unwrap();
    for bar in [COARSE, FINE] {
        let [result, expected] =
            [&result, &expected].map(|r| field(r.states.last().unwrap(), &bar));
        assert_eq!(result, expected, "{}", bar.id);
    }
    // Where no domain has its own, the shared one runs.
    let shared =
        OrchestratorConfig::new(time(0.01)).with_calculator(Box::new(Unusable(laplacian())));
    let error = run(&bars(), &shared).unwrap_err().to_string();
    assert!(error.contains("this calculator ran"), "{error}");
}

#[test]
fn a_requirement_nothing_provides_is_reported_with_its_domain() {
    let config =
        OrchestratorConfig::new(time(0.01)).with_domain_calculator(COARSE.id, COARSE.laplacian());
    let error = run(&bars(), &config).unwrap_err();
    assert!(matches!(error, OxiflowError::InvalidDomain(_)));
    let error = error.to_string();
    assert!(
        error.contains("domain 'fine'") && error.contains("External(laplacian)"),
        "{error}"
    );
}

#[test]
fn a_calculator_for_a_domain_the_scenario_does_not_hold_is_refused() {
    let config = own_laplacians(0.01).with_domain_calculator("lake", FINE.laplacian());
    let error = run(&bars(), &config).unwrap_err().to_string();
    assert!(error.contains("domain 'lake'"), "{error}");
}

/// Two bars in contact: gives the node they share the value for which the
/// slopes of the two sides are equal, and records these slopes.
struct Contact {
    interface: Interface,
    slopes: Arc<Mutex<Vec<[f64; 2]>>>,
}

impl RequiresContext for Contact {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![gradient()]
    }
}

impl CouplingOperator for Contact {
    fn apply(
        &self,
        states: &MultiDomainState,
        ctx: &CouplingContext,
        _interface: &Interface,
    ) -> Result<MultiDomainState, OxiflowError> {
        // One-sided at the last node, forward at the first one.
        let last = COARSE.nodes - 1;
        let slopes = [
            ctx.source().gradient(0)?[last],
            ctx.target().gradient(0)?[0],
        ];
        self.slopes.lock().unwrap().push(slopes);

        let [coarse, fine] =
            [COARSE, FINE].map(|bar| field(states, &bar).as_scalar_field().unwrap().clone());
        let [wide, narrow] = [COARSE, FINE].map(|bar| bar.grid().characteristic_length());
        let shared = (coarse[last - 1] * narrow + fine[1] * wide) / (wide + narrow);

        let mut next = states.clone();
        for (bar, mut u, node) in [(COARSE, coarse, last), (FINE, fine, 0)] {
            u[node] = shared;
            let quantity = PhysicalQuantity::temperature();
            next.set(bar.id.into(), quantity, ContextValue::ScalarField(u));
        }
        Ok(next)
    }

    fn interface(&self) -> &Interface {
        &self.interface
    }
}

fn contact() -> (Scenario, Arc<Mutex<Vec<[f64; 2]>>>) {
    let slopes = Arc::<Mutex<Vec<_>>>::default();
    let coupling = Contact {
        interface: Interface::new(DomainId::new(COARSE.id), DomainId::new(FINE.id)),
        slopes: Arc::clone(&slopes),
    };
    (bars().with_coupling(Box::new(coupling)), slopes)
}

#[test]
fn bars_of_different_spacings_in_contact_reach_the_profile_of_a_single_one() {
    let (scenario, slopes) = contact();
    let config = own_laplacians(10.0)
        .with_domain_calculator(COARSE.id, COARSE.gradient())
        .with_domain_calculator(FINE.id, FINE.gradient());
    let result = run(&scenario, &config).unwrap();
    for bar in [COARSE, FINE] {
        let u = field(result.states.last().unwrap(), &bar);
        for (i, u) in u.as_scalar_field().unwrap().iter().enumerate() {
            let expected = 0.5 * bar.grid().coordinates(i)[0];
            assert!((u - expected).abs() < 1e-9, "{}, node {i}: {u}", bar.id);
        }
    }
    // Each side of the coupling reads the gradient of its own grid.
    let slopes = slopes.lock().unwrap();
    for slope in slopes.last().unwrap() {
        assert!((slope - 0.5).abs() < 1e-9, "{slope}");
    }
}

#[test]
fn what_a_coupling_requires_is_provided_on_both_sides() {
    let config = own_laplacians(0.01).with_domain_calculator(COARSE.id, COARSE.gradient());
    let error = run(&contact().0, &config).unwrap_err().to_string();
    assert!(
        error.contains("domain 'fine'") && error.contains("SpatialGradient"),
        "{error}"
    );
}

// ── A calculator built on another mesh ───────────────────────────────────────

#[test]
fn a_shared_calculator_is_refused_on_a_domain_of_another_spacing() {
    // Without the check, the laplacian of the fine bar would be nine times
    // too small.
    let config = OrchestratorConfig::new(time(0.01)).with_calculator(COARSE.laplacian());
    let error = run(&bars(), &config).unwrap_err().to_string();
    for part in ["domain 'fine'", "External(laplacian)", "spacing 0.2"] {
        assert!(error.contains(part), "{error}");
    }
}

#[test]
fn a_calculator_only_a_coupling_reads_is_checked_as_well() {
    let config = own_laplacians(0.01).with_calculator(COARSE.gradient());
    let error = run(&contact().0, &config).unwrap_err().to_string();
    assert!(
        error.contains("domain 'fine'") && error.contains("SpatialGradient"),
        "{error}"
    );
}

#[test]
fn a_run_of_a_single_domain_checks_its_calculators() {
    let scenario = Scenario::multi(vec![FINE.domain()]).unwrap();
    let config = SolverConfiguration::new(time(0.01), IntegratorKind::RK4)
        .with_calculator(COARSE.laplacian());
    let error = RK4Solver.solve(&scenario, &config).unwrap_err().to_string();
    assert!(error.contains("domain 'fine'"), "{error}");
}

#[test]
fn each_calculator_checks_what_it_reads_of_its_mesh() {
    let grid = |n, start: f64, end| -> Arc<dyn Mesh> {
        Arc::new(UniformGrid1D::new(n, start, end).unwrap())
    };
    let ring: Arc<dyn Mesh> = Arc::new(UniformGrid1D::periodic(5, 0.0, 1.25).unwrap());
    let own = || grid(5, 0.0, 1.0);
    let suits = |calculator: &dyn ContextCalculator, mesh: &Arc<dyn Mesh>| {
        let supports = FieldSupports::new(Arc::clone(mesh));
        calculator.check_supports(&supports).is_ok()
    };
    let laplacian = FDLaplacianCalculator::new(own(), laplacian());
    let integral = TrapezoidalIntegral::new(own(), external("mass"));
    let coefficient = CoefficientField::of_x(own(), "porosity", |x| x[0]).unwrap();

    // The mesh, then whether the laplacian, the integral and the coefficient
    // suit it: spacing, intervals, positions.
    for (mesh, expected) in [
        (own(), [true, true, true]),
        (grid(5, 3.0, 4.0), [true, true, false]),
        (grid(9, 0.0, 2.0), [true, false, false]),
        (grid(5, 0.0, 2.0), [false, false, false]),
        (ring, [false, false, true]),
    ] {
        let calculators: [&dyn ContextCalculator; 3] = [&laplacian, &integral, &coefficient];
        let got = calculators.map(|calculator| suits(calculator, &mesh));
        assert_eq!(got, expected, "{} nodes", mesh.n_dof());
    }

    // The mesh of a field is one of the domain; a support that is not a mesh
    // cannot be compared.
    let staggered = FieldSupports::new(grid(9, 0.0, 9.0));
    let on_its_field = staggered.clone().with("u", FieldSupport::Mesh(own()));
    let general = staggered
        .clone()
        .with("u", FieldSupport::General(own_unknowns()));
    assert!(coefficient.check_supports(&staggered).is_err());
    assert!(coefficient.check_supports(&on_its_field).is_ok());
    assert!(coefficient.check_supports(&general).is_ok());
}

/// Five unknowns without a position.
fn own_unknowns() -> Arc<dyn Discretization> {
    struct Modes;
    impl Discretization for Modes {
        fn n_dof(&self) -> usize {
            5
        }
        fn spatial_dimension(&self) -> usize {
            1
        }
    }
    Arc::new(Modes)
}
