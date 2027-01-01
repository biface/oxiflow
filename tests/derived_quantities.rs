//! Derived quantities of a designated field
//! ([DA-079](https://github.com/biface/oxiflow/issues/267),
//! [#268](https://github.com/biface/oxiflow/issues/268)).

use std::sync::{Arc, Mutex};

use nalgebra::DVector;
use oxiflow::boundary::{BoundaryCondition, Neumann, Outflow, Target};
use oxiflow::context::calculators::{
    CoefficientField, FDGradientCalculator, FDLaplacianCalculator, FDScheme, TrapezoidalIntegral,
};
use oxiflow::context::{
    ComputeContext, ContextCalculator, ContextValue, ContextVariable, Derivation, Operand,
    Operator, OxiflowError, PhysicalQuantity,
};
use oxiflow::discretization::{FieldSupport, FieldSupports};
use oxiflow::mesh::{BoundaryRegion, Mesh, UniformGrid1D};
use oxiflow::model::{
    FieldDefinition, FieldRank, PhysicalModel, PointwiseField, RequiresContext, Transport,
};
use oxiflow::solver::methods::{
    BDF2Solver, DoPri45Solver, OperatorSplittingSolver, RK4Solver, SplitOperator, SplittingScheme,
};
use oxiflow::solver::orchestrator::{MultiDomainOrchestrator, OrchestratorConfig};
use oxiflow::solver::{
    Domain, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl, TimeConfiguration,
};

type Calculators = Vec<Box<dyn ContextCalculator>>;
type Conditions = Vec<Box<dyn BoundaryCondition>>;

/// Values the model read, one list per evaluation.
type Readings = Arc<Mutex<Vec<Vec<ContextValue>>>>;

/// Keeps its fields as they are, and records the variables it reads.
struct Still {
    fields: Vec<FieldDefinition>,
    /// Keys the model declares, then reads by reference.
    reads: Vec<ContextVariable>,
    readings: Readings,
}

impl RequiresContext for Still {
    fn required_variables(&self) -> Vec<ContextVariable> {
        self.reads.clone()
    }
}

impl PhysicalModel for Still {
    fn fields(&self) -> Vec<FieldDefinition> {
        self.fields.clone()
    }

    fn initial_condition(&self, field: &FieldDefinition) -> Option<PointwiseField<'_>> {
        let profile = if field.name == "bed" { bed } else { depth };
        Some(Box::new(move |x, _t, out| {
            out.fill(profile(x[0]));
            Ok(())
        }))
    }

    fn compute_physics(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let read = self.reads.iter().map(|key| ctx.external(key).cloned());
        let read = read.collect::<Result<_, _>>()?;
        self.readings.lock().unwrap().push(read);
        state.add_scaled(-1.0, state)
    }

    fn name(&self) -> &str {
        "still"
    }
}

fn bed(x: f64) -> f64 {
    x * x
}

fn depth(x: f64) -> f64 {
    1.0 + 3.0 * x - x * x
}

fn grid(nodes: usize) -> Arc<UniformGrid1D> {
    Arc::new(UniformGrid1D::new(nodes, 0.0, 1.0).unwrap())
}

fn end(name: &str) -> BoundaryRegion {
    grid(2).region(name).unwrap()
}

fn field(name: &'static str, rank: FieldRank) -> FieldDefinition {
    let quantity = match name {
        "velocity" => PhysicalQuantity::velocity(),
        "species" => PhysicalQuantity::concentration(),
        "depth" => PhysicalQuantity::pressure(),
        _ => PhysicalQuantity::temperature(),
    };
    FieldDefinition::new(name, quantity, rank)
}

fn gradient(nodes: usize) -> FDGradientCalculator {
    FDGradientCalculator::new(grid(nodes), 0, None, FDScheme::Central)
}

/// Outward derivative of a profile imposed at the two ends of its field.
fn slopes(field: Option<&'static str>, lower: f64, upper: f64) -> Conditions {
    [("x_min", lower), ("x_max", upper)]
        .into_iter()
        .map(|(name, slope)| {
            let target = field.map_or_else(Target::default, Target::field);
            Box::new(Neumann::constant(end(name), slope).targeting(target)) as _
        })
        .collect()
}

fn time() -> TimeConfiguration {
    TimeConfiguration::new(0.1, StepControl::Fixed { dt: 0.1 })
}

fn solve(
    solver: &dyn Solver,
    kind: IntegratorKind,
    domain: Domain,
    calculators: Calculators,
) -> Result<(), OxiflowError> {
    let config = calculators
        .into_iter()
        .fold(SolverConfiguration::new(time(), kind), |config, calc| {
            config.with_calculator(calc)
        });
    solver
        .solve(&Scenario::multi(vec![domain])?, &config)
        .map(drop)
}

fn still(fields: Vec<FieldDefinition>, reads: Vec<ContextVariable>) -> (Still, Readings) {
    let readings = Readings::default();
    let model = Still {
        fields,
        reads,
        readings: Arc::clone(&readings),
    };
    (model, readings)
}

// ── Two fields of one state ──────────────────────────────────────────────────

/// A channel whose depth is on a finer grid than its bed, each with the
/// slopes of its own profile at the ends.
fn channel(reads: Vec<ContextVariable>) -> (Domain, Readings) {
    let scalars = ["bed", "depth"].map(|name| field(name, FieldRank::Scalar));
    let (model, readings) = still(scalars.to_vec(), reads);
    let mut conditions = slopes(Some("bed"), 0.0, 2.0);
    conditions.extend(slopes(Some("depth"), -3.0, 1.0));
    let domain = Domain::new("channel", Box::new(model), Box::new(grid(11)))
        .with_field_support("depth", FieldSupport::Mesh(grid(21)))
        .with_boundary_conditions(conditions);
    (domain, readings)
}

fn assert_profile(value: &ContextValue, nodes: usize, exact: impl Fn(f64) -> f64) {
    let value = value.as_scalar_field().unwrap();
    assert_eq!(value.len(), nodes);
    for (i, got) in value.iter().enumerate() {
        let x = i as f64 / (nodes - 1) as f64;
        assert!((got - exact(x)).abs() < 1e-11, "x = {x}: {got}");
    }
}

#[test]
fn each_field_is_differentiated_on_its_support_with_its_conditions() {
    let mass = ContextVariable::External {
        name: "mass".into(),
    };
    let roughness = ContextVariable::Coefficient {
        name: "roughness".into(),
    };
    let reads = vec![
        ContextVariable::partial_of("bed", 0),
        ContextVariable::partial_of("depth", 0),
        ContextVariable::laplacian_of("depth"),
        mass.clone(),
        roughness,
    ];
    let calculators = || -> Calculators {
        vec![
            Box::new(gradient(11).with_field("bed")),
            Box::new(gradient(21).with_field("depth")),
            Box::new(FDLaplacianCalculator::new(
                grid(21),
                ContextVariable::laplacian_of("depth"),
            )),
            Box::new(TrapezoidalIntegral::new(grid(21), mass.clone()).with_field("depth")),
            Box::new(CoefficientField::of_x(grid(11), "roughness", |x| x[0]).unwrap()),
        ]
    };
    let implicit = BDF2Solver::new();
    let solvers: [(&dyn Solver, _); 2] = [
        (&RK4Solver, IntegratorKind::RK4),
        (&implicit, IntegratorKind::BDF2),
    ];
    for (solver, kind) in solvers {
        let (domain, readings) = channel(reads.clone());
        solve(solver, kind, domain, calculators()).unwrap();
        let readings = readings.lock().unwrap();
        // A quadratic profile is differentiated exactly, including at the
        // ends with the slope of its own condition.
        let [slope, depth_slope, laplacian, mass, roughness] = readings[0].as_slice() else {
            unreachable!()
        };
        assert_profile(slope, 11, |x| 2.0 * x);
        assert_profile(depth_slope, 21, |x| 3.0 - 2.0 * x);
        assert_profile(laplacian, 21, |_| -2.0);
        assert_profile(roughness, 11, |x| x);
        // The trapezoidal rule on a quadratic: h²/12·(f'(1) − f'(0)) more.
        let exact = 1.0 + 1.5 - 1.0 / 3.0 - 2.0 * 0.05_f64.powi(2) / 12.0;
        assert!((mass.as_scalar().unwrap() - exact).abs() < 1e-12);
    }
}

#[test]
fn a_calculator_on_the_mesh_of_another_field_is_refused() {
    let depth = ContextVariable::partial_of("depth", 0);
    let mass = ContextVariable::External {
        name: "mass".into(),
    };
    let integral = |nodes, name: &'static str| {
        Box::new(TrapezoidalIntegral::new(grid(nodes), mass.clone()).with_field(name))
    };
    let calculators: [(_, Box<dyn ContextCalculator>); 3] = [
        (depth, Box::new(gradient(11).with_field("depth"))),
        (mass.clone(), integral(11, "depth")),
        (mass.clone(), integral(21, "bed")),
    ];
    for (variable, calculator) in calculators {
        let (domain, readings) = channel(vec![variable.clone()]);
        let error = solve(&RK4Solver, IntegratorKind::RK4, domain, vec![calculator]);
        let error = error.unwrap_err().to_string();
        assert!(
            error.contains("domain 'channel'") && error.contains(&variable.to_string()),
            "{error}"
        );
        assert!(readings.lock().unwrap().is_empty());
    }
}

#[test]
fn a_calculator_that_does_not_name_its_field_among_several_is_refused() {
    let mass = ContextVariable::External {
        name: "mass".into(),
    };
    let calculators: [(_, Box<dyn ContextCalculator>, _); 2] = [
        (
            ContextVariable::partial_of("bed", 0),
            Box::new(gradient(11)),
            "Partial(axis=0, of=bed)",
        ),
        (
            mass.clone(),
            Box::new(TrapezoidalIntegral::new(grid(21), mass)),
            "several fields",
        ),
    ];
    for (variable, calculator, reason) in calculators {
        let (domain, readings) = channel(vec![variable]);
        let error = solve(&RK4Solver, IntegratorKind::RK4, domain, vec![calculator]);
        let error = error.unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
        assert!(readings.lock().unwrap().is_empty());
    }
}

#[test]
fn the_only_field_is_on_the_support_it_is_given() {
    let mass = || ContextVariable::External {
        name: "mass".into(),
    };
    let supports = FieldSupports::new(grid(11)).with("bed", FieldSupport::Mesh(grid(21)));
    for (nodes, suits) in [(21, true), (11, false)] {
        let calculators: Calculators = vec![
            Box::new(gradient(nodes)),
            Box::new(TrapezoidalIntegral::new(grid(nodes), mass())),
        ];
        for calculator in calculators {
            let checked = calculator.check_supports(&supports);
            assert_eq!(checked.is_ok(), suits, "{calculator:?}");
        }
    }
}

// ── The only field, named or not ─────────────────────────────────────────────

fn bar(id: &'static str, reads: ContextVariable) -> (Domain, Readings) {
    let (model, readings) = still(vec![field("bed", FieldRank::Scalar)], vec![reads]);
    let domain = Domain::new(id, Box::new(model), Box::new(grid(11)))
        .with_boundary_conditions(slopes(None, 0.0, 2.0));
    (domain, readings)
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

#[test]
fn the_only_field_named_or_not_is_the_same_quantity() {
    let named = || ContextVariable::partial_of("bed", 0);
    let unnamed = || ContextVariable::partial(0);
    for read in [named, unnamed] {
        for name in [None, Some("bed")] {
            let calculator = || match name {
                Some(name) => gradient(11).with_field(name),
                None => gradient(11),
            };
            let (domain, readings) = bar("bar", read());
            let calculators: Calculators = vec![Box::new(calculator())];
            solve(&RK4Solver, IntegratorKind::RK4, domain, calculators).unwrap();
            assert_profile(&readings.lock().unwrap()[0][0], 11, |x| 2.0 * x);

            // In an orchestrated run, the calculator of a domain replaces the
            // shared one however each of them writes the quantity.
            let shared = if name.is_some() { unnamed() } else { named() };
            let (domain, readings) = bar("bar", read());
            let config = OrchestratorConfig::new(time())
                .with_calculator(Box::new(Unusable(shared)))
                .with_domain_calculator("bar", Box::new(calculator()));
            MultiDomainOrchestrator::new()
                .with_domain(
                    "bar".into(),
                    Box::new(RK4Solver),
                    PhysicalQuantity::temperature(),
                )
                .run(&Scenario::multi(vec![domain]).unwrap(), &config)
                .unwrap();
            assert_profile(&readings.lock().unwrap()[0][0], 11, |x| 2.0 * x);
        }
    }
}

#[test]
fn every_driver_takes_the_only_field_named_or_not() {
    // The adaptive one.
    let adaptive = StepControl::Adaptive {
        dt_init: 0.1,
        dt_min: 1e-6,
        dt_max: 0.1,
        rtol: 1e-6,
        atol: 1e-6,
    };
    let (domain, readings) = bar("bar", ContextVariable::partial_of("bed", 0));
    let config = SolverConfiguration::new(
        TimeConfiguration::new(0.1, adaptive),
        IntegratorKind::DoPri45,
    )
    .with_calculator(Box::new(gradient(11)));
    let scenario = Scenario::multi(vec![domain]).unwrap();
    DoPri45Solver.solve(&scenario, &config).unwrap();
    assert_profile(&readings.lock().unwrap()[0][0], 11, |x| 2.0 * x);

    // The one that splits the model.
    let variable = || ContextVariable::partial(0);
    let parts = ["one", "two"].map(|id| bar(id, variable()));
    let readings = parts.each_ref().map(|(_, readings)| Arc::clone(readings));
    let operators = parts.map(|(domain, _)| SplitOperator {
        domain,
        solver: Box::new(RK4Solver),
    });
    let splitting =
        OperatorSplittingSolver::new(operators.into(), SplittingScheme::Strang).unwrap();
    let calculators: Calculators = vec![Box::new(gradient(11).with_field("bed"))];
    let whole = bar("bar", variable()).0;
    solve(&splitting, IntegratorKind::Imex, whole, calculators).unwrap();
    for readings in readings {
        assert_profile(&readings.lock().unwrap()[0][0], 11, |x| 2.0 * x);
    }
}

/// Provides twice the slope it reads.
#[derive(Debug)]
struct Doubled {
    slope: ContextVariable,
}

const DOUBLED: &str = "doubled";

impl RequiresContext for Doubled {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
    fn depends_on(&self) -> Vec<ContextVariable> {
        vec![self.slope.clone()]
    }
    // Before the slope, if only priorities counted.
    fn priority(&self) -> u32 {
        0
    }
}

impl ContextCalculator for Doubled {
    fn provides(&self) -> ContextVariable {
        ContextVariable::External {
            name: DOUBLED.into(),
        }
    }
    fn compute(
        &self,
        _state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let slope = ctx.external(&self.slope)?.as_scalar_field()?;
        Ok(ContextValue::ScalarField(slope * 2.0))
    }
}

#[test]
fn a_calculator_can_depend_on_a_quantity_written_otherwise() {
    let slopes = [
        ContextVariable::partial(0),
        ContextVariable::partial_of("bed", 0),
    ];
    for (slope, named) in slopes.into_iter().zip([true, false]) {
        let provider = if named {
            gradient(11).with_field("bed")
        } else {
            gradient(11)
        };
        let doubled = Doubled { slope };
        let (domain, readings) = bar("bar", doubled.provides());
        let calculators: Calculators = vec![Box::new(doubled), Box::new(provider)];
        solve(&RK4Solver, IntegratorKind::RK4, domain, calculators).unwrap();
        assert_profile(&readings.lock().unwrap()[0][0], 11, |x| 4.0 * x);
    }
}

// ── What is refused before the first step ────────────────────────────────────

/// A mixture carried by a flow, over a bed.
fn mixture(reads: ContextVariable) -> (Domain, Readings) {
    let fields = vec![
        field("bed", FieldRank::Scalar).with_transport(Transport::Local),
        field("velocity", FieldRank::Vector),
        field("species", FieldRank::Components(2)),
    ];
    let (model, readings) = still(fields, vec![reads]);
    let open = |name| {
        let open = Outflow::new(BoundaryRegion::Rest).targeting(Target::field(name));
        Box::new(open) as Box<dyn BoundaryCondition>
    };
    let domain = Domain::new("river", Box::new(model), Box::new(grid(11)))
        .with_boundary_conditions(vec![open("velocity"), open("species")]);
    (domain, readings)
}

#[test]
fn a_quantity_that_does_not_exist_is_refused_before_the_first_step() {
    let of = |operator, of: Operand| ContextVariable::from(Derivation::new(operator, of));
    let implicit = BDF2Solver::new();
    for (variable, reason) in [
        (of(Operator::Divergence, "bed".into()), "a scalar"),
        (of(Operator::Divergence, "species".into()), "a mixture"),
        (of(Operator::Curl, "velocity".into()), "no curl in 1D"),
        (ContextVariable::partial_of("stage", 0), "no field 'stage'"),
        (ContextVariable::partial(0), "is not named"),
        (ContextVariable::partial_of("bed", 1), "axis 1"),
        (
            ContextVariable::partial_of(Operand::component_of("species", 2), 0),
            "component 2",
        ),
    ] {
        // Registered or not, no calculator can provide it.
        for provided in [false, true] {
            let solvers: [(&dyn Solver, _); 2] = [
                (&RK4Solver, IntegratorKind::RK4),
                (&implicit, IntegratorKind::BDF2),
            ];
            for (solver, kind) in solvers {
                let (domain, readings) = mixture(variable.clone());
                let calculators: Calculators = match provided {
                    true => vec![Box::new(Unusable(variable.clone()))],
                    false => vec![],
                };
                let error = solve(solver, kind, domain, calculators).unwrap_err();
                assert!(matches!(error, OxiflowError::InvalidDomain(_)));
                let error = error.to_string();
                for part in ["domain 'river'", reason, &variable.to_string()] {
                    assert!(error.contains(part), "{error}");
                }
                assert!(readings.lock().unwrap().is_empty());
            }
        }
        let scenario = Scenario::multi(vec![mixture(variable).0]).unwrap();
        assert!(scenario.validate().is_err());
    }
}

#[test]
fn a_calculator_that_reads_a_quantity_that_does_not_exist_is_refused() {
    let doubled = Doubled {
        slope: ContextVariable::partial_of("stage", 0),
    };
    let (domain, readings) = mixture(doubled.provides());
    let slope = Unusable(doubled.slope.clone());
    let calculators: Calculators = vec![Box::new(doubled), Box::new(slope)];
    let error = solve(&RK4Solver, IntegratorKind::RK4, domain, calculators);
    let error = error.unwrap_err().to_string();
    assert!(error.contains("no field 'stage'"), "{error}");
    assert!(readings.lock().unwrap().is_empty());
}

/// Divergence of the velocity in 1D, given by the user.
#[derive(Debug)]
struct Dilatation;

impl RequiresContext for Dilatation {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl ContextCalculator for Dilatation {
    fn provides(&self) -> ContextVariable {
        Derivation::new(Operator::Divergence, "velocity").into()
    }
    fn compute(
        &self,
        state: &ContextValue,
        _ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let velocity = state.as_fields()?[1].as_vector_field()?;
        Ok(ContextValue::ScalarField(DVector::zeros(velocity.nrows())))
    }
}

#[test]
fn an_operator_the_crate_does_not_compute_needs_a_calculator_of_the_user() {
    let run = |calculators| {
        let (domain, _) = mixture(Dilatation.provides());
        solve(&RK4Solver, IntegratorKind::RK4, domain, calculators)
    };
    let error = run(vec![]).unwrap_err();
    assert!(matches!(error, OxiflowError::MissingCalculator(_)));
    let error = error.to_string();
    for part in ["Divergence(of=velocity)", "no built-in calculator"] {
        assert!(error.contains(part), "{error}");
    }
    run(vec![Box::new(Dilatation)]).unwrap();
}

#[test]
fn a_laplacian_calculator_reads_the_field_of_the_key_it_is_given() {
    let laplacian = |variable| FDLaplacianCalculator::new(grid(11), variable);
    let key = ContextVariable::laplacian_of(Operand::component_of("species", 1));
    assert_eq!(laplacian(key.clone()).provides(), key);
    let built = laplacian(ContextVariable::laplacian())
        .with_field("species")
        .with_component(1);
    assert_eq!(built.provides(), key);

    // A key that is not a Laplacian is refused, not computed as one.
    let slope = laplacian(ContextVariable::partial(0));
    let state = ContextValue::ScalarField(DVector::zeros(11));
    let error = slope.compute(&state, &ComputeContext::new(0.0, 0.1));
    assert!(error.unwrap_err().to_string().contains("Partial(axis=0"));
}
