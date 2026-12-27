//! Conditions on one field among several, or on some of its components
//! ([DA-075](https://github.com/biface/oxiflow/issues/234),
//! [#239](https://github.com/biface/oxiflow/issues/239)).

use std::sync::Arc;

use nalgebra::{DMatrix, DVector};
use oxiflow::boundary::{
    BoundaryCondition, BoundaryData, Components, DanckwertsOutlet, Dirichlet, Neumann, Outflow,
    Robin, Target,
};
use oxiflow::context::calculators::FDLaplacianCalculator;
use oxiflow::context::{
    ComputeContext, ContextValue, ContextVariable, OxiflowError, PhysicalQuantity,
};
use oxiflow::discretization::FieldSupport;
use oxiflow::mesh::{BoundaryRegion, Mesh, UniformGrid1D};
use oxiflow::model::{
    FieldDefinition, FieldRank, PhysicalModel, PointwiseField, RequiresContext, Transport,
};
use oxiflow::solver::methods::{BackwardEulerSolver, RK4Solver};
use oxiflow::solver::{
    Domain, IntegratorKind, Scenario, Solver, SolverConfiguration, StepControl, TimeConfiguration,
};

type Conditions = Vec<Box<dyn BoundaryCondition>>;

const N: usize = 11;
const DIFFUSION: [f64; 2] = [0.8, 0.3];

fn grid() -> Arc<UniformGrid1D> {
    Arc::new(UniformGrid1D::new(N, 0.0, 1.0).unwrap())
}

fn end(name: &str) -> BoundaryRegion {
    grid().region(name).unwrap()
}

fn message<T>(result: Result<T, OxiflowError>) -> String {
    match result {
        Ok(_) => panic!("accepted"),
        Err(error) => error.to_string(),
    }
}

fn initial(species: usize, x: f64) -> f64 {
    [1.0 + x * (1.0 - x), (3.0 * x).sin()][species]
}

// ── Two species in one VectorField ────────────────────────────────────────────

fn laplacian(species: usize) -> ContextVariable {
    ContextVariable::External {
        name: ["laplacian_0", "laplacian_1"][species].into(),
    }
}

/// Diffusion of some of the two species, one column each; a `ScalarField`
/// for a single one.
struct Diffusion(Vec<usize>);

impl RequiresContext for Diffusion {
    fn required_variables(&self) -> Vec<ContextVariable> {
        self.0.iter().map(|&species| laplacian(species)).collect()
    }
}

impl PhysicalModel for Diffusion {
    fn compute_physics(
        &self,
        _state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let mut columns = Vec::new();
        for &species in &self.0 {
            let laplacian = ctx.external(laplacian(species))?.as_scalar_field()?;
            columns.push(DIFFUSION[species] * laplacian);
        }
        Ok(match columns.len() {
            1 => ContextValue::ScalarField(columns.remove(0)),
            _ => ContextValue::VectorField(DMatrix::from_columns(&columns)),
        })
    }

    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        let column = |&species: &usize| {
            DVector::from_iterator(
                mesh.n_dof(),
                (0..mesh.n_dof()).map(|i| initial(species, mesh.coordinates(i)[0])),
            )
        };
        let mut columns: Vec<_> = self.0.iter().map(column).collect();
        match columns.len() {
            1 => ContextValue::ScalarField(columns.remove(0)),
            _ => ContextValue::VectorField(DMatrix::from_columns(&columns)),
        }
    }

    fn name(&self) -> &str {
        "diffusion"
    }
}

fn diffuse(species: &[usize], conditions: Conditions) -> Result<ContextValue, OxiflowError> {
    let time = TimeConfiguration::new(0.05, StepControl::Fixed { dt: 1e-3 });
    let mut config = SolverConfiguration::new(time, IntegratorKind::RK4);
    for &s in species {
        let mut calculator = FDLaplacianCalculator::new(grid(), laplacian(s));
        if species.len() > 1 {
            calculator = calculator.with_component(s);
        }
        config = config.with_calculator(Box::new(calculator));
    }
    let domain = Domain::new(
        "bar",
        Box::new(Diffusion(species.to_vec())),
        Box::new(grid()),
    )
    .with_boundary_conditions(conditions);
    let result = RK4Solver.solve(&Scenario::multi(vec![domain])?, &config)?;
    Ok(result.states.last().unwrap().clone())
}

#[test]
fn each_species_follows_its_own_conditions() {
    let feed = || Dirichlet::of_t(end("x_min"), |t| 1.0 + t);
    let loss = || Robin::constant(end("x_max"), 2.0, 1.0, 0.5);
    let closed = || Neumann::constant(BoundaryRegion::Rest, 0.0);

    // Species 0 is fed and loses mass; species 1, not named, stays inside.
    let both = diffuse(
        &[0, 1],
        vec![
            Box::new(closed()),
            Box::new(feed().targeting(Target::components([0]))),
            Box::new(loss().targeting(Target::components([0]))),
        ],
    )
    .unwrap();
    let both = both.as_vector_field().unwrap();

    let alone = [
        diffuse(&[0], vec![Box::new(feed()), Box::new(loss())]).unwrap(),
        diffuse(&[1], vec![Box::new(closed())]).unwrap(),
    ];
    for (species, alone) in alone.iter().enumerate() {
        let alone = alone.as_scalar_field().unwrap();
        assert_eq!(both.column(species), alone.column(0), "species {species}");
    }
}

#[test]
fn a_condition_without_a_target_is_about_every_component() {
    let held: Conditions = vec![Box::new(Dirichlet::constant(BoundaryRegion::Rest, 0.25))];
    let state = diffuse(&[0, 1], held).unwrap();
    let state = state.as_vector_field().unwrap();
    for species in 0..2 {
        assert_eq!((state[(0, species)], state[(N - 1, species)]), (0.25, 0.25));
    }
}

#[test]
fn a_component_the_state_does_not_have_is_refused() {
    let third = Dirichlet::constant(end("x_min"), 1.0).targeting(Target::components([2]));
    let error = message(diffuse(&[0, 1], vec![Box::new(third)]));
    assert!(error.contains("component 2"), "{error}");
}

#[test]
fn a_flux_on_a_component_no_operator_differentiates_is_refused() {
    // The calculators read the conditions of species 0 and 1 of a state with
    // one more column.
    struct Inert(Diffusion);
    impl RequiresContext for Inert {
        fn required_variables(&self) -> Vec<ContextVariable> {
            self.0.required_variables()
        }
    }
    impl PhysicalModel for Inert {
        fn compute_physics(
            &self,
            state: &ContextValue,
            ctx: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            let rates = self.0.compute_physics(state, ctx)?;
            let rates = rates.as_vector_field()?.clone();
            Ok(ContextValue::VectorField(rates.insert_column(2, 0.0)))
        }
        fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
            let state = self.0.initial_state(mesh);
            let state = state.as_vector_field().unwrap().clone();
            ContextValue::VectorField(state.insert_column(2, 1.0))
        }
        fn name(&self) -> &str {
            "inert species"
        }
    }

    let run = |target| {
        let time = TimeConfiguration::new(0.01, StepControl::Fixed { dt: 1e-3 });
        let mut config = SolverConfiguration::new(time, IntegratorKind::RK4);
        for s in 0..2 {
            let calculator = FDLaplacianCalculator::new(grid(), laplacian(s)).with_component(s);
            config = config.with_calculator(Box::new(calculator));
        }
        let closed = Neumann::constant(BoundaryRegion::Rest, 0.0).targeting(target);
        let model = Inert(Diffusion(vec![0, 1]));
        let domain = Domain::new("bar", Box::new(model), Box::new(grid()))
            .with_boundary_conditions(vec![Box::new(closed)]);
        RK4Solver.solve(&Scenario::multi(vec![domain])?, &config)
    };
    assert!(run(Target::components([0, 1])).is_ok());
    let error = message(run(Target::default()));
    assert!(error.contains("x_min, component 2"), "{error}");
}

// ── Several fields ────────────────────────────────────────────────────────────

/// Relaxation of three fields: a concentration, the velocity, and what is
/// held by the solid.
struct Column {
    /// Whether the model reads the condition on the velocity at the inlet.
    reads_velocity: bool,
}

impl RequiresContext for Column {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl PhysicalModel for Column {
    fn fields(&self) -> Vec<FieldDefinition> {
        vec![
            FieldDefinition::new(
                "mobile",
                PhysicalQuantity::concentration(),
                FieldRank::Components(2),
            ),
            FieldDefinition::new("velocity", PhysicalQuantity::velocity(), FieldRank::Vector),
            FieldDefinition::new("solid", PhysicalQuantity::temperature(), FieldRank::Scalar)
                .with_transport(Transport::Local),
        ]
    }

    fn initial_condition(&self, _field: &FieldDefinition) -> Option<PointwiseField<'_>> {
        Some(Box::new(|_x, _t, out| {
            out.fill(1.0);
            Ok(())
        }))
    }

    fn compute_physics(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let fields = state.as_fields()?;
        let mut velocity = fields[1].as_vector_field()? * -1.0;
        if self.reads_velocity {
            let conditions = ctx.boundary_conditions()?;
            let inlet = conditions
                .on_component(&end("x_min"), Some("velocity"), 0)
                .expect("declared");
            assert_eq!(inlet.data(ctx)?, Some(BoundaryData::Value(2.0)));
            assert!(inlet.constrained_nodes().is_empty());
            velocity[(0, 0)] = 0.0;
        }
        Ok(ContextValue::Fields(vec![
            ContextValue::VectorField(fields[0].as_vector_field()? * -1.0),
            ContextValue::VectorField(velocity),
            ContextValue::ScalarField(fields[2].as_scalar_field()? * -1.0),
        ]))
    }

    fn name(&self) -> &str {
        "column"
    }
}

fn relax(
    solver: &dyn Solver,
    kind: IntegratorKind,
    domain: Domain,
) -> Result<Vec<ContextValue>, OxiflowError> {
    let time = TimeConfiguration::new(1.0, StepControl::Fixed { dt: 0.05 });
    let scenario = Scenario::multi(vec![domain])?;
    scenario.validate()?;
    let result = solver.solve(&scenario, &SolverConfiguration::new(time, kind))?;
    Ok(result.states.last().unwrap().as_fields()?.to_vec())
}

fn column(reads_velocity: bool, conditions: Conditions) -> Domain {
    Domain::new(
        "column",
        Box::new(Column { reads_velocity }),
        Box::new(grid()),
    )
    .with_boundary_conditions(conditions)
}

/// The conditions, and nothing for the rest of the boundary.
fn otherwise_open(mut conditions: Conditions) -> Conditions {
    for field in ["mobile", "velocity"] {
        let open = Outflow::new(BoundaryRegion::Rest);
        conditions.push(Box::new(open.targeting(Target::field(field))));
    }
    conditions
}

#[test]
fn a_target_holds_its_field_and_leaves_the_others() {
    let conditions = || -> Conditions {
        let second = Target::field("mobile").with(Components::Only(vec![1]));
        // Fluid enters at x_min and leaves at x_max: u·n is -2, then 3.
        let normal = || Target::quantity(PhysicalQuantity::velocity()).with(Components::Normal);
        vec![
            Box::new(Dirichlet::constant(end("x_min"), 7.0).targeting(second)),
            Box::new(Dirichlet::constant(end("x_min"), -2.0).targeting(normal())),
            Box::new(Dirichlet::constant(end("x_max"), 3.0).targeting(normal())),
        ]
    };
    let implicit = BackwardEulerSolver::new();
    let solvers: [(&dyn Solver, _); 2] = [
        (&RK4Solver, IntegratorKind::RK4),
        (&implicit, IntegratorKind::BackwardEuler),
    ];
    for (solver, kind) in solvers {
        let fields = relax(solver, kind, column(false, otherwise_open(conditions()))).unwrap();
        let mobile = fields[0].as_vector_field().unwrap();
        let velocity = fields[1].as_vector_field().unwrap();
        let solid = fields[2].as_scalar_field().unwrap();
        let free = solid[5];
        assert!(free < 0.5);
        for i in 0..N {
            let held = |at: usize, value| if i == at { value } else { free };
            assert!((mobile[(i, 0)] - free).abs() < 1e-9);
            assert!((mobile[(i, 1)] - held(0, 7.0)).abs() < 1e-9);
            let expected = if i == 0 { 2.0 } else { held(N - 1, 3.0) };
            assert!((velocity[(i, 0)] - expected).abs() < 1e-9, "node {i}");
            assert!((solid[i] - free).abs() < 1e-9);
        }
    }
}

#[test]
fn a_field_off_the_domain_nodes_hands_its_condition_to_its_operator() {
    let run = |reads| {
        let inflow = Dirichlet::constant(end("x_min"), -2.0)
            .targeting(Target::field("velocity").with(Components::Normal));
        let midpoints = Arc::new(UniformGrid1D::new(N - 1, 0.05, 0.95).unwrap());
        let domain = column(reads, otherwise_open(vec![Box::new(inflow)]))
            .with_field_support("velocity", FieldSupport::Mesh(midpoints));
        relax(&RK4Solver, IntegratorKind::RK4, domain)
    };
    let fields = run(true).unwrap();
    // Nothing holds an unknown: the model did what it wanted of the datum.
    assert_eq!(fields[1].as_vector_field().unwrap()[(0, 0)], 1.0);
    let error = message(run(false));
    assert!(error.contains("x_min, field 'velocity'"), "{error}");
}

#[test]
fn a_target_the_domain_does_not_have_is_refused_at_validation() {
    let wall = || Dirichlet::constant(end("x_min"), 0.0);
    let rest = || Neumann::constant(BoundaryRegion::Rest, 0.0);
    let on = |target: &str| Target::field(target.to_string());
    let cases: Vec<(Conditions, &str)> = vec![
        (vec![Box::new(wall())], "must designate its field"),
        (vec![Box::new(wall().targeting(on("salt")))], "'salt'"),
        (
            vec![Box::new(wall().targeting(on("solid")))],
            "no spatial derivative",
        ),
        (
            vec![
                Box::new(rest().targeting(on("mobile"))),
                Box::new(rest().targeting(on("mobile").with(Components::Only(vec![1])))),
            ],
            "only one can be",
        ),
    ];
    for (conditions, reason) in cases {
        let scenario = Scenario::multi(vec![column(false, conditions)]).unwrap();
        let error = message(scenario.validate());
        assert!(error.contains(reason), "{error}");
    }

    // One rest for each field, or for each component, is not two.
    let conditions: Conditions = vec![
        Box::new(rest().targeting(on("velocity"))),
        Box::new(rest().targeting(on("mobile").with(Components::Only(vec![0])))),
        Box::new(rest().targeting(on("mobile").with(Components::Only(vec![1])))),
    ];
    let scenario = Scenario::multi(vec![column(false, conditions)]).unwrap();
    assert!(scenario.validate().is_ok());
}

#[test]
fn an_action_that_states_no_value_cannot_hold_a_reversed_component() {
    let outlet = DanckwertsOutlet::new()
        .on(end("x_min"))
        .targeting(Target::field("velocity").with(Components::Normal));
    let domain = column(false, otherwise_open(vec![Box::new(outlet)]));
    let error = message(relax(&RK4Solver, IntegratorKind::RK4, domain));
    assert!(error.contains("normal component"), "{error}");
}
