//! An inlet given by a value upstream of the end node, read by the
//! finite-difference calculators
//! ([#248](https://github.com/biface/oxiflow/issues/248)): each species of
//! an advected pair takes its own feed, at its own end.

use std::sync::Arc;

use nalgebra::{DMatrix, DVector};
use oxiflow::boundary::{BoundaryCondition, InjectionInlet, Outflow, Target, TemporalInjection};
use oxiflow::context::calculators::{FDGradientCalculator, FDScheme};
use oxiflow::context::{
    ComputeContext, ContextValue, ContextVariable, Operand, OxiflowError, PhysicalQuantity,
};
use oxiflow::mesh::{BoundaryRegion, Discretization, FaceSide, Mesh, UniformGrid1D};
use oxiflow::model::{
    DiscretizedModel, FieldDefinition, FieldRank, PhysicalModel, PrescribedInitialState,
    RequiresContext,
};
use oxiflow::operators::fv::FVUpwindFlux;
use oxiflow::operators::FluxBoundary;
use oxiflow::solver::methods::RK4Solver;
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
/// The first species moves up the axis, the second one down.
const VELOCITY: [f64; 2] = [0.8, -0.5];

fn grid() -> UniformGrid1D {
    UniformGrid1D::new(21, 0.0, 1.0).unwrap()
}

fn feed(concentration: f64) -> InjectionInlet {
    InjectionInlet::new(TemporalInjection::Gaussian {
        center: 0.1,
        width: 0.05,
        peak_concentration: concentration,
    })
}

fn gradient(species: usize) -> ContextVariable {
    ContextVariable::partial_of(Operand::component(species), 0)
}

/// dc/dt = -v dc/dx for each species. It knows neither its inlets nor the
/// spacing of its grid.
struct Advection;

impl RequiresContext for Advection {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![gradient(0), gradient(1)]
    }
}

impl PhysicalModel for Advection {
    fn fields(&self) -> Vec<FieldDefinition> {
        let quantity = PhysicalQuantity::concentration();
        vec![FieldDefinition::new(
            "species",
            quantity,
            FieldRank::Components(2),
        )]
    }

    fn compute_physics(
        &self,
        _state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let rates = [0, 1].map(|species| {
            let gradient = ctx.external(gradient(species))?.as_scalar_field()?;
            Ok::<_, OxiflowError>(gradient * -VELOCITY[species])
        });
        let [first, second] = rates;
        Ok(ContextValue::VectorField(DMatrix::from_columns(&[
            first?, second?,
        ])))
    }

    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        ContextValue::VectorField(DMatrix::zeros(mesh.n_dof(), 2))
    }

    fn name(&self) -> &str {
        "advection"
    }
}

fn run(
    model: Box<dyn PhysicalModel>,
    conditions: Vec<Box<dyn BoundaryCondition>>,
    schemes: Vec<FDScheme>,
) -> Result<Vec<ContextValue>, OxiflowError> {
    let domain =
        Domain::new("column", model, Box::new(grid())).with_boundary_conditions(conditions);
    let time = TimeConfiguration::new(0.5, StepControl::Fixed { dt: 0.01 });
    let config = schemes.into_iter().enumerate().fold(
        SolverConfiguration::new(time, IntegratorKind::RK4),
        |config, (species, scheme)| {
            let mesh = Arc::new(grid());
            config.with_calculator(Box::new(FDGradientCalculator::new(
                mesh,
                0,
                Some(species),
                scheme,
            )))
        },
    );
    let scenario = Scenario::multi(vec![domain])?;
    Ok(RK4Solver.solve(&scenario, &config)?.states)
}

/// The upwind finite volumes, on one species: the same scheme, whose ghost
/// cells already take the feed.
fn finite_volumes(species: usize, concentration: f64) -> Vec<ContextValue> {
    let ends = FluxBoundary::GhostCell(
        Arc::new(feed(concentration)),
        Arc::new(feed(concentration).on(UPPER)),
    );
    let scheme = FVUpwindFlux::new(VELOCITY[species], 0.0, ends);
    let model = DiscretizedModel::new(Arc::new(scheme), Arc::new(grid()), "upwind");
    let empty = ContextValue::ScalarField(DVector::zeros(grid().n_dof()));
    let model = PrescribedInitialState::new(Box::new(model), empty);
    run(Box::new(model), vec![], vec![]).unwrap()
}

#[test]
fn each_species_enters_at_its_own_end_as_in_the_upwind_finite_volumes() {
    let inlet = |concentration, region, species| -> Box<dyn BoundaryCondition> {
        let target = Target::components([species]);
        Box::new(feed(concentration).on(region).targeting(target))
    };
    let conditions = vec![
        inlet(1.0, LOWER, 0),
        inlet(0.3, UPPER, 1),
        Box::new(Outflow::new(BoundaryRegion::Rest)),
    ];
    // Each scheme takes the node upstream of its species.
    let schemes = vec![FDScheme::Backward, FDScheme::Forward];
    let states = run(Box::new(Advection), conditions, schemes).unwrap();

    for (species, concentration) in [(0, 1.0), (1, 0.3)] {
        let expected = finite_volumes(species, concentration);
        let highest = expected
            .iter()
            .map(|state| state.as_scalar_field().unwrap().max())
            .fold(0.0, f64::max);
        assert!(highest > 0.3 * concentration, "nothing entered: {highest}");
        for (state, expected) in states.iter().zip(&expected) {
            let computed = state.as_vector_field().unwrap().column(species);
            let gap = (computed - expected.as_scalar_field().unwrap()).amax();
            assert!(gap < 1e-13, "species {species}: {gap:e}");
        }
    }
}
