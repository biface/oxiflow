//! The fingerprint the examples print (`rsc/diagnostics/fingerprint.rs`,
//! [#273](https://github.com/biface/oxiflow/issues/273)): it sees every bit
//! of the saved states and times, and nothing else.

use nalgebra::{DMatrix, DVector};
use oxiflow::{
    context::{quantity::PhysicalQuantity, state::MultiDomainState, value::ContextValue},
    mesh::UniformGrid1D,
    solver::{
        config::{IntegratorKind, StepControl, TimeConfiguration},
        methods::ForwardEulerSolver,
        orchestrator::{MultiDomainOrchestrator, MultiDomainSimulationResult, OrchestratorConfig},
        scenario::{Domain, DomainId, Scenario},
        SimulationResult, Solver, SolverConfiguration,
    },
};

#[path = "../rsc/diagnostics/fingerprint.rs"]
mod fingerprint;
#[allow(dead_code)] // The coupling and the lahar are not used here.
#[path = "../rsc/models/lahar_lake.rs"]
mod lahar_lake_model;

use fingerprint::fingerprint;
use lahar_lake_model::ShallowWaterReceiver;

fn one_step() -> TimeConfiguration {
    TimeConfiguration::new(0.1, StepControl::Fixed { dt: 0.1 })
}

/// A result holding `states`, saved at t = 0, 1, 2…; the run only provides
/// the structure, which cannot be built outside the crate.
fn saved(states: Vec<ContextValue>) -> SimulationResult {
    let scenario = Scenario::single(
        Box::new(ShallowWaterReceiver),
        Box::new(UniformGrid1D::new(3, 0.0, 1.0).unwrap()),
    );
    let config = SolverConfiguration::new(one_step(), IntegratorKind::Euler);
    let mut result = ForwardEulerSolver.solve(&scenario, &config).unwrap();
    result.times = (0..states.len()).map(|i| i as f64).collect();
    result.states = states;
    result
}

fn scalar(values: &[f64]) -> ContextValue {
    ContextValue::ScalarField(DVector::from_column_slice(values))
}

#[test]
fn the_same_run_has_the_same_fingerprint() {
    let run = || saved(vec![scalar(&[1.0, 2.0, 3.0]), scalar(&[1.5, 2.5, 3.5])]);
    assert_eq!(fingerprint(&run()), fingerprint(&run()));
}

#[test]
fn one_unit_in_the_last_place_of_a_value_or_a_time_is_seen() {
    let reference = saved(vec![scalar(&[1.0, 2.0, 3.0]); 2]);
    for (state, node) in [(0, 0), (0, 2), (1, 1)] {
        let mut changed = reference.clone();
        let mut values = changed.states[state].as_scalar_field().unwrap().clone();
        values[node] = f64::from_bits(values[node].to_bits() + 1);
        changed.states[state] = ContextValue::ScalarField(values);
        assert_ne!(fingerprint(&reference), fingerprint(&changed));
    }
    let mut changed = reference.clone();
    changed.times[1] = f64::from_bits(changed.times[1].to_bits() + 1);
    assert_ne!(fingerprint(&reference), fingerprint(&changed));
}

#[test]
fn signs_of_zero_do_not_cancel_out() {
    let of = |values: &[f64]| fingerprint(&saved(vec![scalar(values)]));
    assert_ne!(of(&[0.0, 0.0]), of(&[-0.0, 0.0]));
    assert_ne!(of(&[0.0, 0.0]), of(&[-0.0, -0.0]));
}

#[test]
fn order_and_grouping_of_the_values_are_seen() {
    let of = |states: Vec<ContextValue>| fingerprint(&saved(states));
    assert_ne!(of(vec![scalar(&[1.0, 2.0])]), of(vec![scalar(&[2.0, 1.0])]));
    assert_ne!(
        of(vec![scalar(&[5.0, 5.0]), scalar(&[5.0])]),
        of(vec![scalar(&[5.0]), scalar(&[5.0, 5.0])])
    );
}

#[test]
fn columns_and_separate_fields_of_the_same_numbers_agree() {
    let columns =
        ContextValue::VectorField(DMatrix::from_column_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]));
    let fields = ContextValue::Fields(vec![scalar(&[1.0, 2.0]), scalar(&[3.0, 4.0])]);
    assert_eq!(
        fingerprint(&saved(vec![columns])),
        fingerprint(&saved(vec![fields]))
    );
}

#[test]
#[should_panic(expected = "no fingerprint for a state of type Scalar")]
fn a_state_that_is_not_a_field_is_refused() {
    fingerprint(&saved(vec![ContextValue::Scalar(1.0)]));
}

/// A coupled result of one saved state, whose entries are inserted in the
/// order of `indices`: domain `i` holds the value `i`.
fn coupled(indices: impl Iterator<Item = usize>) -> MultiDomainSimulationResult {
    let id = DomainId::new("lake");
    let quantity = PhysicalQuantity::concentration();
    let mesh = Box::new(UniformGrid1D::new(3, 0.0, 1.0).unwrap());
    let lake = Domain::new(id.clone(), Box::new(ShallowWaterReceiver), mesh);
    let mut result = MultiDomainOrchestrator::new()
        .with_domain(id, Box::new(ForwardEulerSolver), quantity.clone())
        .run(
            &Scenario::multi(vec![lake]).unwrap(),
            &OrchestratorConfig::new(one_step()),
        )
        .unwrap();
    let mut state = MultiDomainState::new();
    for i in indices {
        let domain = DomainId::new(format!("domain {i:02}"));
        state.set(domain, quantity.clone(), scalar(&[i as f64]));
    }
    result.times = vec![0.0];
    result.states = vec![state];
    result
}

#[test]
fn a_coupled_state_is_read_in_the_order_of_its_domains() {
    let forward = fingerprint(&coupled(0..20));
    assert_eq!(forward, fingerprint(&coupled((0..20).rev())));
    assert_ne!(forward, fingerprint(&coupled(0..19)));
}
