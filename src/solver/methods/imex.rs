//! # Module `solver::methods::imex`
//!
//! Temporal operator splitting — `OperatorSplittingSolver` ([DA-037](https://github.com/biface/oxiflow/issues/90), [#45](https://github.com/biface/oxiflow/issues/45)).
//!
//! ## Temporal coupling, not spatial
//!
//! This module composes **n ≥ 2** [`PhysicalModel`](crate::model::PhysicalModel)
//! evaluated in sequence on the **same state**, the **same mesh** — as
//! opposed to INV-3's spatial coupling (`CouplingOperator`, cross-domain,
//! asymmetric source → target at an `Interface`). See [DA-037](https://github.com/biface/oxiflow/issues/90) for the full
//! distinction between the two families.
//!
//! oxiflow's canonical form already names two separate terms:
//!
//! $$\frac{\partial u}{\partial t} + \nabla \cdot F(u, \nabla u) = S(u, \mathbf{x}, t)$$
//!
//! Each [`SplitOperator`] carries **its own [`Domain`]** (same mesh, same
//! BCs where applicable, different model) rather than a plain model:
//! [`SteppableSolver::step`] always reads `domain.model`, so having each
//! contribution carry its own `Domain` is enough to isolate it correctly,
//! without touching `SteppableSolver` or any existing solver.
//!
//! ## v1 scope ([#45](https://github.com/biface/oxiflow/issues/45))
//!
//! Only **one-step** sub-solvers (`history_depth() == 0`) are supported —
//! validated at construction. [`SplittingScheme::Strang`] is the only
//! implemented and tested variant; [`SplittingScheme::LieTrotter`] is
//! reserved ([DA-037](https://github.com/biface/oxiflow/issues/90)) and rejected at construction until a concrete case
//! requires it.
//!
//! ## The outer `Scenario`/`Domain`
//!
//! [`Solver::solve`] requires a `Scenario` — hence an outer `Domain` — even
//! though `OperatorSplittingSolver` doesn't need one to compute (it has
//! everything in its own operators). [DA-037](https://github.com/biface/oxiflow/issues/90) settles this for
//! [`crate::model::CompositeModel`]: the outer `Domain` carries the sum of
//! the contributions, which makes `scenario.context_requirements()` and
//! `domain.model.initial_state()` correct without dedicated logic here —
//! and also serves as a testable monolithic reference run through an
//! ordinary solver (acceptance criterion 1 of [#45](https://github.com/biface/oxiflow/issues/45)).

use std::collections::HashMap;

use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::solver::chain::domain_chain;
use crate::solver::initialisation::initial_state;
use crate::solver::methods::{
    check_finite, divergence_snapshot, report_failed_step, SteppableSolver,
};
use crate::solver::prepared::PreparedDomain;
use crate::solver::scenario::{Domain, Scenario};
use crate::solver::{SimulationResult, Solver, SolverConfiguration};

/// A named contribution to `∂u/∂t`, integrated by its own sub-solver.
///
/// Carries a full [`Domain`] (not just a model) — see the module docs for
/// why.
pub struct SplitOperator {
    /// Mesh, BCs, and model specific to this contribution.
    pub domain: Domain,
    /// Sub-solver integrating this contribution. Must have
    /// `history_depth() == 0` (v1 scope, [DA-037](https://github.com/biface/oxiflow/issues/90)).
    pub solver: Box<dyn SteppableSolver>,
}

/// Composition scheme for the operators over a step `dt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SplittingScheme {
    /// Full step of each operator, in sequence — order 1.
    ///
    /// Reserved ([DA-037](https://github.com/biface/oxiflow/issues/90)): same structure as `Strang`, but not implemented
    /// or tested here — `OperatorSplittingSolver::new` rejects it until a
    /// concrete case requires it.
    LieTrotter,
    /// Half-step on every operator but the last (full step), then passes
    /// back in reverse order — symmetric/palindromic composition, order 2.
    /// For n=2, this is exactly the scheme from [#45](https://github.com/biface/oxiflow/issues/45): explicit half-step →
    /// full implicit step → explicit half-step.
    Strang,
}

/// Generic composite: n ≥ 2 operators sharing the same state, composed
/// according to a [`SplittingScheme`] ([DA-037](https://github.com/biface/oxiflow/issues/90), [#45](https://github.com/biface/oxiflow/issues/45)).
pub struct OperatorSplittingSolver {
    operators: Vec<SplitOperator>,
    scheme: SplittingScheme,
}

/// Manual `Debug` — `Domain` (via `Box<dyn PhysicalModel>`/`Arc<dyn Mesh>`)
/// has no `Debug` supertrait, so `#[derive(Debug)]` isn't available here.
/// Same proxy pattern as `FDGradientCalculator`'s `mesh_n_dof` field
/// (`context::calculators::spatial`): expose what's inspectable instead of
/// the trait object itself.
impl std::fmt::Debug for OperatorSplittingSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OperatorSplittingSolver")
            .field("scheme", &self.scheme)
            .field(
                "operators",
                &self
                    .operators
                    .iter()
                    .map(|op| (op.domain.model.name().to_string(), op.domain.mesh.n_dof()))
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl OperatorSplittingSolver {
    /// Builds a composite from at least two operators.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` if:
    /// - fewer than two operators are provided;
    /// - a sub-solver has `history_depth() != 0` (v1 scope, [DA-037](https://github.com/biface/oxiflow/issues/90));
    /// - `scheme` is `SplittingScheme::LieTrotter` (reserved, not
    ///   implemented — [DA-037](https://github.com/biface/oxiflow/issues/90)).
    pub fn new(
        operators: Vec<SplitOperator>,
        scheme: SplittingScheme,
    ) -> Result<Self, OxiflowError> {
        if operators.len() < 2 {
            return Err(OxiflowError::PreconditionFailed {
                context: "OperatorSplittingSolver::new",
                message: format!(
                    "at least two operators are required, got {}",
                    operators.len()
                ),
            });
        }

        if scheme == SplittingScheme::LieTrotter {
            return Err(OxiflowError::PreconditionFailed {
                context: "OperatorSplittingSolver::new",
                message: "SplittingScheme::LieTrotter is reserved (DA-037) — not yet \
                           implemented or tested; use SplittingScheme::Strang"
                    .into(),
            });
        }

        for op in &operators {
            let depth = op.solver.history_depth();
            if depth != 0 {
                return Err(OxiflowError::PreconditionFailed {
                    context: "OperatorSplittingSolver::new",
                    message: format!(
                        "sub-solver for operator '{}' has history_depth() == {depth} — \
                         only one-step sub-solvers (history_depth() == 0) are supported \
                         in v1 (DA-037)",
                        op.domain.model.name()
                    ),
                });
            }
        }

        Ok(Self { operators, scheme })
    }

    /// Ergonomic constructor for the n=2 case requested by [#45](https://github.com/biface/oxiflow/issues/45): explicit
    /// half-step → full implicit step → explicit half-step.
    pub fn strang(
        domain_explicit: Domain,
        explicit_solver: Box<dyn SteppableSolver>,
        domain_implicit: Domain,
        implicit_solver: Box<dyn SteppableSolver>,
    ) -> Result<Self, OxiflowError> {
        Self::new(
            vec![
                SplitOperator {
                    domain: domain_explicit,
                    solver: explicit_solver,
                },
                SplitOperator {
                    domain: domain_implicit,
                    solver: implicit_solver,
                },
            ],
            SplittingScheme::Strang,
        )
    }

    /// Checks that every operator defines the fields of `domain`, whose
    /// state they advance in turn.
    fn check_fields(&self, domain: &Domain) -> Result<(), OxiflowError> {
        let fields = domain.model.fields();
        match self
            .operators
            .iter()
            .find(|op| op.domain.model.fields() != fields)
        {
            Some(op) => Err(OxiflowError::InvalidDomain(format!(
                "domain '{}': operator '{}' does not define the same fields as model '{}'",
                domain.id,
                op.domain.model.name(),
                domain.model.name()
            ))),
            None => Ok(()),
        }
    }

    /// Advances `state` by one outer step `dt`, according to `self.scheme`.
    fn apply_step(
        &self,
        operators: &[PreparedDomain<'_>],
        state: &mut ContextValue,
        t: f64,
        dt: f64,
    ) -> Result<ContextValue, OxiflowError> {
        match self.scheme {
            // Unreachable: rejected by `new` — kept for exhaustiveness in
            // case `SplittingScheme` gains more variants later (DA-037).
            SplittingScheme::LieTrotter => unreachable!(
                "SplittingScheme::LieTrotter is rejected by OperatorSplittingSolver::new"
            ),
            SplittingScheme::Strang => self.apply_strang(operators, state, t, dt),
        }
    }

    /// Symmetric/palindromic composition, generalised to n ≥ 2 ([DA-037](https://github.com/biface/oxiflow/issues/90)).
    ///
    /// Φ₁(dt/2) ∘ Φ₂(dt/2) ∘ … ∘ Φₙ₋₁(dt/2) ∘ Φₙ(dt) ∘ Φₙ₋₁(dt/2) ∘ … ∘ Φ₁(dt/2)
    ///
    /// For n=2: Φ₁ half-step (explicit) → Φ₂ full step (implicit) → Φ₁
    /// half-step — exactly the scheme from [#45](https://github.com/biface/oxiflow/issues/45).
    ///
    /// Each contribution covers the interval `[t, t + dt]` once, on its own
    /// clock: its two half-steps start at `t` and `t + dt/2`, the full step of
    /// the last one at `t`. The durations of different contributions do not add
    /// up, since they describe the same interval. A contribution that reads the
    /// time (`ctx.time()`, a coefficient, a boundary value) therefore never sees
    /// an instant beyond `t + dt`, which second order requires.
    fn apply_strang(
        &self,
        operators: &[PreparedDomain<'_>],
        state: &mut ContextValue,
        t: f64,
        dt: f64,
    ) -> Result<ContextValue, OxiflowError> {
        let n = self.operators.len();
        let half = dt / 2.0;

        let mut current = state.clone();

        // Forward pass: half-step on operators[0..n-1].
        for (op, prepared) in self.operators.iter().zip(operators).take(n - 1) {
            current = op.solver.step(prepared, &mut current, &[], t, half)?;
        }

        // Full step on the last operator.
        let last = &self.operators[n - 1];
        current = last
            .solver
            .step(&operators[n - 1], &mut current, &[], t, dt)?;

        // Return pass: half-step on operators[0..n-1], reverse order.
        for (op, prepared) in self.operators.iter().zip(operators).take(n - 1).rev() {
            current = op
                .solver
                .step(prepared, &mut current, &[], t + half, half)?;
        }

        Ok(current)
    }
}

impl Solver for OperatorSplittingSolver {
    /// Fixed-step loop — does not reuse
    /// [`SteppableSolver::solve_fixed_step`] ([DD-035](https://github.com/biface/oxiflow/issues/88)): this composite is not
    /// a `SteppableSolver` (same posture as [DD-036](https://github.com/biface/oxiflow/issues/89) for DoPri45 — avoiding
    /// reopening multi-domain orchestration for a need [#45](https://github.com/biface/oxiflow/issues/45) doesn't raise).
    /// The loop below deliberately mirrors `solve_fixed_step`'s shape to
    /// stay consistent with the other fixed-step solvers, divergence
    /// included: a non-finite state, or a sub-step whose Newton iteration does
    /// not converge, hands a `SimulationSnapshot` to
    /// [`Solver::on_divergence`] before the error is returned
    /// ([DT-025](https://github.com/biface/oxiflow/issues/66), [#134](https://github.com/biface/oxiflow/issues/134)).
    fn solve(
        &self,
        scenario: &Scenario,
        config: &SolverConfiguration,
    ) -> Result<SimulationResult, OxiflowError> {
        scenario.check_structure()?;
        let domain = scenario.single_domain()?;
        let mut u = initial_state(domain, scenario.t_start)?;

        let t_start = scenario.t_start;
        let steps = config
            .time
            .fixed_steps(t_start, "OperatorSplittingSolver")?;
        let dt = steps.dt;

        let requirements = scenario.context_requirements();
        let calculators = config.calculators.iter().map(|c| c.as_ref()).collect();
        let chain = domain_chain(domain, &requirements, calculators)?;

        self.complete_initial_state(domain, &mut u, t_start)?;
        self.check_fields(domain)?;
        let prepared = PreparedDomain::new(domain, &chain)?;
        let operators = self
            .operators
            .iter()
            .map(|op| PreparedDomain::of_operator(&op.domain, &chain))
            .collect::<Result<Vec<_>, _>>()?;
        prepared.enforce_boundary_conditions(&mut u, t_start, dt)?;

        let capacity = steps.n_saved();
        let mut states: Vec<ContextValue> = Vec::with_capacity(capacity);
        let mut times: Vec<f64> = Vec::with_capacity(capacity);

        states.push(u.clone());
        times.push(t_start);

        for step in 0..steps.n_steps {
            let t = t_start + (step as f64) * dt;
            let t_next = t_start + ((step + 1) as f64) * dt;

            u = self
                .apply_step(&operators, &mut u, t, dt)
                .inspect_err(|e| {
                    report_failed_step(self, config, e, (&u, t, step), &states, &times)
                })?;
            // Saved states satisfy the outer domain's boundary conditions
            // (DD-070); the sub-steps only re-apply them per evaluation.
            prepared.enforce_boundary_conditions(&mut u, t_next, dt)?;

            if let Err(e) = check_finite(&u, t_next) {
                self.on_divergence(&divergence_snapshot(
                    config,
                    &u,
                    t_next,
                    step + 1,
                    e.to_string(),
                    &states,
                    &times,
                ));
                return Err(e);
            }

            if (step + 1) % steps.save_every == 0 {
                states.push(u.clone());
                times.push(t_next);
            }
        }

        Ok(SimulationResult {
            states,
            times,
            n_steps: steps.n_steps,
            metadata: HashMap::new(),
        })
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::structured::UniformGrid1D;
    use crate::model::{CompositeModel, ExponentialDecay, PhysicalModel, RequiresContext};
    use crate::solver::config::{IntegratorKind, StepControl, TimeConfiguration};
    use crate::solver::methods::euler::ForwardEulerSolver;
    use crate::solver::methods::RK4Solver;

    fn make_mesh() -> UniformGrid1D {
        UniformGrid1D::new(5, 0.0, 1.0).unwrap()
    }

    fn make_domain(rate: f64) -> Domain {
        Domain::new(
            "decay",
            Box::new(ExponentialDecay { lambda: rate }),
            Box::new(make_mesh()),
        )
    }

    fn make_solver() -> OperatorSplittingSolver {
        OperatorSplittingSolver::strang(
            make_domain(1.0),
            Box::new(ForwardEulerSolver),
            make_domain(2.0),
            Box::new(ForwardEulerSolver),
        )
        .unwrap()
    }

    #[test]
    fn rejects_fewer_than_two_operators() {
        let op = SplitOperator {
            domain: make_domain(1.0),
            solver: Box::new(ForwardEulerSolver),
        };
        let err = OperatorSplittingSolver::new(vec![op], SplittingScheme::Strang).unwrap_err();
        assert!(matches!(err, OxiflowError::PreconditionFailed { .. }));
    }

    #[test]
    fn rejects_operators_that_define_other_fields() {
        use crate::model::DefinedFields;

        let mut model = DefinedFields::acoustic();
        model.fields.truncate(1);
        let domain = Domain::new("pipe", Box::new(model), Box::new(make_mesh()));
        let scenario = Scenario::multi(vec![domain]).unwrap();
        let config = SolverConfiguration::new(
            TimeConfiguration::new(0.2, StepControl::Fixed { dt: 0.1 }),
            IntegratorKind::Euler,
        );
        let err = make_solver().solve(&scenario, &config).unwrap_err();
        assert!(
            matches!(&err, OxiflowError::InvalidDomain(message)
                if message.contains("does not define the same fields")),
            "{err}"
        );
    }

    #[test]
    fn rejects_lie_trotter_scheme() {
        let err = OperatorSplittingSolver::strang(
            make_domain(1.0),
            Box::new(ForwardEulerSolver),
            make_domain(2.0),
            Box::new(ForwardEulerSolver),
        );
        assert!(err.is_ok()); // strang() always uses Strang — sanity check
        let op_a = SplitOperator {
            domain: make_domain(1.0),
            solver: Box::new(ForwardEulerSolver),
        };
        let op_b = SplitOperator {
            domain: make_domain(2.0),
            solver: Box::new(ForwardEulerSolver),
        };
        let err = OperatorSplittingSolver::new(vec![op_a, op_b], SplittingScheme::LieTrotter)
            .unwrap_err();
        assert!(matches!(err, OxiflowError::PreconditionFailed { .. }));
    }

    #[test]
    fn solve_reproduces_combined_decay_rate() {
        // Two separate decays (rate 1.0 + rate 2.0) split should
        // approximate the combined decay (rate 3.0) — acceptance
        // criterion 1 of #45.
        let solver = make_solver();

        let composite = CompositeModel::new(
            vec![
                Box::new(ExponentialDecay { lambda: 1.0 }) as Box<dyn PhysicalModel>,
                Box::new(ExponentialDecay { lambda: 2.0 }) as Box<dyn PhysicalModel>,
            ],
            "combined_decay",
        )
        .unwrap();
        let scenario = Scenario::single(Box::new(composite), Box::new(make_mesh()));

        let config = SolverConfiguration::new(
            TimeConfiguration::new(0.1, StepControl::Fixed { dt: 0.001 }),
            IntegratorKind::Euler,
        );

        let result = solver.solve(&scenario, &config).unwrap();
        let final_state = result.states.last().unwrap().as_scalar_field().unwrap();

        // Reference analytical solution: u(t) = exp(-3.0 * t).
        let expected = (-3.0_f64 * 0.1).exp();
        for &v in final_state.iter() {
            assert!((v - expected).abs() < 1e-2, "expected ≈{expected}, got {v}");
        }
    }

    // ── Instants of the sub-steps ───────────────────────────────────────────

    /// du/dt = source · 3t² − decay · 2t · u: both coefficients depend on time.
    #[derive(Debug, Clone, Copy)]
    struct TimeDependent {
        source: f64,
        decay: f64,
    }

    impl RequiresContext for TimeDependent {
        fn required_variables(&self) -> Vec<crate::context::variable::ContextVariable> {
            vec![]
        }
    }

    impl PhysicalModel for TimeDependent {
        fn compute_physics(
            &self,
            state: &ContextValue,
            ctx: &crate::context::compute::ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            let t = ctx.time();
            let u = state.as_scalar_field()?;
            Ok(ContextValue::ScalarField(u.map(|u| {
                self.source * 3.0 * t * t - self.decay * 2.0 * t * u
            })))
        }
        fn initial_state(&self, mesh: &dyn crate::mesh::Mesh) -> ContextValue {
            ContextValue::ScalarField(nalgebra::DVector::from_element(mesh.n_dof(), 1.0))
        }
        fn name(&self) -> &str {
            "time_dependent"
        }
    }

    /// State at t = 1 of the split run of `parts`, each contribution advanced
    /// by RK4 so that the error is that of the splitting.
    fn split_run(parts: &[TimeDependent], n_steps: usize) -> f64 {
        let domain = |model: TimeDependent| {
            Domain::new("time_dependent", Box::new(model), Box::new(make_mesh()))
        };
        let operators = parts
            .iter()
            .map(|&part| SplitOperator {
                domain: domain(part),
                solver: Box::new(RK4Solver),
            })
            .collect();
        let solver = OperatorSplittingSolver::new(operators, SplittingScheme::Strang).unwrap();
        let whole = TimeDependent {
            source: parts.iter().map(|p| p.source).sum(),
            decay: parts.iter().map(|p| p.decay).sum(),
        };
        let scenario = Scenario::multi(vec![domain(whole)]).unwrap();
        let dt = 1.0 / n_steps as f64;
        let config = SolverConfiguration::new(
            TimeConfiguration::new(1.0, StepControl::Fixed { dt }),
            IntegratorKind::RK4,
        );
        let result = solver.solve(&scenario, &config).unwrap();
        result.states.last().unwrap().as_scalar_field().unwrap()[0]
    }

    #[test]
    fn strang_is_second_order_with_time_dependent_contributions() {
        let source = TimeDependent {
            source: 1.0,
            decay: 0.0,
        };
        let decay = TimeDependent {
            source: 0.0,
            decay: 1.0,
        };
        let weak = TimeDependent {
            source: 0.5,
            decay: 0.5,
        };
        // The order of the contributions, and a third one, change nothing.
        for parts in [
            vec![source, decay],
            vec![decay, source],
            vec![source, decay, weak],
        ] {
            // Differences between successive runs: no exact solution needed.
            let u: Vec<f64> = [20, 40, 80].map(|n| split_run(&parts, n)).to_vec();
            let ratio = (u[0] - u[1]) / (u[1] - u[2]);
            assert!(
                (ratio - 4.0).abs() < 0.1,
                "{} contributions: ratio {ratio}, 4 expected at order 2",
                parts.len()
            );
        }
    }

    #[test]
    fn each_contribution_is_integrated_over_its_own_interval() {
        // Two sources that only depend on time commute: the splitting is exact
        // and RK4 integrates 3t² without error, whatever the step.
        let half = TimeDependent {
            source: 0.5,
            decay: 0.0,
        };
        let u = split_run(&[half, half], 2);
        assert!((u - 2.0).abs() < 1e-14, "1 + 1³ expected, got {u}");
    }

    // ── Serde round-trip (#70) ──────────────────────────────────────────────
    //
    // SplitOperator/OperatorSplittingSolver hold trait objects (Domain,
    // Box<dyn SteppableSolver>) -- not serializable, same exclusion as
    // SolverConfiguration's calculators. SplittingScheme is plain data.

    #[cfg(feature = "serde")]
    #[test]
    fn splitting_scheme_serde_roundtrip() {
        let json = serde_json::to_string(&SplittingScheme::Strang).unwrap();
        let restored: SplittingScheme = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, SplittingScheme::Strang);
    }

    #[test]
    fn solve_reports_divergence_of_the_split_state() {
        // Forward Euler half-steps on a rate of 1e200 multiply the state by
        // 1 − 0.5e200 twice per outer step (the full step on rate 0.5 only
        // halves it): the state overflows to infinity on the first step.
        let solver = OperatorSplittingSolver::strang(
            make_domain(1e200),
            Box::new(ForwardEulerSolver),
            make_domain(0.5),
            Box::new(ForwardEulerSolver),
        )
        .unwrap();
        let scenario = Scenario::single(
            Box::new(ExponentialDecay { lambda: 1.0 }),
            Box::new(make_mesh()),
        );
        let config = SolverConfiguration::new(
            TimeConfiguration::new(10.0, StepControl::Fixed { dt: 1.0 }),
            IntegratorKind::Euler,
        );
        let result = solver.solve(&scenario, &config);
        assert!(
            matches!(result, Err(OxiflowError::SolverDivergence { .. })),
            "expected SolverDivergence, got {result:?}"
        );
    }
}
