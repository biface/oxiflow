//! # Module `solver::orchestrator`
//!
//! Multi-domain orchestration — [DA-031](https://github.com/biface/oxiflow/issues/82).
//!
//! ## Why this exists
//!
//! [`Solver`](crate::solver::Solver) is deliberately single-domain — it
//! drives one [`Domain`] through a full
//! time range. Coupled scenarios
//! (lahar–lake, [#40](https://github.com/biface/oxiflow/issues/40)) need several domains advancing together, each
//! exchanging state with the others via
//! [`CouplingOperator`] (INV-3,
//! [DA-011](https://github.com/biface/oxiflow/issues/11)) between steps.
//!
//! Rather than generalising `Solver`/`SimulationResult` for this — which
//! would force every coupled domain through the same integrator —
//! [`MultiDomainOrchestrator`] drives one [`SteppableSolver`] *per domain*,
//! so the lahar domain can run `ForwardEulerSolver` while the lake domain
//! runs `RK4Solver`, or any other combination.
//!
//! ## Scope (v1)
//!
//! `dt` is synchronised across all domains: every domain advances by the
//! same step before couplings are applied. Per-domain `dt` (multirate /
//! sub-cycling) is a substantially harder problem — interface time
//! interpolation, coupling stability — deliberately deferred until a
//! concrete case requires it (see [DA-031](https://github.com/biface/oxiflow/issues/82)).
//!
//! ## Per-step order
//!
//! At each synchronised step:
//!
//! 1. **Advance every domain** by one step, each via its own registered
//!    `SteppableSolver` (which itself follows the contractual
//!    calculators → boundary conditions → `compute_physics` order, see
//!    [`crate::solver`]). Split into two passes internally ([DA-048](https://github.com/biface/oxiflow/issues/140)
//!    consequence): a Jacobi-parallel compute pass (each domain reads
//!    only the pre-step state, independent by construction, optionally
//!    dispatched through Rayon above `MultiDomainOrchestrator::parallel_threshold`,
//!    an indicative default to calibrate on the host with the benchmark of
//!    [#141](https://github.com/biface/oxiflow/issues/141))
//!    followed by a sequential apply pass that writes the results back
//!    into [`MultiDomainState`]/history. See
//!    `MultiDomainOrchestrator::compute_domain_steps` for why the split
//!    exists and what it does and does not parallelize.
//! 2. **Apply every registered `CouplingOperator`**, in declaration order,
//!    each reading the just-updated [`MultiDomainState`] and returning an
//!    updated one. Always sequential, and always after every domain's
//!    Phase-1 write has completed (INV-3). Before each operator, the
//!    variables it requires are computed on the current state of each side
//!    of its interface and passed in a
//!    [`CouplingContext`] ([DA-011](https://github.com/biface/oxiflow/issues/11)
//!    amendment 1, [#231](https://github.com/biface/oxiflow/issues/231)): an
//!    operator sees the values of the state the previous one returned. The
//!    calculators are those of the shared chain.
//! 3. **Guard against divergence** across all domains.

use std::collections::HashMap;

use crate::context::error::OxiflowError;
use crate::context::quantity::PhysicalQuantity;
use crate::context::state::MultiDomainState;
use crate::context::{ContextCalculator, ContextValue};
use crate::coupling::{CouplingContext, CouplingOperator};
use crate::solver::chain::build_calculator_chain;
use crate::solver::config::{StepControl, TimeConfiguration};
use crate::solver::methods::{
    check_finite, context_for, enforce_boundary_conditions, SteppableSolver,
};
#[cfg(feature = "parallel")]
use crate::solver::parallel::ParallelThreshold;
use crate::solver::scenario::{Domain, DomainId, Scenario};

/// Default Phase-1 dispatch threshold: `5_000` nodes of aggregate mesh
/// volume (`Σ mesh.n_dof()` over the domains of the scenario).
///
/// The value is indicative. The crossover depends on the host, on the
/// number of domains and on the cost of a node for the model and the
/// solver, and no single aggregate value fits every case. Measure it on the
/// target host with the calibration benchmark of
/// [#141](https://github.com/biface/oxiflow/issues/141), then set it with
/// [`MultiDomainOrchestrator::with_parallel_threshold`] or
/// [`MultiDomainOrchestrator::set_parallel_threshold`]:
///
/// ```text
/// cargo bench --bench oxiflow_parallel --all-features -- orchestrator/
/// ```
///
/// The benchmark times ten steps of K independent Langmuir columns
/// (explicit Euler, Crank–Nicolson on the banded path), K independent lahar
/// domains (explicit Euler) and the coupled lahar–lake scenario, with this
/// threshold forced to `usize::MAX` and to `1`, and the dispatch inside the
/// domains forced sequential, left at its defaults or forced parallel. On
/// one host (Intel Core i5-1335U: two performance and eight efficiency
/// cores, 12 Rayon threads), run from a terminal, the reference run for
/// v0.10.0 ([#214](https://github.com/biface/oxiflow/issues/214)) gives, with the dispatch inside the domains forced
/// sequential:
///
/// - two domains lost up to about 2,000 nodes, by up to 1.12x for the
///   Langmuir columns under explicit Euler and for the lahar, and gained
///   from 8,000 (0.68x to 0.75x the sequential time); the coupled
///   lahar–lake scenario gained from 702 nodes on (0.83x);
/// - four and eight domains gained from the smallest volumes measured:
///   0.69x to 0.85x for four domains at 1,000 to 2,000 nodes, 0.37x to
///   0.46x for eight domains at 2,000 to 4,000;
/// - costly domains gained most: eight Crank–Nicolson columns ran 2.3 to
///   3.2 times faster.
///
/// With the dispatch inside the domains left at its defaults, the parallel
/// orchestrator mostly gained more, down to 0.2x the sequential time. At
/// eight domains, forcing the inner dispatch parallel mostly lost, by
/// 1.06x to 1.9x against keeping it sequential: the domains already fill
/// the pool.
///
/// The default, 5,000 nodes, stays clear of the losing two-domain cases
/// and leaves the gains of four or more small domains unused. Measure from
/// a terminal, on an otherwise idle host: the run conditions shift the
/// figures. [`crate::solver::parallel`] explains how to read a crossover;
/// the abaques of the reference run are on the wiki:
/// [Dispatch abaques](https://github.com/biface/oxiflow/wiki/Dispatch-abaques).
///
/// Only explicit Euler and Crank–Nicolson are measured so far; the
/// benchmark is meant to extend to RK4, BDF2 and backward Euler. DoPri45
/// stays out while the orchestrator accepts fixed steps only.
#[cfg(feature = "parallel")]
pub(crate) fn default_parallel_threshold() -> usize {
    5_000
}

// ── OrchestratorConfig ──────────────────────────────────────────────────────────

/// Configuration shared by every domain in an orchestrated run.
///
/// Mirrors [`SolverConfiguration`](crate::solver::config::SolverConfiguration)
/// minus `integrator` — integrator choice is per-domain here, via
/// [`MultiDomainOrchestrator::with_domain`].
#[non_exhaustive]
#[derive(Debug)]
pub struct OrchestratorConfig {
    /// Temporal parameters — t_end, step control, save frequency. Only
    /// `StepControl::Fixed` is supported ([DA-031](https://github.com/biface/oxiflow/issues/82) v1: synchronised `dt`).
    pub time: TimeConfiguration,
    /// Context variable calculators, shared across all domains — built
    /// once from `scenario.context_requirements()`, which already
    /// aggregates every domain's needs.
    pub calculators: Vec<Box<dyn ContextCalculator>>,
}

impl OrchestratorConfig {
    /// Creates a new configuration with no calculators.
    pub fn new(time: TimeConfiguration) -> Self {
        Self {
            time,
            calculators: Vec::new(),
        }
    }

    /// Adds a context calculator (builder pattern).
    pub fn with_calculator(mut self, calc: Box<dyn ContextCalculator>) -> Self {
        self.calculators.push(calc);
        self
    }
}

// ── MultiDomainSimulationResult ──────────────────────────────────────────────────

/// Result of a completed multi-domain orchestrated run.
///
/// Distinct from [`SimulationResult`](crate::solver::SimulationResult) —
/// one entry per saved time, each holding every domain's state rather than
/// a single domain's `ContextValue`.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct MultiDomainSimulationResult {
    /// Saved multi-domain states at each recorded time.
    pub states: Vec<MultiDomainState>,
    /// Simulation times corresponding to each saved state.
    pub times: Vec<f64>,
    /// Total number of synchronised steps taken (may be larger than
    /// `states.len()` if `save_every > 1`).
    pub n_steps: usize,
}

impl MultiDomainSimulationResult {
    /// Returns the number of saved states.
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// Returns `true` if no states were saved.
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Returns the final simulation time.
    pub fn t_final(&self) -> Option<f64> {
        self.times.last().copied()
    }
}

// ── MultiDomainOrchestrator ───────────────────────────────────────────────────────

/// Drives multiple coupled [`Domain`]s,
/// each with its own [`SteppableSolver`].
///
/// See [module documentation](self) for the per-step order and the v1
/// synchronised-`dt` scope.
#[derive(Default)]
pub struct MultiDomainOrchestrator {
    solvers: HashMap<DomainId, Box<dyn SteppableSolver>>,
    /// The `PhysicalQuantity` each domain's primary state is keyed under
    /// in `MultiDomainState` — convention established by
    /// `tests/coupling_proto.rs` (v0.3.0): the caller picks one explicitly,
    /// `PhysicalModel` does not declare it itself.
    quantities: HashMap<DomainId, PhysicalQuantity>,
    /// Phase-1 dispatch threshold ([DA-048](https://github.com/biface/oxiflow/issues/140) consequence) — gates the
    /// "advance every domain" pass between a sequential loop and a Rayon
    /// dispatch across domains. Measured against the *aggregate* mesh
    /// volume (sum of every domain's [`n_dof`](crate::mesh::Discretization::n_dof)
    /// in the scenario being run), not the number of domains — domain
    /// count alone is blind to workload: two domains can mean two heavy
    /// meshes or two trivial ones, and `n_dof()` already exists on every
    /// domain's mesh with no new API needed.
    ///
    /// Known limitation, measured
    /// ([#141](https://github.com/biface/oxiflow/issues/141)): the aggregate
    /// volume sees neither the number of domains nor the cost of a node. On
    /// the same Langmuir columns, a Crank–Nicolson step on the banded path
    /// cost 15 to 20 times an explicit Euler step, and at the same aggregate
    /// volume two domains can lose where eight gain.
    /// [DA-048](https://github.com/biface/oxiflow/issues/140)/P5 asks for a
    /// measured threshold, not an exact cost model: see
    /// `default_parallel_threshold` for the measurements and the calibration
    /// benchmark.
    #[cfg(feature = "parallel")]
    parallel_threshold: ParallelThreshold,
}

impl MultiDomainOrchestrator {
    /// Creates an empty orchestrator with no domains registered.
    pub fn new() -> Self {
        Self {
            solvers: HashMap::new(),
            quantities: HashMap::new(),
            #[cfg(feature = "parallel")]
            parallel_threshold: ParallelThreshold::unset(),
        }
    }

    /// Overrides the Phase-1 dispatch threshold (builder style).
    ///
    /// See the [`parallel_threshold`](Self::parallel_threshold) field docs
    /// for what this threshold measures (aggregate mesh volume, not
    /// domain count) and its known limitation. Only exists when the crate
    /// is built with the `parallel` feature.
    ///
    /// # Panics
    ///
    /// Panics when `threshold == 0` — see
    /// `ParallelThreshold::set`.
    #[cfg(feature = "parallel")]
    pub fn with_parallel_threshold(self, threshold: usize) -> Self {
        self.parallel_threshold.set(threshold);
        self
    }

    /// Overrides the Phase-1 dispatch threshold at runtime, through a
    /// shared reference — no rebuild required.
    ///
    /// # Panics
    ///
    /// Panics when `threshold == 0` (see
    /// `ParallelThreshold::set`).
    #[cfg(feature = "parallel")]
    pub fn set_parallel_threshold(&self, threshold: usize) {
        self.parallel_threshold.set(threshold);
    }

    /// Returns the configured Phase-1 dispatch threshold, or
    /// `default_parallel_threshold` (`5_000`, indicative: calibrate it on
    /// the host, see its docs) if none was set.
    #[cfg(feature = "parallel")]
    pub fn parallel_threshold(&self) -> usize {
        self.parallel_threshold.get(default_parallel_threshold())
    }

    /// Registers the solver and state quantity key to use for `domain_id`.
    ///
    /// Every domain present in the `Scenario` passed to [`run`](Self::run)
    /// must have a corresponding entry, or `run` returns
    /// `OxiflowError::InvalidDomain`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use oxiflow::context::PhysicalQuantity;
    /// use oxiflow::solver::methods::{ForwardEulerSolver, RK4Solver};
    /// use oxiflow::solver::orchestrator::MultiDomainOrchestrator;
    /// use oxiflow::solver::DomainId;
    ///
    /// let lahar_id = DomainId::new("lahar");
    /// let lake_id = DomainId::new("lake");
    /// let orchestrator = MultiDomainOrchestrator::new()
    ///     .with_domain(lahar_id, Box::new(ForwardEulerSolver), PhysicalQuantity::concentration())
    ///     .with_domain(lake_id, Box::new(RK4Solver), PhysicalQuantity::concentration());
    /// ```
    pub fn with_domain(
        mut self,
        domain_id: DomainId,
        solver: Box<dyn SteppableSolver>,
        quantity: PhysicalQuantity,
    ) -> Self {
        self.solvers.insert(domain_id.clone(), solver);
        self.quantities.insert(domain_id, quantity);
        self
    }

    /// Runs the orchestrated simulation and returns the collected states.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::InvalidDomain` if any domain in `scenario` has no
    ///   registered solver/quantity, if `scenario` has no domains, or if
    ///   `dt`/`t_end` are invalid.
    /// - `OxiflowError::InvalidDomain` if `config.time.step_control` is not
    ///   `StepControl::Fixed` ([DA-031](https://github.com/biface/oxiflow/issues/82) v1 scope).
    pub fn run(
        &self,
        scenario: &Scenario,
        config: &OrchestratorConfig,
    ) -> Result<MultiDomainSimulationResult, OxiflowError> {
        scenario.validate()?;

        if scenario.n_domains() == 0 {
            return Err(OxiflowError::InvalidDomain(
                "scenario has no domains".into(),
            ));
        }
        for domain in scenario.domains() {
            if !self.solvers.contains_key(&domain.id) {
                return Err(OxiflowError::InvalidDomain(format!(
                    "no SteppableSolver registered for domain '{}' -- call with_domain() for it",
                    domain.id
                )));
            }
        }

        let dt = match &config.time.step_control {
            StepControl::Fixed { dt } => *dt,
            _ => {
                return Err(OxiflowError::InvalidDomain(
                    "MultiDomainOrchestrator only supports StepControl::Fixed \
                     (DA-031 v1: dt synchronised across all domains)"
                        .into(),
                ))
            }
        };

        let t_end = config.time.t_end;
        let t_start = scenario.t_start;

        if dt <= 0.0 {
            return Err(OxiflowError::InvalidDomain(
                "dt must be strictly positive".into(),
            ));
        }
        if t_end <= t_start {
            return Err(OxiflowError::InvalidDomain(
                "t_end must be greater than t_start".into(),
            ));
        }

        // One shared calculator chain, built from the aggregated
        // requirements of every domain + coupling — same convention
        // `Solver::solve()` uses for the single-domain case.
        let requirements = scenario.context_requirements();
        let chain = build_calculator_chain(&requirements, &config.calculators)?;

        let n_steps = ((t_end - t_start) / dt).round() as usize;
        let save_every = config.time.save_every.unwrap_or(1);
        let capacity = n_steps / save_every + 1;

        // ── Initial state — one entry per domain ────────────────────────────
        let mut multi_state = MultiDomainState::new();
        for domain in scenario.domains() {
            let quantity = self.quantity_for(&domain.id)?;
            let mut initial = domain.model.initial_state(domain.mesh.as_ref());
            enforce_boundary_conditions(domain, &chain, &mut initial, t_start, dt)?;
            multi_state.set(domain.id.clone(), quantity, initial);
        }

        // Per-domain history buffers, sized to each domain's own solver
        // (DD-034) — empty for one-step methods (history_depth() == 0,
        // the default), populated for multi-step ones (BDF2: depth 1).
        let mut histories: HashMap<DomainId, Vec<ContextValue>> = scenario
            .domains()
            .iter()
            .map(|d| (d.id.clone(), Vec::new()))
            .collect();

        let mut states: Vec<MultiDomainState> = Vec::with_capacity(capacity);
        let mut times: Vec<f64> = Vec::with_capacity(capacity);
        states.push(multi_state.clone());
        times.push(t_start);

        // ── Time loop ────────────────────────────────────────────────────────
        for step in 0..n_steps {
            let t = t_start + (step as f64) * dt;
            let t_next = t_start + ((step + 1) as f64) * dt;

            // 1. Advance every domain by one step, each with its own
            //    solver — two-phase Jacobi split (issue tracking this
            //    consequence of DA-048/#140).
            //
            // Domains only read the pre-step (t^n) `multi_state` and never
            // see another domain's post-step value within the same
            // synchronised step, so the *values* computed below are
            // already independent (Jacobi, confirmed prior session). What
            // blocked a direct Rayon dispatch was the loop's shape, not
            // the numerics: `multi_state.set(...)` and `histories` were
            // both mutated in place, per domain, inside the same
            // iteration -- concurrent `&mut` access to either shared
            // structure is neither safe nor something Rust's aliasing
            // rules allow without a lock.
            //
            // Phase 1a computes every domain's result into its own `Vec`
            // slot -- no shared mutation during this pass, safe to
            // dispatch in parallel once the aggregate mesh volume crosses
            // `parallel_threshold()`. Phase 1b applies the collected
            // results to `multi_state`/`histories` sequentially -- cheap,
            // O(domain count), not the numerical work itself.
            let results: Vec<DomainStepResult> = self.compute_domain_steps(
                scenario,
                &multi_state,
                &histories,
                &chain,
                t,
                dt,
                t_next,
            )?;

            for result in results {
                if result.history_depth > 0 {
                    if let Some(entry) = result.history_entry {
                        let hist = histories.get_mut(&result.domain_id).unwrap();
                        hist.insert(0, entry);
                        hist.truncate(result.history_depth);
                    }
                }
                multi_state.set(result.domain_id, result.quantity, result.next_state);
            }

            // 2. Exchange state across every coupling interface, in
            //    declaration order -- each operator sees the result of the
            //    previous one, and so do the values of its context.
            for coupling in scenario.couplings() {
                let ctx = self.coupling_context(
                    scenario,
                    coupling.as_ref(),
                    &multi_state,
                    &chain,
                    t_next,
                    dt,
                )?;
                multi_state = coupling.apply(&multi_state, &ctx, coupling.interface())?;
            }

            // 3. Guard against divergence across all domains.
            for domain in scenario.domains() {
                let quantity = self.quantity_for(&domain.id)?;
                if let Some(value) = multi_state.get(&domain.id, &quantity) {
                    check_finite(value, t_next)?;
                }
            }

            if (step + 1) % save_every == 0 {
                states.push(multi_state.clone());
                times.push(t_next);
            }
        }

        Ok(MultiDomainSimulationResult {
            states,
            times,
            n_steps,
        })
    }

    /// Looks up the registered quantity for `domain_id`.
    fn quantity_for(&self, domain_id: &DomainId) -> Result<PhysicalQuantity, OxiflowError> {
        self.quantities.get(domain_id).cloned().ok_or_else(|| {
            OxiflowError::InvalidDomain(format!(
                "no PhysicalQuantity key registered for domain '{domain_id}' -- call with_domain() for it"
            ))
        })
    }

    /// Borrows the state of `domain_id` in `multi_state`, under its
    /// registered quantity.
    fn domain_state<'a>(
        &self,
        multi_state: &'a MultiDomainState,
        domain_id: &DomainId,
    ) -> Result<&'a ContextValue, OxiflowError> {
        let quantity = self.quantity_for(domain_id)?;
        multi_state.get(domain_id, &quantity).ok_or_else(|| {
            OxiflowError::InvalidDomain(format!(
                "domain '{domain_id}' has no state for its registered quantity"
            ))
        })
    }

    /// Builds the context of `coupling` at time `t`, step `dt`: on each side
    /// of its interface, the supports of that domain and the variables it requires computed on that
    /// domain's current state in `multi_state` ([DA-011](https://github.com/biface/oxiflow/issues/11) amendment 1,
    /// [#231](https://github.com/biface/oxiflow/issues/231)).
    fn coupling_context(
        &self,
        scenario: &Scenario,
        coupling: &dyn CouplingOperator,
        multi_state: &MultiDomainState,
        chain: &[&dyn ContextCalculator],
        t: f64,
        dt: f64,
    ) -> Result<CouplingContext, OxiflowError> {
        let requirements = coupling.required_variables();
        let interface = coupling.interface();
        let side = |domain_id: &DomainId| {
            let domain = scenario.domain(domain_id)?;
            let state = self.domain_state(multi_state, domain_id)?;
            context_for(domain, requirements.clone(), chain, state, t, dt)
        };
        Ok(CouplingContext::from_sides(
            side(interface.source())?,
            side(interface.target())?,
        ))
    }

    /// Phase 1a: computes every domain's next state, independently, and
    /// applies its boundary conditions at `t_next` ([DD-070](https://github.com/biface/oxiflow/issues/200)).
    ///
    /// Reads only the pre-step `multi_state`/`histories` (both taken by
    /// shared reference) and writes nothing -- results are collected into
    /// a `Vec`, one domain-local slot each, for [`run`](Self::run)'s
    /// Phase 1b to apply sequentially. Dispatched through Rayon once the
    /// aggregate mesh volume (`Σ domain.mesh.n_dof()`) reaches
    /// `parallel_threshold` (`parallel` feature); a plain
    /// sequential loop otherwise, and always without the `parallel`
    /// feature.
    ///
    /// Errors from different domains may surface in a different order
    /// than the sequential path when run in parallel (Rayon's `collect`
    /// returns *an* error, not necessarily the first domain's in
    /// iteration order) -- domains are independent within a step, so
    /// which one's error is reported first does not change whether the
    /// step as a whole fails.
    ///
    /// `dt` and `t_next` are both passed, rather than `t_next` recomputed as
    /// `t + dt`: the step uses `dt` as before, and the boundary conditions
    /// are applied at the very time the state is saved with.
    #[allow(clippy::too_many_arguments)]
    fn compute_domain_steps(
        &self,
        scenario: &Scenario,
        multi_state: &MultiDomainState,
        histories: &HashMap<DomainId, Vec<ContextValue>>,
        chain: &[&dyn ContextCalculator],
        t: f64,
        dt: f64,
        t_next: f64,
    ) -> Result<Vec<DomainStepResult>, OxiflowError> {
        let compute_one = |domain: &Domain| -> Result<DomainStepResult, OxiflowError> {
            let quantity = self.quantity_for(&domain.id)?;
            let solver = &self.solvers[&domain.id];

            let mut state = self.domain_state(multi_state, &domain.id)?.clone();

            let mut next_state = {
                let history = &histories[&domain.id];
                solver.step(domain, chain, &mut state, history, t, dt)?
            };
            // Each domain's state satisfies its boundary conditions before
            // the coupling exchange (DD-070, #200).
            enforce_boundary_conditions(domain, chain, &mut next_state, t_next, dt)?;

            // `state` was mutated in-place by BC application inside
            // `step()` above -- carry *that* corrected u^n forward for
            // history (depth-capped per the solver's own declared need),
            // not the pre-correction value.
            let depth = solver.history_depth();
            let history_entry = if depth > 0 { Some(state) } else { None };

            Ok(DomainStepResult {
                domain_id: domain.id.clone(),
                quantity,
                next_state,
                history_entry,
                history_depth: depth,
            })
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;

            let total_dof: usize = scenario.domains().iter().map(|d| d.mesh.n_dof()).sum();
            if total_dof >= self.parallel_threshold() {
                return scenario
                    .domains()
                    .par_iter()
                    .map(compute_one)
                    .collect::<Result<Vec<_>, _>>();
            }
        }

        scenario
            .domains()
            .iter()
            .map(compute_one)
            .collect::<Result<Vec<_>, _>>()
    }
}

/// One domain's Phase-1 result, collected by
/// [`MultiDomainOrchestrator::compute_domain_steps`] for the sequential
/// apply pass in [`MultiDomainOrchestrator::run`].
struct DomainStepResult {
    domain_id: DomainId,
    quantity: PhysicalQuantity,
    next_state: ContextValue,
    /// `Some(corrected_state)` when the solver's `history_depth() > 0` --
    /// the state `solver.step()` mutated in place via boundary-condition
    /// application, to push into `histories`.
    history_entry: Option<ContextValue>,
    history_depth: usize,
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::value::ContextValue;
    use crate::context::variable::ContextVariable;
    use crate::coupling::{CouplingOperator, Interface};
    use crate::mesh::{Mesh, UniformGrid1D};
    use crate::model::traits::RequiresContext;
    use crate::model::{ExponentialDecay, ZeroDerivative};
    use crate::solver::methods::{ForwardEulerSolver, RK4Solver};
    use crate::solver::scenario::Domain;

    // ── Fixtures ──────────────────────────────────────────────────────────────

    /// Transfers a fixed fraction of the source domain's field to the
    /// target domain at every call -- counts invocations for assertions.
    #[derive(Debug)]
    struct CountingMassTransfer {
        alpha: f64,
        interface: Interface,
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl RequiresContext for CountingMassTransfer {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![]
        }
    }

    impl CouplingOperator for CountingMassTransfer {
        fn apply(
            &self,
            states: &MultiDomainState,
            _ctx: &CouplingContext,
            interface: &Interface,
        ) -> Result<MultiDomainState, OxiflowError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);

            let quantity = PhysicalQuantity::concentration();
            let source = states
                .get(interface.source(), &quantity)
                .ok_or_else(|| OxiflowError::InvalidDomain("missing source field".into()))?
                .as_scalar_field()?;
            let transferred = source.map(|v| self.alpha * v);

            let mut result = states.clone();
            result.set(
                interface.target().clone(),
                quantity,
                ContextValue::ScalarField(transferred),
            );
            Ok(result)
        }

        fn interface(&self) -> &Interface {
            &self.interface
        }
    }

    fn source_id() -> DomainId {
        DomainId::new("source")
    }
    fn target_id() -> DomainId {
        DomainId::new("target")
    }

    fn make_mesh(n: usize) -> Box<dyn Mesh> {
        Box::new(UniformGrid1D::new(n, 0.0, 1.0).unwrap())
    }

    fn make_scenario() -> (Scenario, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        let source = Domain::new(
            source_id(),
            Box::new(ExponentialDecay { lambda: 0.5 }),
            make_mesh(3),
        );
        let target = Domain::new(
            target_id(),
            Box::new(ZeroDerivative { initial: 0.0 }),
            make_mesh(3),
        );
        let interface = Interface::new(source_id(), target_id());
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let coupling = Box::new(CountingMassTransfer {
            alpha: 0.1,
            interface,
            calls: calls.clone(),
        });
        let scenario = Scenario::multi(vec![source, target])
            .unwrap()
            .with_coupling(coupling);
        (scenario, calls)
    }

    fn make_config(t_end: f64, dt: f64) -> OrchestratorConfig {
        OrchestratorConfig::new(TimeConfiguration::new(t_end, StepControl::Fixed { dt }))
    }

    // ── Basic execution ────────────────────────────────────────────────────────

    #[test]
    fn run_end_to_end_two_domains() {
        let (scenario, _calls) = make_scenario();
        let orchestrator = MultiDomainOrchestrator::new()
            .with_domain(
                source_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_domain(
                target_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            );

        let result = orchestrator.run(&scenario, &make_config(1.0, 0.1)).unwrap();
        assert_eq!(result.n_steps, 10);
        assert!(!result.is_empty());
    }

    #[test]
    fn missing_solver_registration_returns_error() {
        let (scenario, _calls) = make_scenario();
        // Only "source" registered -- "target" is missing.
        let orchestrator = MultiDomainOrchestrator::new().with_domain(
            source_id(),
            Box::new(ForwardEulerSolver),
            PhysicalQuantity::concentration(),
        );

        let err = orchestrator
            .run(&scenario, &make_config(1.0, 0.1))
            .unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(_)));
    }

    #[test]
    fn adaptive_step_control_returns_error() {
        let (scenario, _calls) = make_scenario();
        let orchestrator = MultiDomainOrchestrator::new()
            .with_domain(
                source_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_domain(
                target_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            );

        let config = OrchestratorConfig::new(TimeConfiguration::new(
            1.0,
            StepControl::Adaptive {
                dt_init: 0.1,
                dt_min: 1e-6,
                dt_max: 1.0,
                rtol: 1e-6,
                atol: 1e-9,
            },
        ));

        let err = orchestrator.run(&scenario, &config).unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(_)));
    }

    // ── Coupling invocation ─────────────────────────────────────────────────────

    #[test]
    fn coupling_invoked_exactly_once_per_step() {
        let (scenario, calls) = make_scenario();
        let orchestrator = MultiDomainOrchestrator::new()
            .with_domain(
                source_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_domain(
                target_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            );

        let result = orchestrator.run(&scenario, &make_config(0.5, 0.1)).unwrap();
        assert_eq!(result.n_steps, 5);

        // 5 steps -> exactly 5 invocations, not 0 (never called) and not
        // more (e.g. accidentally invoked once per domain per step).
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 5);

        // Cross-check via effect: target received non-zero mass, which
        // only the coupling (never the passive model itself, zero derivative)
        // can produce.
        let final_state = result.states.last().unwrap();
        let target_field = final_state
            .get(&target_id(), &PhysicalQuantity::concentration())
            .unwrap()
            .as_scalar_field()
            .unwrap();
        assert!(target_field.iter().all(|v| *v > 0.0));
    }

    // ── Coupling context (DA-011 amendment 1, #231) ──────────────────────────────

    /// Requires the gradient of the state and records, at each call, its
    /// value at node 1 on the source side and on the target side; returns
    /// the state unchanged.
    struct SlopeProbe {
        interface: Interface,
        seen: std::sync::Arc<std::sync::Mutex<Vec<(f64, f64)>>>,
    }

    impl RequiresContext for SlopeProbe {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![ContextVariable::SpatialGradient {
                dimension: 0,
                component: None,
            }]
        }
    }

    impl CouplingOperator for SlopeProbe {
        fn apply(
            &self,
            states: &MultiDomainState,
            ctx: &CouplingContext,
            _interface: &Interface,
        ) -> Result<MultiDomainState, OxiflowError> {
            let source = ctx.source().gradient(0)?[1];
            let target = ctx.target().gradient(0)?[1];
            self.seen.lock().unwrap().push((source, target));
            Ok(states.clone())
        }

        fn interface(&self) -> &Interface {
            &self.interface
        }
    }

    #[test]
    fn coupling_reads_its_requirements_on_each_side_after_the_previous_coupling() {
        use crate::context::calculators::{FDGradientCalculator, FDScheme};
        use crate::model::PrescribedInitialState;
        use std::sync::{Arc, Mutex};

        // Three nodes on [0, 1]: dx = 0.5. Both domains keep their state
        // (zero derivative); the source holds u = 2x, slope 2, the target
        // u = 6x, slope 6.
        let linear = |slope: f64| {
            let state = ContextValue::ScalarField(nalgebra::DVector::from_vec(vec![
                0.0,
                0.5 * slope,
                slope,
            ]));
            Box::new(PrescribedInitialState::new(
                Box::new(ZeroDerivative { initial: 0.0 }),
                state,
            ))
        };
        let interface = Interface::new(source_id(), target_id());
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        // The transfer runs first and writes 0.1 * source into the target:
        // the probe must see the target slope it returns, 0.2, not 6.
        let scenario = Scenario::multi(vec![
            Domain::new(source_id(), linear(2.0), make_mesh(3)),
            Domain::new(target_id(), linear(6.0), make_mesh(3)),
        ])
        .unwrap()
        .with_coupling(Box::new(CountingMassTransfer {
            alpha: 0.1,
            interface: interface.clone(),
            calls,
        }))
        .with_coupling(Box::new(SlopeProbe {
            interface,
            seen: seen.clone(),
        }));

        let mesh: Arc<dyn Mesh> = Arc::new(UniformGrid1D::new(3, 0.0, 1.0).unwrap());
        let config = make_config(0.2, 0.1).with_calculator(Box::new(FDGradientCalculator::new(
            mesh,
            0,
            None,
            FDScheme::Central,
        )));
        let orchestrator = MultiDomainOrchestrator::new()
            .with_domain(
                source_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_domain(
                target_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            );
        orchestrator.run(&scenario, &config).unwrap();

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        for &(source, target) in seen.iter() {
            assert!((source - 2.0).abs() < 1e-12, "source slope {source}");
            assert!((target - 0.2).abs() < 1e-12, "target slope {target}");
        }
    }

    #[test]
    fn coupling_context_carries_the_time_of_the_exchange() {
        let (scenario, _calls) = make_scenario();
        let orchestrator = MultiDomainOrchestrator::new()
            .with_domain(
                source_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_domain(
                target_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            );
        let mut multi_state = MultiDomainState::new();
        for id in [source_id(), target_id()] {
            multi_state.set(
                id,
                PhysicalQuantity::concentration(),
                ContextValue::ScalarField(nalgebra::DVector::zeros(3)),
            );
        }
        let coupling = &scenario.couplings()[0];
        let ctx = orchestrator
            .coupling_context(&scenario, coupling.as_ref(), &multi_state, &[], 0.3, 0.1)
            .unwrap();
        assert_eq!(ctx.time(), 0.3);
        assert_eq!(ctx.time_step(), 0.1);
        assert_eq!(ctx.target().time(), 0.3);

        // Each side holds the supports of its own domain.
        for (side, id) in [(ctx.source(), source_id()), (ctx.target(), target_id())] {
            let mesh = side.supports().unwrap().mesh();
            assert!(std::sync::Arc::ptr_eq(
                mesh,
                &scenario.domain(&id).unwrap().mesh
            ));
        }
        assert!(scenario.domain(&DomainId::new("absent")).is_err());
    }

    // ── Mixed integrators per domain ─────────────────────────────────────────────

    #[test]
    fn domains_may_use_different_integrators() {
        let (scenario, _calls) = make_scenario();
        let orchestrator = MultiDomainOrchestrator::new()
            .with_domain(
                source_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_domain(
                target_id(),
                Box::new(RK4Solver),
                PhysicalQuantity::concentration(),
            );

        let result = orchestrator.run(&scenario, &make_config(1.0, 0.1)).unwrap();
        assert_eq!(result.n_steps, 10);
        assert!(!result.is_empty());
    }

    // ── Result accessors ────────────────────────────────────────────────────────

    #[test]
    fn result_t_final() {
        let (scenario, _calls) = make_scenario();
        let orchestrator = MultiDomainOrchestrator::new()
            .with_domain(
                source_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_domain(
                target_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            );

        let result = orchestrator.run(&scenario, &make_config(1.0, 0.1)).unwrap();
        assert!((result.t_final().unwrap() - 1.0).abs() < 1e-9);
    }

    // ── Phase 1 two-phase split (parallel feature) ────────────────────────────────

    /// Forcing the Rayon path (via a threshold of `1`, always crossed)
    /// must produce results identical to the sequential path -- the
    /// two-phase split changes *how* Phase 1 computes, never *what* it
    /// computes (Jacobi: domains are already independent within a step).
    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_dispatch_matches_sequential_results() {
        let (scenario, _calls) = make_scenario();

        let sequential = MultiDomainOrchestrator::new()
            .with_domain(
                source_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_domain(
                target_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            );
        // Default threshold is `5_000` (see `default_parallel_threshold`)
        // -- this scenario's aggregate volume (2 domains x 3 dof = 6)
        // stays far below it, exercising the sequential path.
        let sequential_result = sequential.run(&scenario, &make_config(1.0, 0.1)).unwrap();

        let parallel = MultiDomainOrchestrator::new()
            .with_domain(
                source_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_domain(
                target_id(),
                Box::new(ForwardEulerSolver),
                PhysicalQuantity::concentration(),
            )
            .with_parallel_threshold(1);
        let parallel_result = parallel.run(&scenario, &make_config(1.0, 0.1)).unwrap();

        assert_eq!(sequential_result.n_steps, parallel_result.n_steps);
        assert_eq!(sequential_result.len(), parallel_result.len());

        let quantity = PhysicalQuantity::concentration();
        for (seq_state, par_state) in sequential_result
            .states
            .iter()
            .zip(parallel_result.states.iter())
        {
            for id in [source_id(), target_id()] {
                assert_eq!(
                    seq_state.get(&id, &quantity),
                    par_state.get(&id, &quantity),
                    "domain '{id}' diverged between sequential and parallel dispatch"
                );
            }
        }
    }

    /// A threshold of `1` is always crossed by any non-empty scenario --
    /// confirms the accessor round-trips through `with_parallel_threshold`
    /// rather than exercising dispatch behaviour (covered above).
    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_threshold_accessor_reports_configured_value() {
        let orchestrator = MultiDomainOrchestrator::new().with_parallel_threshold(7);
        assert_eq!(orchestrator.parallel_threshold(), 7);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_threshold_defaults_to_five_thousand() {
        let orchestrator = MultiDomainOrchestrator::new();
        assert_eq!(orchestrator.parallel_threshold(), 5_000);
    }
}
