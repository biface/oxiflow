//! # Module `solver::config`
//!
//! Solving configuration — `SolverConfiguration` (HOW pole, [DA-021](https://github.com/biface/oxiflow/issues/58), issue [#32](https://github.com/biface/oxiflow/issues/32)).
//!
//! ## Design
//!
//! `dt: f64` is never exposed directly in the public API. Instead, `StepControl`
//! encapsulates both fixed-step and adaptive-step strategies. `TimeConfiguration`
//! groups all temporal parameters. This avoided the breaking change that would
//! have occurred at J4, when the adaptive integrator (DoPri45) arrived ([DA-021](https://github.com/biface/oxiflow/issues/58)).

use crate::context::calculator::ContextCalculator;
use crate::context::error::OxiflowError;

// ── StepControl ───────────────────────────────────────────────────────────────

/// Time step control strategy.
///
/// `Fixed` exists since J1. `Adaptive` was added at J4 as a new variant,
/// without breaking J1/J2 code; only `DoPri45Solver` accepts it.
///
/// # Examples
///
/// ```rust
/// use oxiflow::solver::config::StepControl;
///
/// let fixed = StepControl::Fixed { dt: 0.01 };
/// assert_eq!(fixed.dt_initial(), 0.01);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StepControl {
    /// Fixed time step — J1.
    ///
    /// With an advective term, an explicit method needs a Courant number
    /// of at most 1,
    ///
    /// $$C = \frac{s \cdot \Delta t}{\Delta x} \leq 1$$
    ///
    /// with `s` the wave speed the model declares and `Δx` the
    /// characteristic length of the mesh; forward Euler and RK4 refuse a
    /// larger step ([DA-073](https://github.com/biface/oxiflow/issues/229)). The implicit methods have no such limit.
    Fixed {
        /// Time step size.
        dt: f64,
    },

    /// Adaptive step-size control — J4 (DoPri45, [DA-021](https://github.com/biface/oxiflow/issues/58)).
    ///
    /// The integrator adjusts $\Delta t$ to keep the local truncation error
    /// within the tolerance band:
    ///
    /// $$\| e \| \leq \text{atol} + \text{rtol} \cdot \| u \|$$
    Adaptive {
        /// Initial time step guess.
        dt_init: f64,
        /// Minimum allowed time step — `OxiflowError::SolverDivergence` if reached.
        dt_min: f64,
        /// Maximum allowed time step.
        dt_max: f64,
        /// Relative tolerance.
        rtol: f64,
        /// Absolute tolerance.
        atol: f64,
    },
}

impl StepControl {
    /// Returns the initial `dt` regardless of strategy.
    pub fn dt_initial(&self) -> f64 {
        match self {
            Self::Fixed { dt } => *dt,
            Self::Adaptive { dt_init, .. } => *dt_init,
        }
    }

    /// Returns `true` if this is a fixed step strategy.
    pub fn is_fixed(&self) -> bool {
        matches!(self, Self::Fixed { .. })
    }

    /// Returns `true` if this is an adaptive step strategy.
    pub fn is_adaptive(&self) -> bool {
        matches!(self, Self::Adaptive { .. })
    }
}

// ── IntegratorKind ────────────────────────────────────────────────────────────

/// Temporal integration method.
///
/// `Euler` is active since J1; `RK4`, `BackwardEuler`, `CrankNicolson`,
/// `BDF2`, `DoPri45`, `Imex` since J4 ([#41](https://github.com/biface/oxiflow/issues/41), [#43](https://github.com/biface/oxiflow/issues/43), [#44](https://github.com/biface/oxiflow/issues/44), [#42](https://github.com/biface/oxiflow/issues/42), [#45](https://github.com/biface/oxiflow/issues/45)).
///
/// # Examples
///
/// ```rust
/// use oxiflow::solver::config::IntegratorKind;
///
/// let method = IntegratorKind::Euler;
/// assert!(method.is_explicit());
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IntegratorKind {
    /// Forward Euler — explicit, 1st order — J1.
    Euler,
    /// Runge-Kutta 4 — explicit, 4th order — J4 ([#41](https://github.com/biface/oxiflow/issues/41)).
    RK4,
    /// Backward Euler — implicit, 1st order — J4 ([#43](https://github.com/biface/oxiflow/issues/43), [DT-013](https://github.com/biface/oxiflow/issues/13), [DD-033](https://github.com/biface/oxiflow/issues/86)).
    BackwardEuler,
    /// Crank-Nicolson — semi-implicit, 2nd order — J4 ([#43](https://github.com/biface/oxiflow/issues/43), [DT-013](https://github.com/biface/oxiflow/issues/13), [DD-033](https://github.com/biface/oxiflow/issues/86)).
    CrankNicolson,
    /// BDF2 — implicit multi-step, 2nd order — J4 ([#44](https://github.com/biface/oxiflow/issues/44), [DD-034](https://github.com/biface/oxiflow/issues/87)). Fixed
    /// `dt` only; see `BDF2Solver` module docs for the deferred
    /// variable-step formula.
    BDF2,
    /// Dormand-Prince DoPri45 — explicit, adaptive step, order 5 — J4
    /// ([#42](https://github.com/biface/oxiflow/issues/42), [DD-036](https://github.com/biface/oxiflow/issues/89)). `Solver` only, not `SteppableSolver` — see
    /// `DoPri45Solver` module docs.
    DoPri45,
    /// Operator splitting (Strang) — n ≥ 2 sub-models, each with its own
    /// integrator — J4 ([#45](https://github.com/biface/oxiflow/issues/45), [DA-037](https://github.com/biface/oxiflow/issues/90)). `Solver` only, not
    /// `SteppableSolver` — see `OperatorSplittingSolver` module docs.
    /// Neither purely explicit nor purely implicit — excluded from
    /// `is_explicit()`.
    Imex,
}

impl IntegratorKind {
    /// Returns `true` if the method is explicit.
    pub fn is_explicit(&self) -> bool {
        matches!(self, Self::Euler | Self::RK4 | Self::DoPri45)
    }
}

// ── TimeConfiguration ─────────────────────────────────────────────────────────

/// Temporal simulation parameters.
///
/// Groups `t_end`, step control strategy, and output frequency.
/// Decoupled from `SolverConfiguration` so that time parameters can be
/// modified independently of the integration method and calculators.
///
/// # Examples
///
/// ```rust
/// use oxiflow::solver::config::{TimeConfiguration, StepControl};
///
/// let time = TimeConfiguration::new(600.0, StepControl::Fixed { dt: 0.1 });
/// assert_eq!(time.t_end, 600.0);
/// assert_eq!(time.n_steps_estimate(), 6000);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TimeConfiguration {
    /// End time of the simulation, after its start time and finite.
    ///
    /// At a fixed step, a run takes the whole number of steps nearest to the
    /// duration divided by `dt`: if `dt` does not divide the duration, the last
    /// time differs from `t_end` by up to half a step. A run refuses a `dt` more
    /// than twice as long as the duration, for which that number is 0.
    pub t_end: f64,
    /// Step control strategy.
    pub step_control: StepControl,
    /// Save state every N steps into `SimulationResult`.
    ///
    /// `None` — save every step (default; suitable for short simulations).
    /// `Some(n)` — save every n-th step (avoids large result vectors); `n` is at
    /// least 1.
    pub save_every: Option<usize>,
}

impl TimeConfiguration {
    /// Creates a time configuration with default save frequency (every step).
    pub fn new(t_end: f64, step_control: StepControl) -> Self {
        Self {
            t_end,
            step_control,
            save_every: None,
        }
    }

    /// Sets the save frequency: every `n`-th step, `n` at least 1. A run refuses
    /// 0 before its first step, with `OxiflowError::InvalidDomain`.
    pub fn saving_every(mut self, n: usize) -> Self {
        self.save_every = Some(n);
        self
    }

    /// Estimates the number of steps for fixed step control, from a start at 0
    /// and rounded up: a run can take one step fewer.
    ///
    /// Returns 0 for adaptive step control (unknown a priori).
    pub fn n_steps_estimate(&self) -> usize {
        match &self.step_control {
            StepControl::Fixed { dt } => {
                if *dt > 0.0 {
                    (self.t_end / dt).ceil() as usize
                } else {
                    0
                }
            }
            StepControl::Adaptive { .. } => 0,
        }
    }

    /// The steps of a run from `t_start` at a fixed step, for `solver`, named
    /// in the error.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if the step control is not
    /// [`StepControl::Fixed`], if `dt` is not finite and strictly positive, if
    /// it is so long that the run would take no step, and those of
    /// [`save_interval`](Self::save_interval).
    pub(crate) fn fixed_steps(
        &self,
        t_start: f64,
        solver: &str,
    ) -> Result<FixedSteps, OxiflowError> {
        let StepControl::Fixed { dt } = self.step_control else {
            return Err(OxiflowError::InvalidDomain(format!(
                "{solver} only supports StepControl::Fixed"
            )));
        };
        if !(dt.is_finite() && dt > 0.0) {
            return Err(OxiflowError::InvalidDomain(format!(
                "dt must be finite and strictly positive, got {dt}"
            )));
        }
        let save_every = self.save_interval(t_start)?;
        let duration = self.t_end - t_start;
        let n_steps = (duration / dt).round() as usize;
        if n_steps == 0 {
            return Err(OxiflowError::InvalidDomain(format!(
                "dt must not exceed twice the duration of the run, got dt = {dt} for a \
                 duration of {duration}: no step would be taken"
            )));
        }
        Ok(FixedSteps {
            dt,
            n_steps,
            save_every,
        })
    }

    /// The number of steps from one saved state to the next, for a run from
    /// `t_start`, once the settings every step control shares are checked.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if `t_start` or `t_end` is not finite, if
    /// `t_end` is not after `t_start`, or if `save_every` is 0.
    pub(crate) fn save_interval(&self, t_start: f64) -> Result<usize, OxiflowError> {
        let t_end = self.t_end;
        if !(t_start.is_finite() && t_end.is_finite() && t_end > t_start) {
            return Err(OxiflowError::InvalidDomain(format!(
                "t_end must be finite and greater than t_start, got t_start = {t_start} and \
                 t_end = {t_end}"
            )));
        }
        match self.save_every {
            Some(0) => Err(OxiflowError::InvalidDomain(
                "save_every must be at least 1, got 0".into(),
            )),
            every => Ok(every.unwrap_or(1)),
        }
    }
}

/// The steps of a run at a fixed step, checked by
/// [`TimeConfiguration::fixed_steps`].
pub(crate) struct FixedSteps {
    /// Step size, finite and strictly positive.
    pub(crate) dt: f64,
    /// Number of steps to the end time.
    pub(crate) n_steps: usize,
    /// Number of steps from one saved state to the next, at least 1.
    pub(crate) save_every: usize,
}

impl FixedSteps {
    /// Number of states the run saves, the initial one included.
    pub(crate) fn n_saved(&self) -> usize {
        self.n_steps / self.save_every + 1
    }
}

// ── SolverConfiguration ───────────────────────────────────────────────────────

/// Solving configuration — HOW pole.
///
/// Groups the integration method, temporal parameters, and context calculators.
/// The spatial scheme (INV-2, J5) is **not** a configuration field: an FD
/// `DiscreteOperator` sits inside spatial `ContextCalculator`s, and a
/// `FluxDivergenceOperator` (FV, WENO) is wrapped by `DiscretizedModel` on
/// the WHAT side ([DA-038](https://github.com/biface/oxiflow/issues/92)).
///
/// # Serialisation
///
/// `SolverConfiguration` does not implement `serde::Serialize` / `serde::Deserialize`.
/// The `calculators` field holds `Vec<Box<dyn ContextCalculator>>` (trait objects),
/// which cannot be serialised directly. The serialisable subset of configuration
/// is captured in `SimulationSnapshot` ([DT-025](https://github.com/biface/oxiflow/issues/66) Option B, v0.6.0).
///
/// # Examples
///
/// ```rust
/// use oxiflow::solver::config::{
///     SolverConfiguration, TimeConfiguration, StepControl, IntegratorKind,
/// };
///
/// let config = SolverConfiguration::new(
///     TimeConfiguration::new(600.0, StepControl::Fixed { dt: 0.1 }),
///     IntegratorKind::Euler,
/// );
/// assert!(config.calculators.is_empty());
/// assert_eq!(config.time.t_end, 600.0);
/// ```
#[non_exhaustive]
pub struct SolverConfiguration {
    /// Temporal parameters — t_end, step control, save frequency.
    pub time: TimeConfiguration,
    /// Temporal integration method.
    pub integrator: IntegratorKind,
    /// Context variable calculators provided by the user.
    ///
    /// The solver chains these in topological order to populate `ComputeContext`
    /// at each time step, and runs those that the model and the boundary
    /// conditions declare to read, directly or through another one. Built-in calculators (Time, TimeStep) are always added
    /// automatically; only derived quantities need user-supplied calculators.
    pub calculators: Vec<Box<dyn ContextCalculator>>,
    // No `external_data` or `parallel_threshold` field: external data arrives
    // through calculators (`ExternalTabulated`, DT-027) and dispatch thresholds
    // live on the components that dispatch (DT-014, DA-048).
}

impl SolverConfiguration {
    /// Creates a new solver configuration with no user calculators.
    pub fn new(time: TimeConfiguration, integrator: IntegratorKind) -> Self {
        Self {
            time,
            integrator,
            calculators: Vec::new(),
        }
    }

    /// Adds a context calculator (builder pattern).
    pub fn with_calculator(mut self, calc: Box<dyn ContextCalculator>) -> Self {
        self.calculators.push(calc);
        self
    }

    /// Adds multiple context calculators at once.
    pub fn with_calculators(mut self, calcs: Vec<Box<dyn ContextCalculator>>) -> Self {
        self.calculators.extend(calcs);
        self
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::compute::ComputeContext;
    use crate::context::error::OxiflowError;
    use crate::context::value::ContextValue;
    use crate::context::variable::ContextVariable;
    use crate::model::traits::RequiresContext;

    // ── StepControl ───────────────────────────────────────────────────────────

    #[test]
    fn fixed_dt_initial() {
        let sc = StepControl::Fixed { dt: 0.05 };
        assert_eq!(sc.dt_initial(), 0.05);
    }

    #[test]
    fn adaptive_dt_initial() {
        let sc = StepControl::Adaptive {
            dt_init: 0.01,
            dt_min: 1e-6,
            dt_max: 1.0,
            rtol: 1e-4,
            atol: 1e-6,
        };
        assert_eq!(sc.dt_initial(), 0.01);
    }

    #[test]
    fn is_fixed_and_is_adaptive() {
        assert!(StepControl::Fixed { dt: 0.01 }.is_fixed());
        assert!(!StepControl::Fixed { dt: 0.01 }.is_adaptive());
        let adaptive = StepControl::Adaptive {
            dt_init: 0.01,
            dt_min: 1e-6,
            dt_max: 1.0,
            rtol: 1e-4,
            atol: 1e-6,
        };
        assert!(adaptive.is_adaptive());
        assert!(!adaptive.is_fixed());
    }

    // ── IntegratorKind ────────────────────────────────────────────────────────

    #[test]
    fn euler_and_rk4_are_explicit() {
        assert!(IntegratorKind::Euler.is_explicit());
        assert!(IntegratorKind::RK4.is_explicit());
    }

    #[test]
    fn dopri45_is_explicit() {
        // Dormand-Prince is an explicit RK pair -- no implicit solve,
        // unlike BackwardEuler/CrankNicolson/BDF2 below.
        assert!(IntegratorKind::DoPri45.is_explicit());
    }

    #[test]
    fn implicit_methods_are_not_explicit() {
        assert!(!IntegratorKind::BackwardEuler.is_explicit());
        assert!(!IntegratorKind::CrankNicolson.is_explicit());
        assert!(!IntegratorKind::BDF2.is_explicit());
    }

    #[test]
    fn integrator_equality() {
        assert_eq!(IntegratorKind::Euler, IntegratorKind::Euler);
        assert_ne!(IntegratorKind::Euler, IntegratorKind::RK4);
    }

    // ── TimeConfiguration ─────────────────────────────────────────────────────

    #[test]
    fn n_steps_estimate_fixed() {
        let tc = TimeConfiguration::new(10.0, StepControl::Fixed { dt: 0.01 });
        assert_eq!(tc.n_steps_estimate(), 1000);
    }

    #[test]
    fn n_steps_estimate_adaptive_is_zero() {
        let tc = TimeConfiguration::new(
            10.0,
            StepControl::Adaptive {
                dt_init: 0.01,
                dt_min: 1e-6,
                dt_max: 1.0,
                rtol: 1e-4,
                atol: 1e-6,
            },
        );
        assert_eq!(tc.n_steps_estimate(), 0);
    }

    #[test]
    fn saving_every_builder() {
        let tc = TimeConfiguration::new(100.0, StepControl::Fixed { dt: 0.1 }).saving_every(10);
        assert_eq!(tc.save_every, Some(10));
    }

    #[test]
    fn default_save_every_is_none() {
        let tc = TimeConfiguration::new(1.0, StepControl::Fixed { dt: 0.1 });
        assert_eq!(tc.save_every, None);
    }

    // ── SolverConfiguration ───────────────────────────────────────────────────

    #[test]
    fn new_config_has_no_calculators() {
        let cfg = SolverConfiguration::new(
            TimeConfiguration::new(1.0, StepControl::Fixed { dt: 0.1 }),
            IntegratorKind::Euler,
        );
        assert!(cfg.calculators.is_empty());
    }

    #[test]
    fn with_calculator_adds_to_chain() {
        #[derive(Debug)]
        struct DummyCalc;
        impl RequiresContext for DummyCalc {
            fn required_variables(&self) -> Vec<ContextVariable> {
                vec![]
            }
        }
        impl crate::context::calculator::ContextCalculator for DummyCalc {
            fn provides(&self) -> ContextVariable {
                ContextVariable::Time
            }
            fn compute(
                &self,
                _: &ContextValue,
                ctx: &ComputeContext,
            ) -> Result<ContextValue, OxiflowError> {
                Ok(ContextValue::Scalar(ctx.time()))
            }
        }

        let cfg = SolverConfiguration::new(
            TimeConfiguration::new(1.0, StepControl::Fixed { dt: 0.1 }),
            IntegratorKind::RK4,
        )
        .with_calculator(Box::new(DummyCalc));

        assert_eq!(cfg.calculators.len(), 1);
        assert_eq!(cfg.integrator, IntegratorKind::RK4);
    }

    #[test]
    fn time_configuration_accessible() {
        let cfg = SolverConfiguration::new(
            TimeConfiguration::new(600.0, StepControl::Fixed { dt: 0.5 }),
            IntegratorKind::Euler,
        );
        assert_eq!(cfg.time.t_end, 600.0);
        assert_eq!(cfg.time.step_control.dt_initial(), 0.5);
    }
}
