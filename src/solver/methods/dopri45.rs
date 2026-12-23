//! # Module `solver::methods::dopri45`
//!
//! Dormand-Prince DoPri45 — explicit, adaptive step, order 5 (local
//! extrapolation) with embedded order-4 error estimate (issue [#42](https://github.com/biface/oxiflow/issues/42)).
//!
//! ## Algorithm
//!
//! 7-stage embedded Runge-Kutta pair. The FSAL (First Same As Last)
//! property of the Dormand-Prince tableau means stage 7's evaluation
//! point **is** the 5th-order solution — no separate weighted sum needed
//! to obtain it (see `dopri45_stages` below). The 4th-order solution is
//! never computed explicitly either: only the *difference*
//! `b_i - b*_i` is needed for the error estimate.
//!
//! The coefficients are those of Dormand & Prince (1980). The tests check
//! them against the Runge-Kutta order conditions (one condition per rooted
//! tree, Butcher): the weights `b` satisfy all 17 conditions up to order
//! 5, and the embedded weights `b* = b - e` satisfy the 8 conditions up to
//! order 4 and miss order 5, as the lower-order member of an embedded pair
//! should. The row sums `sum_j a_ij = c_i` are checked as well.
//!
//! ## Step-size control ([DD-036](https://github.com/biface/oxiflow/issues/89))
//!
//! Delegates entirely to [`StepSizeController`]
//! for the accept/reject decision and the next `dt` — this file only
//! supplies the error norm input (the RK4/5 difference) and the rejection
//! retry loop. See [`super::step_control`] for the controller itself.
//!
//! ## Advective step limit ([DA-073](https://github.com/biface/oxiflow/issues/229))
//!
//! An advective term limits the step of an explicit method: with `s` the
//! largest wave speed the model declares
//! ([`PhysicalModel::max_wave_speed`](crate::model::traits::PhysicalModel::max_wave_speed))
//! and `Δx` the characteristic length of the mesh, the Courant number
//! `s·Δt/Δx` must not exceed 1, a necessary condition shared by all the
//! explicit integrators of the crate. At the start of each step the solver
//! evaluates `s` on the state, with the first stage, and shortens a trial
//! step above `Δx / s` to that value before computing the other stages,
//! instead of failing as forward Euler and RK4 do with their fixed step.
//! The first stage is then evaluated again, its context carrying the
//! shortened step.
//!
//! A shortened step is not a rejection: it is counted under the metadata
//! key `"solver.cfl_limited_steps"`, at most once per step, since a
//! rejection only shortens the step further. A count close to
//! `"solver.accepted_steps"` means that stability, not the tolerance,
//! sets the step: an implicit integrator is then likely the better
//! choice. The limit applies below `dt_min` too: `dt_min` bounds the
//! steps the controller may choose to meet the tolerance, while the limit
//! is a stability bound, and a positive one, so the run still advances.
//! A model that declares no speed is not limited; the diffusive (Fourier)
//! limit is never checked.
//!
//! ## State variants
//!
//! Stage states and the error estimate are built with the crate's linear
//! combination of states, and the error norm reads every value of the
//! state, so a `VectorField` (n nodes × d components) is advanced like a
//! `ScalarField`: all components weigh the same in the RMS norm ([#192](https://github.com/biface/oxiflow/issues/192)).
//! For a `ScalarField`, results are bit-identical to the former `DVector`
//! arithmetic.
//!
//! ## Scope — `Solver` only, not `SteppableSolver` (see discussion)
//!
//! Unlike BDF2 ([DD-034](https://github.com/biface/oxiflow/issues/87)), this solver does **not** implement
//! `SteppableSolver`. BDF2's gap (needing `u^{n-1}`) was orthogonal to
//! `dt` itself; this solver's defining feature is choosing its *own*
//! `dt` across calls, which is in direct tension with
//! `MultiDomainOrchestrator`'s v1 scope ([DA-031](https://github.com/biface/oxiflow/issues/82): `dt` synchronised across
//! domains). Making this orchestrator-compatible would mean re-opening
//! the multirate question [DA-031](https://github.com/biface/oxiflow/issues/82) already deferred — not a gap orthogonal
//! to an existing limitation, but the same one. Revisit together if
//! multirate coupling is ever tackled.
//!
//! ## Acceptance criteria mapping ([#42](https://github.com/biface/oxiflow/issues/42))
//!
//! - Step-size control within `rtol`/`atol`: enforced by
//!   `StepSizeController::accept`.
//! - `dt_min` guard -> `OxiflowError::SolverDivergence`: the rejection
//!   retry loop below bails out once the controller can no longer
//!   suggest a smaller `dt`.
//! - Accepted/rejected counts in `SimulationResult::metadata`: keys
//!   `"solver.accepted_steps"` / `"solver.rejected_steps"`, following the
//!   convention already documented on `SimulationResult`, plus
//!   `"solver.cfl_limited_steps"` for the steps shortened to the advective
//!   limit (see above).
//! - Performance comparable to fixed-step RK4 on non-stiff problems: not
//!   benchmarked here (no compiler in this environment) — worth checking
//!   once this runs for real.

use std::collections::HashMap;

use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::context::ContextCalculator;
use crate::solver::chain::build_calculator_chain;
use crate::solver::config::StepControl;
use crate::solver::initialisation::initial_state;
use crate::solver::methods::step_control::StepSizeController;
use crate::solver::methods::{
    check_finite, divergence_snapshot, enforce_boundary_conditions, evaluate_derivative,
    evaluate_derivative_and_step_limit,
};
use crate::solver::scenario::{Domain, Scenario};
use crate::solver::{SimulationResult, Solver, SolverConfiguration};

// ── Dormand-Prince Butcher tableau ──────────────────────────────────────────────

const C2: f64 = 1.0 / 5.0;
const C3: f64 = 3.0 / 10.0;
const C4: f64 = 4.0 / 5.0;
const C5: f64 = 8.0 / 9.0;
const C6: f64 = 1.0;
const C7: f64 = 1.0;

const A21: f64 = 1.0 / 5.0;

const A31: f64 = 3.0 / 40.0;
const A32: f64 = 9.0 / 40.0;

const A41: f64 = 44.0 / 45.0;
const A42: f64 = -56.0 / 15.0;
const A43: f64 = 32.0 / 9.0;

const A51: f64 = 19372.0 / 6561.0;
const A52: f64 = -25360.0 / 2187.0;
const A53: f64 = 64448.0 / 6561.0;
const A54: f64 = -212.0 / 729.0;

const A61: f64 = 9017.0 / 3168.0;
const A62: f64 = -355.0 / 33.0;
const A63: f64 = 46732.0 / 5247.0;
const A64: f64 = 49.0 / 176.0;
const A65: f64 = -5103.0 / 18656.0;

const A71: f64 = 35.0 / 384.0;
// A72 = 0.0 -- the k2 term drops out of the stage-7 (and 5th-order
// solution) combination entirely.
const A73: f64 = 500.0 / 1113.0;
const A74: f64 = 125.0 / 192.0;
const A75: f64 = -2187.0 / 6784.0;
const A76: f64 = 11.0 / 84.0;

/// Error weights `b_i - b*_i` (5th-order minus 4th-order), from the
/// published tableau (see the module docs for how they are checked).
const E1: f64 = 71.0 / 57600.0;
const E2: f64 = 0.0;
const E3: f64 = -71.0 / 16695.0;
const E4: f64 = 71.0 / 1920.0;
const E5: f64 = -17253.0 / 339200.0;
const E6: f64 = 22.0 / 525.0;
const E7: f64 = -1.0 / 40.0;

/// Order of the embedded (lower-order) error estimator -- used by the
/// step-size controller's exponents ([DD-036](https://github.com/biface/oxiflow/issues/89)).
const ERROR_ESTIMATOR_ORDER: f64 = 4.0;

/// Safety guard against an infinite rejection loop on a single step --
/// the controller-driven `dt`-shrink should converge well before this in
/// any well-posed problem; hitting it means tolerance genuinely cannot be
/// satisfied (acceptance criterion, [#42](https://github.com/biface/oxiflow/issues/42)).
const MAX_REJECTIONS_PER_STEP: usize = 50;

/// Dormand-Prince DoPri45 solver — explicit, adaptive step.
///
/// See [module docs](self) for the algorithm, the step-size controller
/// delegation, and why this implements `Solver` only (not
/// `SteppableSolver`).
pub struct DoPri45Solver;

impl Solver for DoPri45Solver {
    fn solve(
        &self,
        scenario: &Scenario,
        config: &SolverConfiguration,
    ) -> Result<SimulationResult, OxiflowError> {
        scenario.check_structure()?;
        let domain = scenario.single_domain()?;
        let mut u = initial_state(domain, scenario.t_start)?;

        let (dt_init, dt_min, dt_max, rtol, atol) = match &config.time.step_control {
            StepControl::Adaptive {
                dt_init,
                dt_min,
                dt_max,
                rtol,
                atol,
            } => (*dt_init, *dt_min, *dt_max, *rtol, *atol),
            _ => {
                return Err(OxiflowError::InvalidDomain(
                    "DoPri45Solver only supports StepControl::Adaptive".into(),
                ))
            }
        };

        let t_end = config.time.t_end;
        let t_start = scenario.t_start;

        if dt_init <= 0.0 || dt_min <= 0.0 || dt_max < dt_min {
            return Err(OxiflowError::InvalidDomain(
                "dt_init and dt_min must be strictly positive, and dt_max >= dt_min".into(),
            ));
        }
        if t_end <= t_start {
            return Err(OxiflowError::InvalidDomain(
                "t_end must be greater than t_start".into(),
            ));
        }

        let requirements = scenario.context_requirements();
        let chain = build_calculator_chain(&requirements, &config.calculators)?;

        self.complete_initial_state(domain, &mut u, t_start)?;
        enforce_boundary_conditions(domain, &chain, &mut u, t_start, dt_init)?;
        let mut t = t_start;
        let mut dt = dt_init;

        let mut controller =
            StepSizeController::new(rtol, atol, dt_min, dt_max, ERROR_ESTIMATOR_ORDER);

        // `save_every` counts *accepted* steps -- there's no fixed total
        // step count to divide by here, unlike `solve_fixed_step`.
        let save_every = config.time.save_every.unwrap_or(1);
        let mut accepted_since_save = 0usize;

        let mut states: Vec<ContextValue> = vec![u.clone()];
        let mut times: Vec<f64> = vec![t_start];

        let mut accepted_steps = 0usize;
        let mut rejected_steps = 0usize;
        let mut cfl_limited_steps = 0usize;

        // Small tolerance against floating-point accumulation in `t`
        // (unavoidable here, unlike the fixed-step solvers: `dt` varies,
        // so there's no `t_start + step * dt` closed form to fall back
        // on -- see euler.rs's module docs for that fix, which doesn't
        // apply to variable-step methods).
        while t < t_end - 1e-12 {
            let mut local_dt = dt.min(t_end - t);
            let mut rejections_this_step = 0usize;

            // First stage of the first attempt, with the advective step
            // limit of the state at the start of the step, from the same
            // context (DA-073). A trial step above the limit is shortened
            // to it before the other stages; k1 is then evaluated again,
            // since the context it was computed in carried the longer step.
            // The limit holds for every attempt of this step: u and t do
            // not change, and a rejection only shortens the step further.
            let mut attempt_state = u.clone();
            let (mut k1, limit) = evaluate_derivative_and_step_limit(
                domain,
                &chain,
                &mut attempt_state,
                t,
                local_dt,
            )?;
            if let Some(dt_cfl) = limit {
                if local_dt > dt_cfl {
                    local_dt = dt_cfl;
                    cfl_limited_steps += 1;
                    attempt_state = u.clone();
                    k1 = evaluate_derivative(domain, &chain, &mut attempt_state, t, local_dt)?;
                }
            }

            loop {
                let (y5, error) = dopri45_stages(domain, &chain, &attempt_state, &k1, t, local_dt)?;

                let error_norm = controller.state_error_norm(&error, &y5)?;

                if controller.accept(error_norm) {
                    u = y5;
                    t += local_dt;
                    // Saved states satisfy the boundary conditions (DD-070).
                    enforce_boundary_conditions(domain, &chain, &mut u, t, local_dt)?;
                    accepted_steps += 1;
                    accepted_since_save += 1;

                    if let Err(e) = check_finite(&u, t) {
                        self.on_divergence(&divergence_snapshot(
                            config,
                            &u,
                            t,
                            accepted_steps,
                            e.to_string(),
                            &states,
                            &times,
                        ));
                        return Err(e);
                    }

                    dt = controller.next_dt(local_dt, error_norm);

                    if accepted_since_save >= save_every {
                        states.push(u.clone());
                        times.push(t);
                        accepted_since_save = 0;
                    }
                    break;
                }

                rejected_steps += 1;
                rejections_this_step += 1;
                let suggested = controller.next_dt(local_dt, error_norm);

                if rejections_this_step >= MAX_REJECTIONS_PER_STEP
                    || suggested <= controller.dt_min()
                {
                    let reason = format!(
                        "step rejected {rejections_this_step} times in a row; cannot \
                         satisfy rtol/atol even at dt_min={}",
                        controller.dt_min()
                    );
                    self.on_divergence(&divergence_snapshot(
                        config,
                        &u,
                        t,
                        accepted_steps,
                        reason.clone(),
                        &states,
                        &times,
                    ));
                    return Err(OxiflowError::SolverDivergence { time: t, reason });
                }

                local_dt = suggested;
                attempt_state = u.clone();
                k1 = evaluate_derivative(domain, &chain, &mut attempt_state, t, local_dt)?;
            }
        }

        let mut metadata = HashMap::new();
        metadata.insert("solver.accepted_steps".to_string(), accepted_steps as f64);
        metadata.insert("solver.rejected_steps".to_string(), rejected_steps as f64);
        metadata.insert(
            "solver.cfl_limited_steps".to_string(),
            cfl_limited_steps as f64,
        );

        Ok(SimulationResult {
            states,
            times,
            n_steps: accepted_steps,
            metadata,
        })
    }
}

/// Computes the Dormand-Prince stages 2 to 7 from `state` and its first
/// stage `k1`, and returns `(y_5th_order, error_estimate)`, both of the
/// same variant as `state` (`ScalarField` or `VectorField`, [#192](https://github.com/biface/oxiflow/issues/192)).
///
/// `state` (`u^n`) and `k1` come from the caller, which evaluates the first
/// stage itself, together with the advective step limit ([DA-073](https://github.com/biface/oxiflow/issues/229)):
/// `state` is the state that evaluation corrected in-place by boundary
/// condition application, same contract as every other solver in this crate
/// (see [`evaluate_derivative`]). Every stage state is `u + dt Σ aᵢⱼ kⱼ`
/// and the error is `dt Σ eᵢ kᵢ`, accumulated term by term in the order
/// below: for a `ScalarField`, results are bit-identical to the former
/// `DVector` expressions.
fn dopri45_stages(
    domain: &Domain,
    chain: &[&dyn ContextCalculator],
    state: &ContextValue,
    k1: &ContextValue,
    t: f64,
    dt: f64,
) -> Result<(ContextValue, ContextValue), OxiflowError> {
    let u = state;

    // Stage 2.
    let mut s2 = u.linear_combination(&[(dt * A21, k1)])?;
    let k2 = evaluate_derivative(domain, chain, &mut s2, t + C2 * dt, dt)?;

    // Stage 3.
    let mut s3 = u.linear_combination(&[(dt * A31, k1), (dt * A32, &k2)])?;
    let k3 = evaluate_derivative(domain, chain, &mut s3, t + C3 * dt, dt)?;

    // Stage 4.
    let mut s4 = u.linear_combination(&[(dt * A41, k1), (dt * A42, &k2), (dt * A43, &k3)])?;
    let k4 = evaluate_derivative(domain, chain, &mut s4, t + C4 * dt, dt)?;

    // Stage 5.
    let mut s5 = u.linear_combination(&[
        (dt * A51, k1),
        (dt * A52, &k2),
        (dt * A53, &k3),
        (dt * A54, &k4),
    ])?;
    let k5 = evaluate_derivative(domain, chain, &mut s5, t + C5 * dt, dt)?;

    // Stage 6.
    let mut s6 = u.linear_combination(&[
        (dt * A61, k1),
        (dt * A62, &k2),
        (dt * A63, &k3),
        (dt * A64, &k4),
        (dt * A65, &k5),
    ])?;
    let k6 = evaluate_derivative(domain, chain, &mut s6, t + C6 * dt, dt)?;

    // Stage 7 -- A72 is 0.0, the k2 term is omitted entirely. The state
    // this stage is evaluated at, `y7`, *is* the 5th-order solution
    // (FSAL: b_i == a7i for i=1..6, b7 == 0 -- see module docs).
    let y7 = u.linear_combination(&[
        (dt * A71, k1),
        (dt * A73, &k3),
        (dt * A74, &k4),
        (dt * A75, &k5),
        (dt * A76, &k6),
    ])?;
    let mut s7 = y7.clone();
    let k7 = evaluate_derivative(domain, chain, &mut s7, t + C7 * dt, dt)?;

    // Error estimate: dt * sum((b_i - b*_i) * k_i).
    let error = ContextValue::weighted_sum(&[
        (dt * E1, k1),
        (dt * E2, &k2),
        (dt * E3, &k3),
        (dt * E4, &k4),
        (dt * E5, &k5),
        (dt * E6, &k6),
        (dt * E7, &k7),
    ])?;

    Ok((y7, error))
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::compute::ComputeContext;
    use crate::context::variable::ContextVariable;
    use crate::mesh::{Mesh, UniformGrid1D};
    use crate::model::traits::{PhysicalModel, RequiresContext};
    use crate::model::{DeclaredWaveSpeed, ExponentialDecay, ZeroDerivative};
    use crate::solver::config::{IntegratorKind, SolverConfiguration, TimeConfiguration};
    use crate::solver::scenario::Scenario;
    use nalgebra::DVector;

    fn make_mesh(n: usize) -> Box<dyn Mesh> {
        Box::new(UniformGrid1D::new(n, 0.0, 1.0).unwrap())
    }

    fn make_config(t_end: f64, dt_init: f64, rtol: f64, atol: f64) -> SolverConfiguration {
        SolverConfiguration::new(
            TimeConfiguration::new(
                t_end,
                StepControl::Adaptive {
                    dt_init,
                    dt_min: 1e-8,
                    dt_max: 1.0,
                    rtol,
                    atol,
                },
            ),
            IntegratorKind::DoPri45,
        )
    }

    // ── Butcher tableau consistency (catches transcription errors) ───────────

    #[test]
    fn row_sums_match_c_nodes() {
        // sum_j a_ij == c_i for every stage -- a necessary (not
        // sufficient) condition for a consistent RK tableau.
        assert!((A21 - C2).abs() < 1e-12);
        assert!(((A31 + A32) - C3).abs() < 1e-12);
        assert!(((A41 + A42 + A43) - C4).abs() < 1e-12);
        assert!(((A51 + A52 + A53 + A54) - C5).abs() < 1e-12);
        assert!(((A61 + A62 + A63 + A64 + A65) - C6).abs() < 1e-12);
        assert!(((A71 + A73 + A74 + A75 + A76) - C7).abs() < 1e-12); // A72 = 0
    }

    #[test]
    fn fifth_order_weights_sum_to_one() {
        // b7 = 0 (FSAL), b2 = 0 -- only b1,b3,b4,b5,b6 are nonzero.
        let sum = A71 + A73 + A74 + A75 + A76; // == b1+b3+b4+b5+b6 by FSAL
        assert!((sum - 1.0).abs() < 1e-12);
    }

    /// Butcher tableau of the pair as arrays: stage nodes `c`, stage
    /// matrix `a` (strictly lower triangular), 5th-order weights `b`
    /// (stage 7 row, FSAL) and error weights `e = b - b*`.
    fn tableau() -> ([f64; 7], [[f64; 7]; 7], [f64; 7], [f64; 7]) {
        let c = [0.0, C2, C3, C4, C5, C6, C7];
        let a = [
            [0.0; 7],
            [A21, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [A31, A32, 0.0, 0.0, 0.0, 0.0, 0.0],
            [A41, A42, A43, 0.0, 0.0, 0.0, 0.0],
            [A51, A52, A53, A54, 0.0, 0.0, 0.0],
            [A61, A62, A63, A64, A65, 0.0, 0.0],
            [A71, 0.0, A73, A74, A75, A76, 0.0],
        ];
        let b = [A71, 0.0, A73, A74, A75, A76, 0.0];
        let e = [E1, E2, E3, E4, E5, E6, E7];
        (c, a, b, e)
    }

    /// Residuals `sum_i w_i * phi_i - 1 / gamma` of the 17 Runge-Kutta order
    /// conditions up to order 5, in increasing order (1, 1, 2, 4 and 9
    /// conditions for orders 1 to 5), for the weights `w`.
    fn order_condition_residuals(w: &[f64; 7], c: &[f64; 7], a: &[[f64; 7]; 7]) -> Vec<f64> {
        let apply = |v: &[f64; 7]| -> [f64; 7] {
            let mut out = [0.0; 7];
            for (o, row) in out.iter_mut().zip(a) {
                *o = row.iter().zip(v).map(|(x, y)| x * y).sum();
            }
            out
        };
        let pow = |k: i32| -> [f64; 7] { c.map(|x| x.powi(k)) };
        let mul = |u: &[f64; 7], v: &[f64; 7]| -> [f64; 7] {
            let mut out = [0.0; 7];
            for (o, (x, y)) in out.iter_mut().zip(u.iter().zip(v)) {
                *o = x * y;
            }
            out
        };
        let ones = [1.0; 7];
        let ac = apply(c);
        let ac2 = apply(&pow(2));
        let aac = apply(&ac);
        let conditions: [(f64, [f64; 7]); 17] = [
            (1.0, ones),
            (2.0, *c),
            (3.0, pow(2)),
            (6.0, ac),
            (4.0, pow(3)),
            (8.0, mul(c, &ac)),
            (12.0, ac2),
            (24.0, aac),
            (5.0, pow(4)),
            (10.0, mul(&pow(2), &ac)),
            (15.0, mul(c, &ac2)),
            (30.0, mul(c, &aac)),
            (20.0, mul(&ac, &ac)),
            (20.0, apply(&pow(3))),
            (40.0, apply(&mul(c, &ac))),
            (60.0, apply(&ac2)),
            (120.0, apply(&aac)),
        ];
        conditions
            .iter()
            .map(|(gamma, phi)| w.iter().zip(phi).map(|(x, y)| x * y).sum::<f64>() - 1.0 / gamma)
            .collect()
    }

    #[test]
    fn fifth_order_weights_satisfy_every_condition_up_to_order_five() {
        let (c, a, b, _) = tableau();
        for (k, r) in order_condition_residuals(&b, &c, &a).iter().enumerate() {
            assert!(
                r.abs() < 1e-13,
                "order condition {k} not met by b: residual {r:e}"
            );
        }
    }

    #[test]
    fn embedded_weights_are_exactly_fourth_order() {
        let (c, a, b, e) = tableau();
        let mut b_star = [0.0; 7];
        for (s, (x, y)) in b_star.iter_mut().zip(b.iter().zip(&e)) {
            *s = x - y;
        }
        let residuals = order_condition_residuals(&b_star, &c, &a);
        // Orders 1 to 4: the first 8 conditions hold.
        for (k, r) in residuals[..8].iter().enumerate() {
            assert!(
                r.abs() < 1e-13,
                "order condition {k} not met by b*: residual {r:e}"
            );
        }
        // Order 5: at least one condition fails, otherwise the error
        // estimate b - b* would not measure the leading error term.
        assert!(
            residuals[8..].iter().any(|r| r.abs() > 1e-6),
            "b* unexpectedly satisfies every order-5 condition"
        );
    }

    #[test]
    fn error_weights_are_nonzero_where_expected() {
        // E2 is the only zero -- b2 = b2* = 0 exactly, the rest involve
        // genuinely different 4th/5th order weights.
        assert_eq!(E2, 0.0);
        assert_ne!(E1, 0.0);
        assert_ne!(E3, 0.0);
        assert_ne!(E4, 0.0);
        assert_ne!(E5, 0.0);
        assert_ne!(E6, 0.0);
        assert_ne!(E7, 0.0);
    }

    // ── Basic correctness ─────────────────────────────────────────────────────

    #[test]
    fn zero_derivative_field_stays_constant() {
        let scenario = Scenario::single(Box::new(ZeroDerivative { initial: 2.5 }), make_mesh(5));
        let config = make_config(1.0, 0.1, 1e-6, 1e-9);
        let result = DoPri45Solver.solve(&scenario, &config).unwrap();
        for state in &result.states {
            let field = state.as_scalar_field().unwrap();
            for v in field.iter() {
                assert!((v - 2.5).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn exponential_decay_within_tolerance() {
        // Acceptance criterion (#42): error stays within rtol/atol for a
        // reference problem.
        let lambda = 2.0;
        let rtol = 1e-8;
        let atol = 1e-10;
        let scenario = Scenario::single(Box::new(ExponentialDecay { lambda }), make_mesh(2));
        let config = make_config(1.0, 0.1, rtol, atol);
        let result = DoPri45Solver.solve(&scenario, &config).unwrap();

        let expected = (-lambda * 1.0_f64).exp();
        let final_field = result.states.last().unwrap().as_scalar_field().unwrap();
        for v in final_field.iter() {
            // Loose-ish bound: rtol/atol govern the *local* per-step error,
            // not a hard global guarantee -- a generous multiple of rtol
            // is the honest comparison here, not rtol itself.
            assert!(
                (v - expected).abs() < 1e-5,
                "got {v}, expected {expected} (lambda={lambda})"
            );
        }
    }

    #[test]
    fn t_final_reaches_t_end() {
        let scenario = Scenario::single(Box::new(ExponentialDecay { lambda: 1.0 }), make_mesh(2));
        let config = make_config(2.0, 0.1, 1e-6, 1e-9);
        let result = DoPri45Solver.solve(&scenario, &config).unwrap();
        assert!((result.t_final().unwrap() - 2.0).abs() < 1e-6);
    }

    // ── Metadata (acceptance criterion, #42) ──────────────────────────────────

    #[test]
    fn metadata_reports_accepted_and_rejected_steps() {
        let scenario = Scenario::single(Box::new(ExponentialDecay { lambda: 5.0 }), make_mesh(2));
        let config = make_config(1.0, 0.1, 1e-6, 1e-9);
        let result = DoPri45Solver.solve(&scenario, &config).unwrap();

        assert!(result.metadata.contains_key("solver.accepted_steps"));
        assert!(result.metadata.contains_key("solver.rejected_steps"));
        assert!(result.metadata["solver.accepted_steps"] > 0.0);
        assert_eq!(
            result.metadata["solver.accepted_steps"],
            result.n_steps as f64
        );
    }

    // ── dt_min guard (acceptance criterion, #42) ──────────────────────────────

    #[test]
    fn dt_min_guard_raises_solver_divergence() {
        // dt_init == dt_min == dt_max: the controller has zero room to
        // shrink, so any rejection is immediately unrecoverable. Extremely
        // tight tolerance forces that first rejection.
        let scenario = Scenario::single(Box::new(ExponentialDecay { lambda: 50.0 }), make_mesh(2));
        let config = SolverConfiguration::new(
            TimeConfiguration::new(
                1.0,
                StepControl::Adaptive {
                    dt_init: 0.5,
                    dt_min: 0.5,
                    dt_max: 0.5,
                    rtol: 1e-15,
                    atol: 1e-15,
                },
            ),
            IntegratorKind::DoPri45,
        );

        let err = DoPri45Solver.solve(&scenario, &config).unwrap_err();
        assert!(matches!(err, OxiflowError::SolverDivergence { .. }));
    }

    // ── Validation errors ─────────────────────────────────────────────────────

    #[test]
    fn fixed_step_control_returns_error() {
        let scenario = Scenario::single(Box::new(ZeroDerivative { initial: 2.5 }), make_mesh(2));
        let config = SolverConfiguration::new(
            TimeConfiguration::new(1.0, StepControl::Fixed { dt: 0.1 }),
            IntegratorKind::DoPri45,
        );
        assert!(DoPri45Solver.solve(&scenario, &config).is_err());
    }

    #[test]
    fn invalid_dt_bounds_return_error() {
        let scenario = Scenario::single(Box::new(ZeroDerivative { initial: 2.5 }), make_mesh(2));
        let config = SolverConfiguration::new(
            TimeConfiguration::new(
                1.0,
                StepControl::Adaptive {
                    dt_init: 0.1,
                    dt_min: 0.5, // dt_max < dt_min -- invalid
                    dt_max: 0.2,
                    rtol: 1e-6,
                    atol: 1e-9,
                },
            ),
            IntegratorKind::DoPri45,
        );
        assert!(DoPri45Solver.solve(&scenario, &config).is_err());
    }

    #[test]
    fn t_end_before_t_start_returns_error() {
        let scenario = Scenario::single(Box::new(ZeroDerivative { initial: 2.5 }), make_mesh(2))
            .with_t_start(5.0);
        let config = make_config(1.0, 0.1, 1e-6, 1e-9);
        assert!(DoPri45Solver.solve(&scenario, &config).is_err());
    }

    #[test]
    fn missing_calculator_returns_error() {
        #[derive(Debug)]
        struct NeedsExternal;
        impl RequiresContext for NeedsExternal {
            fn required_variables(&self) -> Vec<ContextVariable> {
                vec![ContextVariable::External {
                    name: "missing".into(),
                }]
            }
        }
        impl PhysicalModel for NeedsExternal {
            fn compute_physics(
                &self,
                s: &ContextValue,
                _: &ComputeContext,
            ) -> Result<ContextValue, OxiflowError> {
                Ok(s.clone())
            }
            fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
                ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 0.0))
            }
            fn name(&self) -> &str {
                "needs_external"
            }
        }

        let scenario = Scenario::single(Box::new(NeedsExternal), make_mesh(2));
        let config = make_config(1.0, 0.1, 1e-6, 1e-9);
        let err = DoPri45Solver.solve(&scenario, &config).unwrap_err();
        assert!(matches!(err, OxiflowError::MissingCalculator(_)));
    }

    // ── Advective step limit (DA-073) ─────────────────────────────────────────

    #[test]
    fn steps_above_the_advective_limit_are_shortened_not_rejected() {
        // 11 nodes on (0, 1): dx = 0.1; speed 10: dt_max = 0.01, against a
        // first trial step of 0.05 and a controller free to grow up to 1.
        let scenario = Scenario::single(Box::new(DeclaredWaveSpeed { speed: 10.0 }), make_mesh(11));
        let result = DoPri45Solver
            .solve(&scenario, &make_config(0.1, 0.05, 1e-6, 1e-9))
            .unwrap();
        assert_eq!(result.metadata["solver.rejected_steps"], 0.0);
        // Ten steps of dt_max: each one shortened, the last one included
        // (t_end - t lands a rounding error above dt_max or below it).
        assert!(result.metadata["solver.cfl_limited_steps"] >= 9.0);
        for pair in result.times.windows(2) {
            assert!(pair[1] - pair[0] <= 0.01 * (1.0 + 1e-12));
        }
        assert!((result.times.last().unwrap() - 0.1).abs() < 1e-12);
    }

    #[test]
    fn a_model_without_wave_speed_has_no_limited_step() {
        let scenario = Scenario::single(Box::new(ExponentialDecay { lambda: 1.0 }), make_mesh(2));
        let result = DoPri45Solver
            .solve(&scenario, &make_config(1.0, 0.1, 1e-6, 1e-9))
            .unwrap();
        assert_eq!(result.metadata["solver.cfl_limited_steps"], 0.0);
    }
}
