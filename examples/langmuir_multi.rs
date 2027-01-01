//! # Example: multi-compound Langmuir benchmark model ([#138](https://github.com/biface/oxiflow/issues/138), feeds [#53](https://github.com/biface/oxiflow/issues/53))
//!
//! Competitive adsorption in liquid chromatography, ported from chrom-rs's
//! `LangmuirMulti` (session reference: `ascorbic_erythorbic` config case).
//! The heaviest of the four [#53](https://github.com/biface/oxiflow/issues/53) benchmark models: each spatial node needs
//! its own `n_species x n_species` linear solve, not just a stencil
//! evaluation.
//!
//! Run with: `cargo run --example langmuir_multi`
//!
//! The model (`LangmuirMulti`, its parameters and the
//! `ascorbic_erythorbic` reference case built by `make_model`) is defined
//! once in `rsc/models/langmuir_multi.rs`, included below as the
//! `langmuir_multi_model` module and shared with the plot example, the
//! reference test and the benchmark.
//!
//! ## Model equations (chrom-rs's own documentation, reproduced exactly)
//!
//! Competitive Langmuir isotherm for species `i`:
//!
//! ```text
//! C_bar_i = lambda_i * C_i + N_bar_i * K_i * C_i / (1 + sum_j K_j * C_j)
//! ```
//!
//! Jacobian `M_ij = d(C_bar_i)/d(C_j)`:
//!
//! ```text
//! M_ii = lambda_i + N_bar_i * K_i * (denom - K_i * C_i) / denom^2
//! M_ij = -N_bar_i * K_i * K_j * C_i / denom^2               (i != j)
//! ```
//!
//! where `denom = 1 + sum_k K_k * C_k` and `N_bar_i = (1-porosity) * N_i`.
//!
//! Transport: `dC/dt = -(I + Fe*M)^-1 * ue * dC/dz`, `Fe = (1-porosity)/porosity`,
//! `ue = velocity/porosity`. Solved per spatial node (an
//! `n_species x n_species` system each), not once globally — this is the
//! per-node cost that makes this model heavier than diffusion_1d or
//! viscous_burgers.
//!
//! ## Field and boundary conditions
//!
//! The model defines one field, the mobile-phase concentrations, with one
//! component per species, and reads one backward gradient per component
//! (`FDGradientCalculator`). Both ends are declared on the domain, by
//! `column_domain`:
//!
//! - `x_min`: an `InjectionInlet` with the feed profile, the same for both
//!   species. The gradient at the inlet node takes the feed at the current
//!   time as its upstream value, one spacing before the node.
//! - `x_max`: an `Outflow`. The backward stencil reads nothing downstream.
//!
//! ## Validation
//!
//! Two levels, not one:
//!
//! - **Analytical** (dilute/linear regime): the exact retention time
//!   `t_retention = t0 * (1 + Fe*Ka0)`, `Ka0 = lambda + N_bar*K`,
//!   `t0 = column_length / ue` -- independent of chrom-rs's own numerics.
//! - **Numerical**: peak times and values compared against a real chrom-rs
//!   binary run of the same `ascorbic_erythorbic` reference case.
//!
//! See `tests/langmuir_multi_reference.rs` for both as regression gates.

use oxiflow::solver::{
    config::IntegratorKind, methods::ForwardEulerSolver, scenario::Scenario, Solver,
    SolverConfiguration,
};

#[path = "../rsc/diagnostics/fingerprint.rs"]
mod fingerprint;
#[path = "../rsc/models/langmuir_multi.rs"]
mod langmuir_multi_model;

use langmuir_multi_model::{
    column_domain, gradient_calculators, make_model, reference_feed, reference_time, COLUMN_LENGTH,
    N_POINTS,
};

fn main() {
    let model = make_model();

    let mut config = SolverConfiguration::new(reference_time(), IntegratorKind::Euler);
    for calculator in gradient_calculators(
        N_POINTS,
        model.n_species(),
        #[cfg(feature = "parallel")]
        None,
    )
    .unwrap()
    {
        config = config.with_calculator(calculator);
    }

    let column = column_domain("column", model, N_POINTS, reference_feed()).unwrap();
    let scenario = Scenario::multi(vec![column]).unwrap();
    let result = ForwardEulerSolver.solve(&scenario, &config).unwrap();
    fingerprint::print(&result);

    // Re-derive retention times for reporting (the model was moved into
    // the scenario above).
    let report_model = make_model();
    for i in 0..report_model.n_species() {
        let t_retention = report_model.retention_time(i, COLUMN_LENGTH);
        let (peak_t, peak_c) = result
            .states
            .iter()
            .zip(&result.times)
            .map(|(state, &t)| (t, state.as_vector_field().unwrap()[(N_POINTS - 1, i)]))
            .fold(
                (0.0, f64::MIN),
                |acc, (t, c)| if c > acc.1 { (t, c) } else { acc },
            );
        println!(
            "species {i}: analytical t_retention={t_retention:.2}s, simulated peak at outlet: \
             t={peak_t:.2}s, C={peak_c:e}"
        );
    }
}
