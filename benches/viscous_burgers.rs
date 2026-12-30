//! Criterion benchmarks for the viscous Burgers model ([#137](https://github.com/biface/oxiflow/issues/137), feeds [#53](https://github.com/biface/oxiflow/issues/53)).
//! The model comes from `rsc/models/viscous_burgers.rs`, shared with the
//! example and the analytical test.
//!
//! Same split as `diffusion_1d.rs`:
//!
//! - [`full_run`] — fixed-size performance, no external target documented
//!   for this model in [#53](https://github.com/biface/oxiflow/issues/53) (unlike diffusion_1d's explicit "< 100 ms")\;
//!   measured for its own sake (v0.9.0, [#53](https://github.com/biface/oxiflow/issues/53)).
//! - [`combined_dispatch_diagnostic`] — Burgers needs *two* calculators per
//!   step (`FDGradientCalculator` for the nonlinear term,
//!   `FDLaplacianCalculator` for the diffusive one), both already sharing
//!   `crate::operators::fd::default_parallel_threshold()`. This measures
//!   their *combined* per-node cost, sequential vs. parallel -- the
//!   relevant profile for this model's place in the [#53](https://github.com/biface/oxiflow/issues/53) abaque, heavier
//!   than diffusion_1d's Laplacian-only cost.
//! - [`gradient_dispatch`] — the gradient alone, on the same field and the
//!   same sizes: with diffusion_1d's Laplacian, it tells which of the two
//!   sets the crossover of the pair.

use std::hint::black_box;
use std::sync::Arc;

#[cfg(feature = "parallel")]
use criterion::BenchmarkId;
use criterion::Criterion;
#[cfg(feature = "parallel")]
use nalgebra::DMatrix;
#[cfg(feature = "parallel")]
use oxiflow::context::{
    calculators::{FDGradientCalculator, FDLaplacianCalculator, FDScheme},
    compute::ComputeContext,
    value::ContextValue,
    ContextCalculator,
};
use oxiflow::{
    mesh::{Mesh, UniformGrid1D},
    solver::{
        config::{IntegratorKind, StepControl, TimeConfiguration},
        methods::ForwardEulerSolver,
        Solver, SolverConfiguration,
    },
};

const NU: f64 = 0.05;
const U_L: f64 = 1.0;
const U_R: f64 = 0.0;
const X0: f64 = -2.0;
const DOMAIN_HALF_WIDTH: f64 = 3.0;

#[path = "../rsc/models/viscous_burgers.rs"]
mod viscous_burgers_model;

#[cfg(feature = "parallel")]
use viscous_burgers_model::laplacian_variable;
use viscous_burgers_model::{calculators, open_line, ViscousBurgers};

/// Fixed-size performance run -- no external ms target documented for this
/// model in [#53](https://github.com/biface/oxiflow/issues/53); measured on its own terms (v0.9.0). `dt` scaled
/// with `dx^2/nu` for stability, same choice as the accuracy test.
pub fn full_run(c: &mut Criterion) {
    const N_NODES: usize = 1000;
    const N_STEPS: u64 = 10_000;

    let dx = 2.0 * DOMAIN_HALF_WIDTH / (N_NODES as f64 - 1.0);
    let dt = 0.4 * dx * dx / NU;

    c.bench_function("viscous_burgers_full_run", |b| {
        b.iter(|| {
            let model = ViscousBurgers {
                nu: NU,
                u_l: U_L,
                u_r: U_R,
                x0: X0,
            };
            let mesh: Arc<dyn Mesh> = Arc::new(
                UniformGrid1D::new(N_NODES, -DOMAIN_HALF_WIDTH, DOMAIN_HALF_WIDTH).unwrap(),
            );

            let scenario = open_line(model, &mesh).unwrap();
            let config = SolverConfiguration::new(
                TimeConfiguration::new(N_STEPS as f64 * dt, StepControl::Fixed { dt }),
                IntegratorKind::Euler,
            );
            let config = calculators(&mesh)
                .into_iter()
                .fold(config, SolverConfiguration::with_calculator);

            let result = ForwardEulerSolver.solve(&scenario, &config).unwrap();
            black_box(result)
        })
    });
}

/// Sizes of the two dispatch measurements, dense between 1e5 and 1e6 where
/// the pair crosses over.
#[cfg(feature = "parallel")]
const DISPATCH_SIZES: [usize; 7] = [1_000, 10_000, 100_000, 200_000, 300_000, 500_000, 1_000_000];

/// Field of the two dispatch measurements: one column, as the velocity of
/// the model.
#[cfg(feature = "parallel")]
fn velocity(n: usize) -> ContextValue {
    ContextValue::VectorField(DMatrix::from_fn(n, 1, |i, _| (i as f64 * 0.01).sin()))
}

/// Gradient calculator of the model, with its dispatch forced.
#[cfg(feature = "parallel")]
fn gradient(mesh: &Arc<dyn Mesh>, threshold: usize) -> FDGradientCalculator {
    FDGradientCalculator::new(Arc::clone(mesh), 0, Some(0), FDScheme::Central)
        .with_parallel_threshold(threshold)
}

/// Dispatch cost of the gradient alone, sequential vs. parallel, measured
/// as in [`combined_dispatch_diagnostic`]. Only exists when the crate is
/// built with the `parallel` feature.
#[cfg(feature = "parallel")]
pub fn gradient_dispatch(c: &mut Criterion) {
    let ctx = ComputeContext::new(0.0, 1e-4);
    let mut group = crate::log_scaled_group(c, "viscous_burgers_gradient_dispatch");

    for &n in &DISPATCH_SIZES {
        let mesh: Arc<dyn Mesh> = Arc::new(UniformGrid1D::new(n, -1.0, 1.0).unwrap());
        let field = velocity(n);
        for (path, threshold) in [("sequential", usize::MAX), ("parallel", 1)] {
            let calculator = gradient(&mesh, threshold);
            group.bench_with_input(BenchmarkId::new(path, n), &n, |b, _| {
                b.iter(|| black_box(calculator.compute(&field, &ctx).unwrap()))
            });
        }
    }

    group.finish();
}

/// Combined gradient+laplacian dispatch cost, sequential vs. parallel,
/// forced via the public `with_parallel_threshold` API on both
/// calculators -- not the full solver loop, to isolate the calculators'
/// own per-call cost the way `diffusion_1d`'s `laplacian_dispatch` does.
/// Only exists when the crate is built with the `parallel` feature.
#[cfg(feature = "parallel")]
pub fn combined_dispatch_diagnostic(c: &mut Criterion) {
    let ctx = ComputeContext::new(0.0, 1e-4);
    let mut group = crate::log_scaled_group(c, "viscous_burgers_combined_dispatch");

    for &n in &DISPATCH_SIZES {
        let mesh: Arc<dyn Mesh> = Arc::new(UniformGrid1D::new(n, -1.0, 1.0).unwrap());
        let field = velocity(n);

        let seq_grad = gradient(&mesh, usize::MAX);
        let seq_lap = FDLaplacianCalculator::new(Arc::clone(&mesh), laplacian_variable())
            .with_parallel_threshold(usize::MAX);
        group.bench_with_input(BenchmarkId::new("sequential", n), &n, |b, _| {
            b.iter(|| {
                let g = seq_grad.compute(&field, &ctx).unwrap();
                let l = seq_lap.compute(&field, &ctx).unwrap();
                black_box((g, l))
            })
        });

        let par_grad = gradient(&mesh, 1);
        let par_lap = FDLaplacianCalculator::new(Arc::clone(&mesh), laplacian_variable())
            .with_parallel_threshold(1);
        group.bench_with_input(BenchmarkId::new("parallel", n), &n, |b, _| {
            b.iter(|| {
                let g = par_grad.compute(&field, &ctx).unwrap();
                let l = par_lap.compute(&field, &ctx).unwrap();
                black_box((g, l))
            })
        });
    }

    group.finish();
}
