//! Criterion benchmarks for the dispatch of the flux schemes
//! ([DA-048](https://github.com/biface/oxiflow/issues/140)).
//!
//! The schemes differ by their cost per cell, over a factor of ten between
//! the finite volumes and the adaptive scheme, and share one default
//! threshold: their crossovers show whether they can.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion};
use nalgebra::DVector;
use oxiflow::context::{compute::ComputeContext, value::ContextValue};
use oxiflow::mesh::UniformGrid1D;
use oxiflow::operators::adaptive::AdaptiveFlux;
use oxiflow::operators::fv::{FVCenteredFlux, FVUpwindFlux};
use oxiflow::operators::limiters::{LimitedFlux, Limiter};
use oxiflow::operators::weno::{WENO3, WENO5};
use oxiflow::operators::{FluxBoundary, FluxDivergenceOperator};

/// From a size where every scheme loses in parallel to one where all of them
/// should gain, about two per decade.
const SIZES: [usize; 7] = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000];

const VELOCITY: f64 = 1.0;
const DIFFUSION: f64 = 0.01;

/// Dispatch of each scheme, sequential vs. parallel, forced through its
/// `with_parallel_threshold`. What is timed is one call of
/// [`FluxDivergenceOperator::apply`], on a periodic grid: no boundary
/// condition enters the measurement.
///
/// The Péclet threshold of the adaptive scheme is zero, so that it blends its
/// two reconstructions on every face: its most expensive case.
pub fn scheme_dispatch(c: &mut Criterion) {
    let ctx = ComputeContext::new(0.0, 1e-4);
    let mut group = crate::log_scaled_group(c, "flux_schemes_dispatch");

    for n in SIZES {
        let mesh = UniformGrid1D::periodic(n, 0.0, 1.0).unwrap();
        let field = ContextValue::ScalarField(DVector::from_fn(n, |i, _| (i as f64 * 0.01).sin()));

        macro_rules! measure {
            ($name:literal, $scheme:expr) => {
                for (path, threshold) in [("sequential", usize::MAX), ("parallel", 1)] {
                    let scheme = $scheme.with_parallel_threshold(threshold);
                    let id = BenchmarkId::new(format!("{}/{path}", $name), n);
                    group.bench_with_input(id, &n, |b, _| {
                        b.iter(|| black_box(scheme.apply(&field, &mesh, &ctx).unwrap()))
                    });
                }
            };
        }

        let (v, d, ends) = (VELOCITY, DIFFUSION, || FluxBoundary::Periodic);
        let limiter = Limiter::VanLeer;
        measure!("fv_centered", FVCenteredFlux::new(v, d, ends()));
        measure!("fv_upwind", FVUpwindFlux::new(v, d, ends()));
        measure!("limited", LimitedFlux::new(v, d, limiter, ends()));
        measure!("weno3", WENO3::new(v, d, ends()));
        measure!("weno5", WENO5::new(v, d, ends()));
        measure!("adaptive", AdaptiveFlux::new(v, d, limiter, 0.0, ends()));
    }

    group.finish();
}
