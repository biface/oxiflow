//! The Rayon dispatch threshold of the flux schemes, set through their public
//! methods ([DA-048](https://github.com/biface/oxiflow/issues/140)).
#![cfg(feature = "parallel")]

use std::sync::Arc;

use nalgebra::DVector;
use oxiflow::boundary::{InjectionInlet, TemporalInjection};
use oxiflow::context::compute::ComputeContext;
use oxiflow::context::value::ContextValue;
use oxiflow::mesh::UniformGrid1D;
use oxiflow::operators::adaptive::AdaptiveFlux;
use oxiflow::operators::fv::{FVCenteredFlux, FVUpwindFlux};
use oxiflow::operators::limiters::{LimitedFlux, Limiter};
use oxiflow::operators::weno::{WENO3, WENO5};
use oxiflow::operators::{FluxBoundary, FluxDivergenceOperator};

const NODES: usize = 1_000;

/// Runs `$check` on each of the six schemes, closed by `$boundary`.
macro_rules! for_each_scheme {
    ($v:expr, $boundary:expr, $check:ident) => {{
        let (v, d, b) = ($v, 0.05, $boundary);
        $check!("centered", FVCenteredFlux::new(v, d, b.clone()));
        $check!("upwind", FVUpwindFlux::new(v, d, b.clone()));
        $check!("WENO3", WENO3::new(v, d, b.clone()));
        $check!("WENO5", WENO5::new(v, d, b.clone()));
        let limiter = Limiter::VanLeer;
        $check!("limited", LimitedFlux::new(v, d, limiter, b.clone()));
        $check!("adaptive", AdaptiveFlux::new(v, d, limiter, 0.0, b.clone()));
    }};
}

fn field() -> ContextValue {
    ContextValue::ScalarField(DVector::from_fn(NODES, |i, _| {
        // A wave and a jump: every branch of the limiters and of the weights.
        (0.05 * i as f64).sin() + if i > NODES / 2 { 1.0 } else { 0.0 }
    }))
}

fn inlet(peak_concentration: f64) -> Arc<InjectionInlet> {
    Arc::new(InjectionInlet::new(TemporalInjection::Gaussian {
        center: 0.1,
        width: 0.05,
        peak_concentration,
    }))
}

#[test]
fn both_paths_of_a_scheme_give_the_same_divergence() {
    let (mesh, u) = (UniformGrid1D::new(NODES, 0.0, 1.0).unwrap(), field());
    let ctx = ComputeContext::new(0.1, 1e-4);
    for v in [0.8, -0.8] {
        for boundary in [
            FluxBoundary::Periodic,
            FluxBoundary::Truncation,
            FluxBoundary::GhostCell(inlet(1.0), inlet(0.3)),
        ] {
            macro_rules! check {
                ($name:expr, $scheme:expr) => {{
                    let [sequential, parallel] = [usize::MAX, 1].map(|threshold| {
                        let scheme = $scheme.with_parallel_threshold(threshold);
                        scheme.apply(&u, &mesh, &ctx).unwrap()
                    });
                    assert_eq!(sequential, parallel, "{}, v = {v}", $name);
                }};
            }
            for_each_scheme!(v, boundary, check);
        }
    }
}

#[test]
fn each_scheme_has_a_threshold_of_its_own() {
    macro_rules! check {
        ($name:expr, $scheme:expr) => {{
            let scheme = $scheme;
            let default = scheme.parallel_threshold();
            let other = scheme.clone();
            scheme.set_parallel_threshold(7);
            let copy = scheme.clone();
            scheme.set_parallel_threshold(8);
            let values = [&scheme, &copy, &other].map(|s| s.parallel_threshold());
            assert_eq!(values, [8, 7, default], "{}", $name);
        }};
    }
    for_each_scheme!(1.0, FluxBoundary::Periodic, check);
}

#[test]
fn a_scheme_dispatches_by_default_from_the_size_of_its_cost_family() {
    macro_rules! check {
        ($name:expr, $scheme:expr) => {{
            let expected = match $name {
                "centered" | "upwind" => 100_000,
                _ => 20_000,
            };
            assert_eq!($scheme.parallel_threshold(), expected, "{}", $name);
        }};
    }
    for_each_scheme!(1.0, FluxBoundary::Periodic, check);
}
