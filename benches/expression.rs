//! Cost of evaluating an `Expression` at one point, beside the closure that
//! computes the same function ([#275](https://github.com/biface/oxiflow/issues/275)).

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion};
use oxiflow::expression::Expression;

/// Three profiles of growing cost: a ramp (one product, one sum), a parabola
/// and a Gaussian (one exponential).
///
/// The closures are called through a `Box<dyn Fn>`, as the crate stores them.
pub fn expression_evaluation(c: &mut Criterion) {
    type Closure = Box<dyn Fn(&[f64], f64) -> f64>;
    let x = || Expression::Coord(0);
    let profiles: [(&str, Expression, Closure); 3] = [
        ("ramp", 1.0 + 0.5 * x(), Box::new(|x, _| 1.0 + 0.5 * x[0])),
        (
            "parabola",
            4.0 * (x() * (1.0 - x())),
            Box::new(|x, _| 4.0 * (x[0] * (1.0 - x[0]))),
        ),
        (
            "gaussian",
            2.0 * (-((x() - 0.5) / 0.1).powi(2)).exp(),
            Box::new(|x, _| 2.0 * (-((x[0] - 0.5) / 0.1).powi(2)).exp()),
        ),
    ];

    let mut group = c.benchmark_group("expression_evaluation");
    for (name, expression, closure) in &profiles {
        group.bench_function(BenchmarkId::new("closure", name), |b| {
            b.iter(|| closure(black_box(&[0.3]), black_box(0.0)))
        });
        group.bench_function(BenchmarkId::new("expression", name), |b| {
            b.iter(|| expression.evaluate(black_box(&[0.3]), black_box(0.0)))
        });
    }
    group.finish();
}
