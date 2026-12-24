//! A number given once, or as a function of time.

use std::sync::Arc;

/// A datum of a boundary condition, constant or a function of time.
///
/// `Arc` rather than `Box`: a clone of the condition shares the closure
/// instead of copying it, which a `dyn Fn` could not do.
#[derive(Clone)]
pub(crate) enum PrescribedValue {
    /// The same value at every time.
    Constant(f64),
    /// `g(t)`, evaluated at the context's time.
    OfTime(Arc<dyn Fn(f64) -> f64 + Send + Sync>),
}

impl PrescribedValue {
    /// The value at time `t`.
    pub(crate) fn at(&self, t: f64) -> f64 {
        match self {
            Self::Constant(value) => *value,
            Self::OfTime(g) => g(t),
        }
    }
}

impl std::fmt::Debug for PrescribedValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Constant(value) => f.debug_tuple("Constant").field(value).finish(),
            Self::OfTime(_) => f.write_str("OfTime(<fn>)"),
        }
    }
}
