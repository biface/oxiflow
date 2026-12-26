//! Why an expression has no value at a point.

/// Failure of an [`Expression`](super::Expression), reached through
/// [`OxiflowError::Expression`](crate::context::error::OxiflowError::Expression).
///
/// Two failures of the evaluation are told apart:
///
/// - [`Undefined`](Self::Undefined): the operation has no value for these
///   operands, whatever the precision (1/0, √(−1), ln 0);
/// - [`OutOfRange`](Self::OutOfRange): the value exists but an `f64` cannot
///   hold it (exp 710). Writing the expression differently avoids it.
///
/// # Examples
///
/// ```rust
/// use oxiflow::context::OxiflowError;
/// use oxiflow::expression::{Expression, ExpressionError};
///
/// let inverse = 1.0 / Expression::Time;
/// assert!(matches!(
///     inverse.evaluate(&[], 0.0),
///     Err(OxiflowError::Expression {
///         error: ExpressionError::Undefined { operation: "division", .. },
///         ..
///     })
/// ));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ExpressionError {
    /// The operation is not defined for its operands.
    #[error("{operation} is not defined for {}{}", listed(.operands), zero_note(*.computed_zero))]
    Undefined {
        /// Name of the operation.
        operation: &'static str,
        /// Its operands, in the order they are written.
        operands: Vec<f64>,
        /// One of the operands is a zero that comes out of a computation. It
        /// may stand for a value too small for an `f64`, as in ln(exp(−800)),
        /// in which case the expression is to be written differently.
        computed_zero: bool,
    },

    /// The result is larger than the largest `f64`, about 1.8e308.
    #[error(
        "{operation} of {} exceeds the range of f64; write the expression so that its \
         intermediate values stay below 1.8e308",
        listed(.operands)
    )]
    OutOfRange {
        /// Name of the operation.
        operation: &'static str,
        /// Its operands, in the order they are written.
        operands: Vec<f64>,
    },

    /// The expression reads a coordinate that the position does not have.
    #[error("the expression reads coordinate {axis} in dimension {dimension}")]
    UnknownAxis {
        /// Axis read, counted from 0.
        axis: usize,
        /// Dimension of the position, or of the mesh.
        dimension: usize,
    },

    /// A constant, the time or a coordinate is a NaN or an infinity.
    #[error("the expression reads a {term} that is not finite: {value}")]
    NotFinite {
        /// What the value is: a constant, the time or a coordinate.
        term: &'static str,
        /// The value read.
        value: f64,
    },
}

/// The operands, separated by "and".
fn listed(operands: &[f64]) -> String {
    let texts: Vec<_> = operands.iter().map(|v| format!("{v:?}")).collect();
    texts.join(" and ")
}

fn zero_note(computed_zero: bool) -> &'static str {
    if computed_zero {
        " (this zero is computed: it may be a value too small for f64)"
    } else {
        ""
    }
}
