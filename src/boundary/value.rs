//! A number given once, as a function of time, or as an expression of position
//! and time.

use std::sync::Arc;

use crate::context::error::OxiflowError;
use crate::expression::Expression;
use crate::mesh::{BoundaryRegion, Mesh};

/// A datum of a boundary condition: constant, or a function of time, or of
/// position and time.
///
/// `Arc` rather than `Box`: a clone of the condition shares the closure
/// instead of copying it, which a `dyn Fn` could not do.
#[derive(Clone)]
pub(crate) enum PrescribedValue {
    /// The same value at every time.
    Constant(f64),
    /// `g(t)`, evaluated at the context's time.
    OfTime(Arc<dyn Fn(f64) -> f64 + Send + Sync>),
    /// `g(x, t)`, written as data.
    Expression {
        expression: Arc<Expression>,
        /// Whether it reads x, looked up once: the tree would be walked at
        /// every application otherwise.
        reads_position: bool,
    },
}

impl From<Expression> for PrescribedValue {
    fn from(expression: Expression) -> Self {
        Self::Expression {
            reads_position: expression.highest_axis().is_some(),
            expression: Arc::new(expression),
        }
    }
}

impl PrescribedValue {
    /// The value at the position `x` and the time `t`. `x` may be empty for a
    /// value that does not read it.
    ///
    /// A constant or a function may give a number that is not finite: the
    /// condition checks it.
    ///
    /// # Errors
    ///
    /// Those of [`Expression::evaluate`].
    pub(crate) fn at(&self, x: &[f64], t: f64) -> Result<f64, OxiflowError> {
        match self {
            Self::Constant(value) => Ok(*value),
            Self::OfTime(g) => Ok(g(t)),
            Self::Expression { expression, .. } => expression.evaluate(x, t),
        }
    }

    /// Whether the value depends on the position.
    pub(crate) fn reads_position(&self) -> bool {
        matches!(
            self,
            Self::Expression {
                reads_position: true,
                ..
            }
        )
    }

    /// Checks that the positions of `mesh` have the coordinates the value
    /// reads. `what` names the condition, on `region`.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain`.
    pub(crate) fn check_on(
        &self,
        mesh: &dyn Mesh,
        what: &str,
        region: &BoundaryRegion,
    ) -> Result<(), OxiflowError> {
        let Self::Expression { expression, .. } = self else {
            return Ok(());
        };
        match expression.check_dimension(mesh.spatial_dimension()) {
            Err(OxiflowError::Expression { error, .. }) => Err(OxiflowError::InvalidDomain(
                format!("{what} condition on {}: {error}", mesh.region_name(region)),
            )),
            other => other,
        }
    }
}

impl std::fmt::Debug for PrescribedValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Constant(value) => f.debug_tuple("Constant").field(value).finish(),
            Self::OfTime(_) => f.write_str("OfTime(<fn>)"),
            Self::Expression { expression, .. } => {
                f.debug_tuple("Expression").field(expression).finish()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_expression_with_a_coordinate_reads_the_position() {
        let in_time = PrescribedValue::from(2.0 * Expression::Time);
        assert!(!in_time.reads_position());
        assert_eq!(in_time.at(&[], 1.5).unwrap(), 3.0);
        assert!(!PrescribedValue::OfTime(Arc::new(|t| t)).reads_position());
        assert!(PrescribedValue::from(Expression::Coord(0) + 1.0).reads_position());
    }
}
