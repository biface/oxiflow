//! What a boundary condition states, apart from any discretisation.

/// The data of a boundary condition at one point of the boundary
/// ([DA-075](https://github.com/biface/oxiflow/issues/234)): what it says
/// about the field $u$, for a discretisation to apply in its own way.
///
/// ∂u/∂n is the derivative along the outward normal. It is the gradient,
/// not the physical flux: a condition on the flux $-D\,\partial u/\partial n$
/// is divided by the coefficient of the model first.
///
/// # Examples
///
/// ```rust
/// use oxiflow::boundary::BoundaryData;
///
/// // The value 0.6 on the other side of the boundary is 0.4 for u = 0.5 there.
/// assert_eq!(BoundaryData::Value(0.5).mirror(0.6, 0.1), Some(0.4));
/// // A Robin condition without its gradient term sets the same value.
/// let robin = BoundaryData::Robin { alpha: 2.0, beta: 0.0, gamma: 1.0 };
/// assert_eq!(robin.mirror(0.6, 0.1), Some(0.4));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryData {
    /// Dirichlet: $u = g$.
    Value(f64),
    /// Neumann: $\partial u/\partial n = q$.
    Flux(f64),
    /// Robin: $\alpha u + \beta\,\partial u/\partial n = \gamma$.
    Robin {
        /// Coefficient of the value.
        alpha: f64,
        /// Coefficient of the outward derivative.
        beta: f64,
        /// Right-hand side.
        gamma: f64,
    },
    /// Nothing: the discretisation closes its stencil from the inside, see
    /// [`Outflow`](crate::boundary::Outflow).
    Outflow,
}

impl BoundaryData {
    /// What the condition states about $-u$, when `self` is about $u$.
    pub(crate) fn negated(self) -> Self {
        match self {
            Self::Value(g) => Self::Value(-g),
            Self::Flux(q) => Self::Flux(-q),
            Self::Robin { alpha, beta, gamma } => Self::Robin {
                alpha,
                beta,
                gamma: -gamma,
            },
            Self::Outflow => Self::Outflow,
        }
    }

    /// The outward derivative $\partial u/\partial n$ where the field is `u`
    /// on the boundary.
    ///
    /// `None` if the condition does not determine it: a value, an outflow, or
    /// a Robin condition without its gradient term.
    pub fn outward_derivative(&self, u: f64) -> Option<f64> {
        match *self {
            Self::Value(_) | Self::Outflow => None,
            Self::Flux(q) => Some(q),
            Self::Robin { alpha, beta, gamma } => {
                (beta != 0.0).then_some((gamma - alpha * u) / beta)
            }
        }
    }

    /// The value outside the domain, mirror of `inner`, for which a linear
    /// profile satisfies the condition halfway between the two (method of
    /// images). `distance`, positive, separates the two points.
    ///
    /// `None` if the condition gives no such value: an outflow, or a Robin
    /// condition whose coefficients cancel, $\alpha/2 + \beta/d = 0$.
    pub fn mirror(&self, inner: f64, distance: f64) -> Option<f64> {
        match *self {
            Self::Value(g) => Some(2.0 * g - inner),
            Self::Outflow => None,
            Self::Flux(q) => Some(inner + distance * q),
            Self::Robin { alpha, beta, gamma } => {
                let (value, gradient) = (0.5 * alpha, beta / distance);
                let scale = value + gradient;
                (scale != 0.0).then_some((gamma - (value - gradient) * inner) / scale)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrors_are_exact_on_a_linear_profile() {
        // u(x) = 1.5 - 0.7 x, boundary at x = 0.2 with its outward normal
        // towards increasing x.
        let u = |x: f64| 1.5 - 0.7 * x;
        let (alpha, beta) = (0.8, 2.5);
        let statements = [
            BoundaryData::Value(u(0.2)),
            BoundaryData::Flux(-0.7),
            BoundaryData::Robin {
                alpha,
                beta,
                gamma: alpha * u(0.2) - beta * 0.7,
            },
        ];
        for data in statements {
            for half in [0.05, 0.15, 0.4] {
                let outside = data.mirror(u(0.2 - half), 2.0 * half).unwrap();
                assert!((outside - u(0.2 + half)).abs() < 1e-14, "{data:?}, {half}");
            }
        }
    }

    #[test]
    fn a_robin_condition_that_cancels_has_no_mirror() {
        let data = BoundaryData::Robin {
            alpha: 2.0,
            beta: -0.5,
            gamma: 1.0,
        };
        assert_eq!(data.mirror(1.0, 0.5), None);
        assert!(data.mirror(1.0, 0.25).is_some());
    }
}
