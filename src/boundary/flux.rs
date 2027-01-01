//! # Module `boundary::flux`
//!
//! Neumann and Robin conditions: what they say is a flux, not a value
//! ([DA-075](https://github.com/biface/oxiflow/issues/234),
//! [#239](https://github.com/biface/oxiflow/issues/239)).
//!
//! $$\frac{\partial u}{\partial n} = q(x, t) \qquad
//!   \alpha u + \beta \frac{\partial u}{\partial n} = \gamma(x, t)$$
//!
//! q and γ are constant, functions of time, or an [`Expression`] of position
//! and time ([#276](https://github.com/biface/oxiflow/issues/276)); α and β are
//! constants. No operator reads a flux on an unstructured mesh before v0.12.0:
//! a run with one of these conditions there is refused.
//!
//! ∂/∂n is the derivative along the outward normal: a positive `q` makes $u$
//! grow towards the outside. It is the gradient and not the physical flux,
//! which depends on a coefficient of the model: heat entering at `Q` W/m²
//! through a wall of conductivity `k` is `q = Q / k`.
//!
//! ## How they act
//!
//! Neither condition touches the state: the nodes of the region stay
//! unknowns that evolve, and the spatial operator brings the flux into their
//! balance. The operators of the crate read the condition in the context:
//!
//! - [`FDLaplacianCalculator`] and [`FDGradientCalculator`], on the end node
//!   and its half cell;
//! - the flux schemes closed with [`FluxBoundary::Conditions`], through their
//!   ghost cells.
//!
//! A run in which no operator reads the condition is refused at its first
//! evaluation: the flux would be left out in silence.
//!
//! [`FDLaplacianCalculator`]: crate::context::calculators::FDLaplacianCalculator
//! [`FDGradientCalculator`]: crate::context::calculators::FDGradientCalculator
//! [`FluxBoundary::Conditions`]: crate::operators::FluxBoundary::Conditions

use std::sync::Arc;

use crate::boundary::value::PrescribedValue;
use crate::boundary::{BoundaryCondition, BoundaryData, BoundarySite, BoundaryType};
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::variable::ContextVariable;
use crate::expression::Expression;
use crate::mesh::{BoundaryRegion, Mesh};
use crate::model::traits::RequiresContext;

/// The `datum` of a condition at the point `x`, refused if it is not finite.
fn datum_at(
    datum: &PrescribedValue,
    what: &str,
    region: BoundaryRegion,
    x: &[f64],
    t: f64,
) -> Result<f64, OxiflowError> {
    let place = || format!("{what} condition on {region}, point {x:?}, t = {t}");
    let value = datum.at(x, t).map_err(|error| error.evaluated_for(place))?;
    finite(value, what, region, t)
}

/// Refuses a datum that is not finite, naming the condition and the time.
fn finite(value: f64, what: &str, region: BoundaryRegion, t: f64) -> Result<f64, OxiflowError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(OxiflowError::ExternalData(format!(
            "{what} condition on {region:?}: non-finite datum {value} at t = {t}"
        )))
    }
}

// ── Neumann ───────────────────────────────────────────────────────────────────

/// Neumann condition: $\partial u/\partial n = q$ on a region of the
/// boundary, constant, a function of time or an expression of position and
/// time.
///
/// `q = 0` closes the region: nothing diffuses through it.
///
/// # Examples
///
/// ```rust
/// use oxiflow::boundary::{BoundaryCondition, BoundaryData, Neumann};
/// use oxiflow::context::ComputeContext;
/// use oxiflow::mesh::{BoundaryRegion, FaceSide};
///
/// let lower = BoundaryRegion::Face { axis: 0, side: FaceSide::Lower };
/// let insulated = Neumann::constant(lower, 0.0);
/// let heated = Neumann::of_t(lower, |t| 1.0 + t);
///
/// let ctx = ComputeContext::new(2.0, 0.1);
/// assert_eq!(insulated.data(&[0.0], &ctx)?, Some(BoundaryData::Flux(0.0)));
/// assert_eq!(heated.data(&[0.0], &ctx)?, Some(BoundaryData::Flux(3.0)));
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Neumann {
    /// Boundary region the condition acts on.
    pub region: BoundaryRegion,
    flux: PrescribedValue,
}

impl Neumann {
    /// Creates a condition with the same outward derivative `flux` at every
    /// time.
    pub fn constant(region: BoundaryRegion, flux: f64) -> Self {
        Self::prescribed(region, PrescribedValue::Constant(flux))
    }

    /// Creates a condition with the outward derivative `flux(t)`, a pure
    /// function of time.
    pub fn of_t<F>(region: BoundaryRegion, flux: F) -> Self
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        Self::prescribed(region, PrescribedValue::OfTime(Arc::new(flux)))
    }

    /// Creates a condition with the outward derivative `flux(x, t)`, `x`
    /// being a position in the coordinates of the mesh.
    ///
    /// An expression that reads a coordinate the mesh does not have is refused
    /// by [`check_on`](BoundaryCondition::check_on), before the run.
    pub fn from_expression(region: BoundaryRegion, flux: impl Into<Expression>) -> Self {
        Self::prescribed(region, flux.into().into())
    }

    pub(crate) fn prescribed(region: BoundaryRegion, flux: PrescribedValue) -> Self {
        Self { region, flux }
    }
}

impl RequiresContext for Neumann {
    /// None: the time comes from [`ComputeContext::time`].
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl BoundaryCondition for Neumann {
    fn boundary_type(&self) -> BoundaryType {
        BoundaryType::Neumann
    }

    fn region(&self) -> Option<BoundaryRegion> {
        Some(self.region)
    }

    fn check_on(&self, mesh: &dyn Mesh) -> Result<(), OxiflowError> {
        self.flux.check_on(mesh, "Neumann", &self.region)
    }

    /// Leaves the state as is: the operators apply the flux.
    fn apply(
        &self,
        _values: &mut [f64],
        _ctx: &ComputeContext,
        _site: &BoundarySite,
    ) -> Result<(), OxiflowError> {
        Ok(())
    }

    /// The flux at the point `x` and the time of `ctx`.
    ///
    /// # Errors
    ///
    /// `OxiflowError::Expression` if it is an expression that has no value
    /// there, `OxiflowError::ExternalData` if it is not finite otherwise.
    fn data(&self, x: &[f64], ctx: &ComputeContext) -> Result<Option<BoundaryData>, OxiflowError> {
        let t = ctx.time();
        let flux = datum_at(&self.flux, "Neumann", self.region, x, t)?;
        Ok(Some(BoundaryData::Flux(flux)))
    }
}

// ── Robin ─────────────────────────────────────────────────────────────────────

/// Robin condition: $\alpha u + \beta\,\partial u/\partial n = \gamma$ on a
/// region of the boundary, $\gamma$ constant, a function of time or an
/// expression of position and time.
///
/// Convective exchange with a fluid at $u_\infty$, of coefficient $h$, through
/// a wall of conductivity $k$: $\alpha = h$, $\beta = k$,
/// $\gamma = h\,u_\infty$.
///
/// `beta` must not be zero for the finite-difference operators, which need
/// the derivative: $\alpha u = \gamma$ is a [`Dirichlet`](super::Dirichlet)
/// condition.
///
/// # Examples
///
/// ```rust
/// use oxiflow::boundary::{BoundaryCondition, BoundaryData, Robin};
/// use oxiflow::context::ComputeContext;
/// use oxiflow::mesh::{BoundaryRegion, FaceSide};
///
/// let wall = BoundaryRegion::Face { axis: 0, side: FaceSide::Upper };
/// // h = 10, k = 2, outside at 20.
/// let convection = Robin::constant(wall, 10.0, 2.0, 10.0 * 20.0);
///
/// let data = convection.data(&[1.0], &ComputeContext::new(0.0, 0.1))?.unwrap();
/// // At 25, the wall loses heat: u decreases towards the outside.
/// assert_eq!(data.outward_derivative(25.0), Some(-25.0));
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Robin {
    /// Boundary region the condition acts on.
    pub region: BoundaryRegion,
    /// Coefficient of the value.
    pub alpha: f64,
    /// Coefficient of the outward derivative.
    pub beta: f64,
    gamma: PrescribedValue,
}

impl Robin {
    /// Creates a condition with the same right-hand side at every time.
    pub fn constant(region: BoundaryRegion, alpha: f64, beta: f64, gamma: f64) -> Self {
        Self::prescribed(region, alpha, beta, PrescribedValue::Constant(gamma))
    }

    /// Creates a condition with the right-hand side `gamma(t)`, a pure
    /// function of time.
    pub fn of_t<F>(region: BoundaryRegion, alpha: f64, beta: f64, gamma: F) -> Self
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        Self::prescribed(
            region,
            alpha,
            beta,
            PrescribedValue::OfTime(Arc::new(gamma)),
        )
    }

    /// Creates a condition with the right-hand side `gamma(x, t)`, `x` being
    /// a position in the coordinates of the mesh.
    ///
    /// An expression that reads a coordinate the mesh does not have is refused
    /// by [`check_on`](BoundaryCondition::check_on), before the run.
    pub fn from_expression(
        region: BoundaryRegion,
        alpha: f64,
        beta: f64,
        gamma: impl Into<Expression>,
    ) -> Self {
        Self::prescribed(region, alpha, beta, gamma.into().into())
    }

    pub(crate) fn prescribed(
        region: BoundaryRegion,
        alpha: f64,
        beta: f64,
        gamma: PrescribedValue,
    ) -> Self {
        Self {
            region,
            alpha,
            beta,
            gamma,
        }
    }
}

impl RequiresContext for Robin {
    /// None: the time comes from [`ComputeContext::time`].
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl BoundaryCondition for Robin {
    fn boundary_type(&self) -> BoundaryType {
        BoundaryType::Robin
    }

    fn region(&self) -> Option<BoundaryRegion> {
        Some(self.region)
    }

    fn check_on(&self, mesh: &dyn Mesh) -> Result<(), OxiflowError> {
        self.gamma.check_on(mesh, "Robin", &self.region)
    }

    /// Leaves the state as is: the operators apply the flux.
    fn apply(
        &self,
        _values: &mut [f64],
        _ctx: &ComputeContext,
        _site: &BoundarySite,
    ) -> Result<(), OxiflowError> {
        Ok(())
    }

    /// The three coefficients at the point `x` and the time of `ctx`.
    ///
    /// # Errors
    ///
    /// `OxiflowError::Expression` if $\gamma$ is an expression that has no
    /// value there, `OxiflowError::ExternalData` if one of the three is not
    /// finite otherwise.
    fn data(&self, x: &[f64], ctx: &ComputeContext) -> Result<Option<BoundaryData>, OxiflowError> {
        let t = ctx.time();
        let checked = |value| finite(value, "Robin", self.region, t);
        Ok(Some(BoundaryData::Robin {
            alpha: checked(self.alpha)?,
            beta: checked(self.beta)?,
            gamma: datum_at(&self.gamma, "Robin", self.region, x, t)?,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{FaceSide, UniformGrid1D};

    const LOWER: BoundaryRegion = BoundaryRegion::Face {
        axis: 0,
        side: FaceSide::Lower,
    };

    #[test]
    fn data_that_are_not_finite_are_refused_with_the_region_and_the_time() {
        let ctx = ComputeContext::new(2.0, 0.1);
        let conditions: [Box<dyn BoundaryCondition>; 4] = [
            Box::new(Neumann::of_t(LOWER, |t| 1.0 / (t - 2.0))),
            Box::new(Robin::constant(LOWER, f64::NAN, 1.0, 1.0)),
            Box::new(Robin::constant(LOWER, 1.0, f64::INFINITY, 1.0)),
            Box::new(Robin::of_t(LOWER, 1.0, 1.0, |_| f64::NAN)),
        ];
        for condition in conditions {
            let Err(OxiflowError::ExternalData(message)) = condition.data(&[0.0], &ctx) else {
                panic!("{condition:?} accepted");
            };
            assert!(
                message.contains("Lower") && message.contains("t = 2"),
                "{message}"
            );
        }
    }

    #[test]
    fn coefficients_follow_the_time() {
        let robin = Robin::of_t(LOWER, 2.0, 3.0, |t| 10.0 * t);
        let data = robin.data(&[0.0], &ComputeContext::new(0.5, 0.1)).unwrap();
        assert_eq!(
            data,
            Some(BoundaryData::Robin {
                alpha: 2.0,
                beta: 3.0,
                gamma: 5.0
            })
        );
    }

    #[test]
    fn an_expression_is_evaluated_at_the_point_asked_for() {
        let (y, t) = (Expression::Coord(1), Expression::Time);
        let side = BoundaryRegion::Group(3);
        let neumann = Neumann::from_expression(side, t / y.clone());
        let robin = Robin::from_expression(side, 2.0, 3.0, 10.0 * y);
        let ctx = ComputeContext::new(0.5, 0.1);
        let x = [7.0, 0.25];
        assert_eq!(
            neumann.data(&x, &ctx).unwrap(),
            Some(BoundaryData::Flux(2.0))
        );
        let (alpha, beta, gamma) = (2.0, 3.0, 2.5);
        assert_eq!(
            robin.data(&x, &ctx).unwrap(),
            Some(BoundaryData::Robin { alpha, beta, gamma })
        );
        let error = neumann.data(&[7.0, 0.0], &ctx).unwrap_err().to_string();
        let place = "Neumann condition on group_3, point [7.0, 0.0], t = 0.5";
        assert!(error.contains(place), "{error}");

        let line = UniformGrid1D::new(3, 0.0, 1.0).unwrap();
        for result in [neumann.check_on(&line), robin.check_on(&line)] {
            assert!(matches!(result, Err(OxiflowError::InvalidDomain(_))));
        }
    }
}
