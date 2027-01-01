//! # Module `boundary::outflow`
//!
//! Outflow condition: the field leaves the domain through a region, and the
//! condition says nothing about it
//! ([DA-075](https://github.com/biface/oxiflow/issues/234),
//! [#239](https://github.com/biface/oxiflow/issues/239)).
//!
//! It states neither a value nor a flux: the spatial operator closes its
//! stencil from the inside, with the one-sided formula it uses at an end
//! without any condition. That is a choice of the discretisation, exact for a
//! profile that keeps its slope across the boundary, and not a law of
//! physics. It suits a region the flow only leaves. Declaring it says that
//! the region was not forgotten.

use crate::boundary::{BoundaryCondition, BoundaryData, BoundarySite, BoundaryType};
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::variable::ContextVariable;
use crate::mesh::BoundaryRegion;
use crate::model::traits::RequiresContext;

/// Outflow condition on a region of the boundary; see the
/// [module documentation](self).
///
/// With [`FluxBoundary::Conditions`](crate::operators::FluxBoundary::Conditions),
/// the cells whose stencil reaches outside take the divergence of the
/// nearest cell whose stencil does not, as
/// [`FluxBoundary::Truncation`](crate::operators::FluxBoundary::Truncation)
/// does at both ends.
///
/// # Examples
///
/// ```rust
/// use oxiflow::boundary::{BoundaryCondition, BoundaryType, Outflow};
/// use oxiflow::mesh::{BoundaryRegion, FaceSide};
///
/// let outlet = Outflow::new(BoundaryRegion::Face { axis: 0, side: FaceSide::Upper });
/// assert_eq!(outlet.boundary_type(), BoundaryType::Outflow);
/// ```
#[derive(Debug, Clone)]
pub struct Outflow {
    /// Boundary region the condition acts on.
    pub region: BoundaryRegion,
}

impl Outflow {
    /// Creates an outflow condition on `region`.
    pub fn new(region: BoundaryRegion) -> Self {
        Self { region }
    }
}

impl RequiresContext for Outflow {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl BoundaryCondition for Outflow {
    fn boundary_type(&self) -> BoundaryType {
        BoundaryType::Outflow
    }

    fn region(&self) -> Option<BoundaryRegion> {
        Some(self.region)
    }

    /// Leaves the state as is.
    fn apply(
        &self,
        _values: &mut [f64],
        _ctx: &ComputeContext,
        _site: &BoundarySite,
    ) -> Result<(), OxiflowError> {
        Ok(())
    }

    fn data(
        &self,
        _x: &[f64],
        _ctx: &ComputeContext,
    ) -> Result<Option<BoundaryData>, OxiflowError> {
        Ok(Some(BoundaryData::Outflow))
    }
}
