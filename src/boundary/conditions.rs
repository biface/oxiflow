//! The boundary conditions of a domain, each with where it acts.

use std::sync::Arc;

use crate::boundary::{BoundaryCondition, BoundarySite};
use crate::context::error::OxiflowError;
use crate::mesh::{BoundaryRegion, Mesh};

/// A boundary condition with the nodes of its region and those it holds.
pub struct SitedCondition {
    condition: Arc<dyn BoundaryCondition>,
    site: BoundarySite,
    constrained: Vec<usize>,
}

impl SitedCondition {
    /// The condition.
    pub fn condition(&self) -> &dyn BoundaryCondition {
        self.condition.as_ref()
    }

    /// The nodes of its region.
    pub fn site(&self) -> &BoundarySite {
        &self.site
    }

    /// The nodes whose value it sets, see
    /// [`BoundaryCondition::constrained_nodes`].
    pub fn constrained_nodes(&self) -> &[usize] {
        &self.constrained
    }
}

/// The boundary conditions of a domain, in declaration order, resolved on its
/// mesh ([DA-075](https://github.com/biface/oxiflow/issues/234)).
///
/// The solver works them out once per run and places them in the
/// [`ComputeContext`](crate::context::ComputeContext::boundary_conditions):
/// a spatial scheme reads there what holds at the boundary, instead of being
/// given it a second time.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::boundary::{BoundaryCondition, BoundaryType, Dirichlet, DomainConditions};
/// use oxiflow::mesh::{BoundaryRegion, FaceSide, Mesh, UniformGrid1D};
///
/// let grid: Arc<dyn Mesh> = Arc::new(UniformGrid1D::new(5, 0.0, 1.0)?);
/// let face = |side| BoundaryRegion::Face { axis: 0, side };
/// let hot: Arc<dyn BoundaryCondition> = Arc::new(Dirichlet::constant(face(FaceSide::Lower), 1.0));
///
/// let conditions = DomainConditions::new(&[hot], &grid)?;
/// let held = conditions.on(&face(FaceSide::Lower)).unwrap();
/// assert_eq!(held.condition().boundary_type(), BoundaryType::Dirichlet);
/// assert_eq!(held.constrained_nodes(), [0]);
/// assert!(conditions.on(&face(FaceSide::Upper)).is_none());
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
pub struct DomainConditions(Vec<SitedCondition>);

impl DomainConditions {
    /// Resolves `conditions` on `mesh`.
    ///
    /// # Errors
    ///
    /// Those of [`Mesh::boundary_nodes`], for a condition on a region the
    /// mesh does not have.
    pub fn new(
        conditions: &[Arc<dyn BoundaryCondition>],
        mesh: &Arc<dyn Mesh>,
    ) -> Result<Self, OxiflowError> {
        conditions
            .iter()
            .map(|condition| {
                let site = BoundarySite::of(condition.as_ref(), Arc::clone(mesh))?;
                Ok(SitedCondition {
                    constrained: condition.constrained_nodes(&site),
                    condition: Arc::clone(condition),
                    site,
                })
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }

    /// The conditions, in declaration order.
    pub fn iter(&self) -> std::slice::Iter<'_, SitedCondition> {
        self.0.iter()
    }

    /// The condition that holds on `region`: the one declared last, since the
    /// conditions are applied in declaration order.
    pub fn on(&self, region: &BoundaryRegion) -> Option<&SitedCondition> {
        self.0
            .iter()
            .rev()
            .find(|c| c.site.region() == Some(region))
    }

    /// Whether the domain has no boundary condition.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
