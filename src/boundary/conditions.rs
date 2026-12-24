//! The boundary conditions of a domain, each with where it acts.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::boundary::{BoundaryCondition, BoundaryData, BoundarySite};
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::mesh::{BoundaryRegion, Mesh};

/// A boundary condition with the nodes of its region and those it holds.
pub struct SitedCondition {
    condition: Arc<dyn BoundaryCondition>,
    site: BoundarySite,
    constrained: Vec<usize>,
    /// Whether an operator took the condition to apply it.
    read: AtomicBool,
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

    /// What the condition states at the first node of its region; `None`
    /// without data, or without a node.
    pub(crate) fn data(&self, ctx: &ComputeContext) -> Result<Option<BoundaryData>, OxiflowError> {
        match self.site.nodes().first() {
            Some(&node) => self.condition.data(self.site.mesh().coordinates(node), ctx),
            None => Ok(None),
        }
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
                    read: AtomicBool::new(false),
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
    ///
    /// Call it to apply the condition. The solver takes it as read, and
    /// refuses a run in which nothing reads a condition that holds no node.
    pub fn on(&self, region: &BoundaryRegion) -> Option<&SitedCondition> {
        let sited = self.find(region)?;
        sited.read.store(true, Ordering::Relaxed);
        Some(sited)
    }

    /// The condition on `region`, without taking it as read.
    pub(crate) fn find(&self, region: &BoundaryRegion) -> Option<&SitedCondition> {
        self.0
            .iter()
            .rev()
            .find(|c| c.site.region() == Some(region))
    }

    /// Checks that every condition takes effect: it holds nodes, or an
    /// operator read what it states.
    ///
    /// A condition that states no data acts by itself, through
    /// [`BoundaryCondition::apply`]; an outflow asks for the closure every
    /// operator already uses at an end without a condition.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed`, naming the condition.
    pub(crate) fn check_applied(&self, ctx: &ComputeContext) -> Result<(), OxiflowError> {
        for sited in &self.0 {
            if !sited.constrained.is_empty() || sited.read.load(Ordering::Relaxed) {
                continue;
            }
            let data = sited.data(ctx)?.filter(|d| *d != BoundaryData::Outflow);
            if let Some(data) = data {
                return Err(OxiflowError::PreconditionFailed {
                    context: "Domain::boundary_conditions",
                    message: format!(
                        "no spatial operator of this run applies the condition {data:?} on \
                         {:?}; use an operator that reads the conditions of the domain \
                         (FDLaplacianCalculator, FDGradientCalculator, or a flux scheme with \
                         FluxBoundary::Conditions)",
                        sited.site.region()
                    ),
                });
            }
        }
        Ok(())
    }

    /// Whether the domain has no boundary condition.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
