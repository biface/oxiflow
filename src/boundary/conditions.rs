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
    /// Resolves `conditions` on `mesh`. A condition on
    /// [`BoundaryRegion::Rest`] is placed on each region that no other
    /// condition designates; on none if they designate them all.
    ///
    /// # Errors
    ///
    /// Those of [`Mesh::boundary_nodes`], for a condition on a region the
    /// mesh does not have; `OxiflowError::InvalidDomain` for two conditions
    /// on the rest of the boundary, and those of [`Mesh::boundary_regions`]
    /// for one.
    pub fn new(
        conditions: &[Arc<dyn BoundaryCondition>],
        mesh: &Arc<dyn Mesh>,
    ) -> Result<Self, OxiflowError> {
        let rest = rest_of_boundary(conditions, mesh.as_ref())?;
        let mut sited = Vec::with_capacity(conditions.len());
        let mut place = |condition: &Arc<dyn BoundaryCondition>, site: BoundarySite| {
            sited.push(SitedCondition {
                constrained: condition.constrained_nodes(&site),
                condition: Arc::clone(condition),
                site,
                read: AtomicBool::new(false),
            });
        };
        for condition in conditions {
            if condition.region() == Some(BoundaryRegion::Rest) {
                for &region in &rest {
                    place(condition, BoundarySite::new(Arc::clone(mesh), region)?);
                }
            } else {
                let site = BoundarySite::of(condition.as_ref(), Arc::clone(mesh))?;
                place(condition, site);
            }
        }
        Ok(Self(sited))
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
                         {}; use an operator that reads the conditions of the domain \
                         (FDLaplacianCalculator, FDGradientCalculator, or a flux scheme with \
                         FluxBoundary::Conditions)",
                        sited
                            .site
                            .region()
                            .map_or_else(String::new, |r| sited.site.mesh().region_name(r))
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

/// The regions of the boundary of `mesh` that no condition designates, if a
/// condition is about them.
fn rest_of_boundary(
    conditions: &[Arc<dyn BoundaryCondition>],
    mesh: &dyn Mesh,
) -> Result<Vec<BoundaryRegion>, OxiflowError> {
    let designated: Vec<_> = conditions.iter().filter_map(|c| c.region()).collect();
    match designated
        .iter()
        .filter(|&&region| region == BoundaryRegion::Rest)
        .count()
    {
        0 => Ok(Vec::new()),
        1 => {
            let mut regions = mesh.boundary_regions()?;
            regions.retain(|region| !designated.contains(region));
            Ok(regions)
        }
        n => Err(OxiflowError::InvalidDomain(format!(
            "{n} boundary conditions are placed on the rest of the boundary: only one can be"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{Dirichlet, Neumann, Outflow};
    use crate::mesh::{NodeCoordinates, UniformGrid1D, UnstructuredMesh2D};

    /// A unit square of two triangles, with its left and bottom sides in
    /// regions of their own.
    fn square() -> Arc<dyn Mesh> {
        let nodes = NodeCoordinates::new([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        let mesh = UnstructuredMesh2D::new(nodes, vec![[0, 1, 2], [0, 2, 3]])
            .and_then(|m| m.with_boundary_regions([([0, 3], 1), ([0, 1], 2)]))
            .unwrap();
        Arc::new(mesh)
    }

    fn held(region: BoundaryRegion, value: f64) -> Arc<dyn BoundaryCondition> {
        Arc::new(Dirichlet::constant(region, value))
    }

    fn regions(conditions: &DomainConditions) -> Vec<Option<&BoundaryRegion>> {
        conditions.iter().map(|c| c.site().region()).collect()
    }

    #[test]
    fn the_rest_is_what_the_other_conditions_leave_wherever_they_are_declared() {
        let mesh = square();
        let left = BoundaryRegion::Group(1);
        let conditions = [held(BoundaryRegion::Rest, 0.0), held(left, 1.0)];
        let conditions = DomainConditions::new(&conditions, &mesh).unwrap();
        let expected = [0, 2, 1].map(BoundaryRegion::Group);
        assert_eq!(regions(&conditions), expected.each_ref().map(Some));
        let nodes: Vec<_> = conditions.iter().map(|c| c.constrained_nodes()).collect();
        assert_eq!(nodes, [vec![1, 2, 3], vec![0, 1], vec![0, 3]]);
        // An operator finds it on each region.
        assert!(conditions.on(&BoundaryRegion::Group(2)).is_some());
    }

    #[test]
    fn nothing_is_left_to_the_rest_when_every_region_is_designated() {
        let grid: Arc<dyn Mesh> = Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap());
        let at = |name| grid.region(name).unwrap();
        let conditions = [
            held(at("x_min"), 1.0),
            Arc::new(Outflow::new(at("x_max"))) as _,
            Arc::new(Neumann::constant(BoundaryRegion::Rest, 0.0)) as _,
        ];
        let conditions = DomainConditions::new(&conditions, &grid).unwrap();
        assert_eq!(conditions.iter().count(), 2);
    }

    #[test]
    fn a_second_condition_on_the_rest_is_refused() {
        let conditions = [0.0, 1.0].map(|v| held(BoundaryRegion::Rest, v));
        assert!(matches!(
            DomainConditions::new(&conditions, &square()),
            Err(OxiflowError::InvalidDomain(_))
        ));
    }

    #[test]
    fn a_site_cannot_be_the_rest() {
        assert!(matches!(
            BoundarySite::new(square(), BoundaryRegion::Rest),
            Err(OxiflowError::PreconditionFailed { .. })
        ));
    }
}
