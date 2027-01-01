//! Where a boundary condition acts: the nodes of its region.

use std::sync::{Arc, OnceLock};

use crate::boundary::BoundaryCondition;
use crate::context::error::OxiflowError;
use crate::mesh::{BoundaryNode, BoundaryRegion, Mesh};

/// The region of a boundary condition, resolved on the mesh of its domain
/// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
///
/// A condition says which region it is about; which nodes these are is
/// worked out once by the solver, for a whole run, and given to
/// [`BoundaryCondition::apply`] and to
/// [`BoundaryCondition::constrained_nodes`].
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::boundary::BoundarySite;
/// use oxiflow::mesh::{BoundaryRegion, FaceSide, UniformGrid1D};
///
/// let grid = Arc::new(UniformGrid1D::new(5, 0.0, 1.0)?);
/// let outlet = BoundaryRegion::Face { axis: 0, side: FaceSide::Upper };
/// let site = BoundarySite::new(grid, outlet)?;
/// assert_eq!(site.nodes(), [4]);
/// assert_eq!(site.neighbours()?[0].inner, 3);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
pub struct BoundarySite {
    mesh: Arc<dyn Mesh>,
    region: Option<BoundaryRegion>,
    nodes: Vec<usize>,
    /// Resolved when first asked for: a condition that sets a value does not
    /// need it, and an unstructured mesh refuses it.
    neighbours: OnceLock<Vec<BoundaryNode>>,
}

impl BoundarySite {
    /// The site of `region` on `mesh`.
    ///
    /// # Errors
    ///
    /// Those of [`Mesh::boundary_nodes`], for a region the mesh does not
    /// have; `OxiflowError::PreconditionFailed` for
    /// [`BoundaryRegion::Rest`], which depends on the other conditions of the
    /// domain and is worked out by
    /// [`DomainConditions`](crate::boundary::DomainConditions).
    pub fn new(mesh: Arc<dyn Mesh>, region: BoundaryRegion) -> Result<Self, OxiflowError> {
        if region == BoundaryRegion::Rest {
            return Err(OxiflowError::PreconditionFailed {
                context: "BoundarySite",
                message: "the rest of the boundary depends on the other conditions of the domain"
                    .to_string(),
            });
        }
        let nodes = mesh.boundary_nodes(&region)?;
        Ok(Self {
            mesh,
            region: Some(region),
            nodes,
            neighbours: OnceLock::new(),
        })
    }

    /// The site of `condition` on `mesh`: that of its
    /// [`region`](BoundaryCondition::region), or a site without nodes if it
    /// designates none.
    ///
    /// # Errors
    ///
    /// Those of [`new`](Self::new).
    pub fn of(
        condition: &(impl BoundaryCondition + ?Sized),
        mesh: Arc<dyn Mesh>,
    ) -> Result<Self, OxiflowError> {
        match condition.region() {
            Some(region) => Self::new(mesh, region),
            None => Ok(Self::without_nodes(mesh, None)),
        }
    }

    /// A site no unknown of which is known: that of a condition that
    /// designates no region, or of a field whose support does not say which
    /// of its unknowns are on `region`.
    pub(crate) fn without_nodes(mesh: Arc<dyn Mesh>, region: Option<BoundaryRegion>) -> Self {
        Self {
            mesh,
            region,
            nodes: Vec::new(),
            neighbours: OnceLock::from(Vec::new()),
        }
    }

    /// The mesh of the domain.
    pub fn mesh(&self) -> &dyn Mesh {
        self.mesh.as_ref()
    }

    /// The region, if the condition designates one.
    pub fn region(&self) -> Option<&BoundaryRegion> {
        self.region.as_ref()
    }

    /// The nodes of the region; none for a condition that designates no
    /// region, or for a field that is not on the nodes of the domain mesh.
    pub fn nodes(&self) -> &[usize] {
        &self.nodes
    }

    /// The nodes of the region, each with its first neighbour along the
    /// inward normal.
    ///
    /// # Errors
    ///
    /// Those of [`Mesh::boundary_neighbours`]: an unstructured mesh has no
    /// such neighbour.
    pub fn neighbours(&self) -> Result<&[BoundaryNode], OxiflowError> {
        if let Some(neighbours) = self.neighbours.get() {
            return Ok(neighbours);
        }
        let neighbours = match &self.region {
            Some(region) => self.mesh.boundary_neighbours(region)?,
            None => Vec::new(),
        };
        Ok(self.neighbours.get_or_init(|| neighbours))
    }
}

// ── Test helper ───────────────────────────────────────────────────────────────

/// Resolves the site of a condition and uses it at once, for the unit tests
/// of the conditions.
#[cfg(test)]
pub(crate) trait OnMesh: BoundaryCondition {
    fn apply_on(
        &self,
        state: &mut nalgebra::DVector<f64>,
        ctx: &crate::context::ComputeContext,
        mesh: &Arc<impl Mesh + 'static>,
    ) -> Result<(), OxiflowError> {
        let site = BoundarySite::of(self, Arc::clone(mesh) as Arc<dyn Mesh>)?;
        self.apply(state.as_mut_slice(), ctx, &site)
    }

    fn constrained_on(&self, mesh: &Arc<impl Mesh + 'static>) -> Result<Vec<usize>, OxiflowError> {
        let site = BoundarySite::of(self, Arc::clone(mesh) as Arc<dyn Mesh>)?;
        Ok(self.constrained_nodes(&site))
    }
}

#[cfg(test)]
impl<C: BoundaryCondition + ?Sized> OnMesh for C {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{NodeCoordinates, UnstructuredMesh2D};

    #[test]
    fn a_site_without_neighbours_still_gives_its_nodes() {
        let nodes = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let mesh = UnstructuredMesh2D::new(NodeCoordinates::new(nodes), vec![[0, 1, 2]]).unwrap();
        let site = BoundarySite::new(Arc::new(mesh), BoundaryRegion::Group(0)).unwrap();
        assert_eq!(site.nodes(), [0, 1, 2]);
        assert!(matches!(
            site.neighbours(),
            Err(OxiflowError::PreconditionFailed { .. })
        ));
        assert_eq!(site.mesh().spatial_dimension(), 2);
    }
}
