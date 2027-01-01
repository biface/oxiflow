//! The boundary conditions of a domain, each with where it acts.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::boundary::target::{Placement, Selection};
use crate::boundary::{BoundaryCondition, BoundaryData, BoundarySite};
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::discretization::{Discretization, FieldSupport, FieldSupports};
use crate::mesh::{BoundaryRegion, Mesh};
use crate::model::{FieldDefinition, Transport};

/// A boundary condition with the nodes of its region and those it holds, on
/// the components of one field.
pub struct SitedCondition {
    condition: Arc<dyn BoundaryCondition>,
    placement: Placement,
    site: BoundarySite,
    constrained: Vec<usize>,
    /// First node of the region on the mesh of the domain.
    point: Option<usize>,
    /// Components an operator took the condition for, one bit each.
    read: AtomicU64,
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

    /// What the condition states about a component it constrains, at the
    /// first node of its region; `None` without data, or without a region.
    ///
    /// The end of a 1D grid is one node, and this is all there is to know. On
    /// a region of several nodes a condition may vary along it: ask
    /// [`BoundaryCondition::data`] at each point instead.
    ///
    /// Read it here rather than from the condition: a condition on the normal
    /// component is about the outward direction, and this method gives what
    /// it says of the component along the axis.
    ///
    /// # Errors
    ///
    /// Those of [`BoundaryCondition::data`].
    pub fn data(&self, ctx: &ComputeContext) -> Result<Option<BoundaryData>, OxiflowError> {
        let Some(point) = self.point else {
            return Ok(None);
        };
        let data = self
            .condition
            .data(self.site.mesh().coordinates(point), ctx)?;
        Ok(if self.placement.sign < 0.0 {
            data.map(BoundaryData::negated)
        } else {
            data
        })
    }

    /// The nodes whose value it sets, see
    /// [`BoundaryCondition::constrained_nodes`].
    pub fn constrained_nodes(&self) -> &[usize] {
        &self.constrained
    }

    /// Sign of the component along the axis for a positive datum: -1 for a
    /// condition on the normal component where the outward normal is opposite
    /// to the axis.
    pub(crate) fn sign(&self) -> f64 {
        self.placement.sign
    }

    /// Takes the condition as applied to `component`.
    pub(crate) fn mark_read(&self, component: usize) {
        let bit = component_bit(component);
        if self.read.load(Ordering::Relaxed) & bit == 0 {
            self.read.fetch_or(bit, Ordering::Relaxed);
        }
    }

    /// Applies the condition to one component of its field.
    fn apply(&self, values: &mut [f64], ctx: &ComputeContext) -> Result<(), OxiflowError> {
        if self.placement.sign > 0.0 {
            return self.condition.apply(values, ctx, &self.site);
        }
        // The action of the condition is about the outward direction: what it
        // states is applied in its place.
        if self.constrained.is_empty() {
            return Ok(());
        }
        let Some(BoundaryData::Value(value)) = self.data(ctx)? else {
            return Err(OxiflowError::PreconditionFailed {
                context: "BoundaryCondition::apply",
                message: format!(
                    "a {:?} condition holds the normal component at the lower end of an axis: \
                     only one that states a value can",
                    self.condition.boundary_type()
                ),
            });
        };
        for &node in &self.constrained {
            values[node] = value;
        }
        Ok(())
    }

    /// The components of the target in `state`, each with its index.
    ///
    /// # Errors
    ///
    /// `OxiflowError::TypeMismatch` for a state that is not made of fields;
    /// `OxiflowError::PreconditionFailed` for a component it does not have.
    fn columns<'s>(
        &self,
        state: &'s mut ContextValue,
    ) -> Result<impl Iterator<Item = &'s mut [f64]> + use<'_, 's>, OxiflowError> {
        let field = match state {
            ContextValue::Fields(fields) => {
                let len = fields.len();
                fields
                    .get_mut(self.placement.field)
                    .ok_or_else(|| missing("field", self.placement.field, len))?
            }
            single => single,
        };
        let (values, nodes) = match field {
            ContextValue::VectorField(matrix) => {
                let nodes = matrix.nrows();
                (matrix.as_mut_slice(), nodes)
            }
            other => {
                let field = other.as_scalar_field_mut()?;
                let nodes = field.len();
                (field.as_mut_slice(), nodes)
            }
        };
        let count = values.len() / nodes.max(1);
        let selection = &self.placement.selection;
        if let Selection::Only(indices) = selection {
            if let Some(&absent) = indices.iter().find(|&&i| i >= count) {
                return Err(missing("component", absent, count));
            }
        }
        let columns = values.chunks_exact_mut(nodes.max(1)).enumerate();
        Ok(columns
            .filter(|(component, _)| selection.contains(*component))
            .map(|(_, values)| values))
    }
}

fn missing(what: &str, index: usize, count: usize) -> OxiflowError {
    OxiflowError::PreconditionFailed {
        context: "Domain::boundary_conditions",
        message: format!("a boundary condition is on {what} {index}, but the state has {count}"),
    }
}

/// The bit of a component; those from 63 on share the last one.
fn component_bit(component: usize) -> u64 {
    1 << component.min(63)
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
pub struct DomainConditions {
    conditions: Vec<SitedCondition>,
    /// Names of the fields the model defines.
    fields: Vec<Cow<'static, str>>,
    /// Number of components of each field, known from the first state.
    components: OnceLock<Vec<usize>>,
}

impl DomainConditions {
    /// Resolves the `conditions` of a model that does not define its fields,
    /// on `mesh`. See [`with_fields`](Self::with_fields).
    ///
    /// # Errors
    ///
    /// Those of [`with_fields`](Self::with_fields).
    pub fn new(
        conditions: &[Arc<dyn BoundaryCondition>],
        mesh: &Arc<dyn Mesh>,
    ) -> Result<Self, OxiflowError> {
        Self::with_fields(conditions, &[], &FieldSupports::new(Arc::clone(mesh)), &[])
    }

    /// Resolves `conditions` on the `fields` of a model, placed on
    /// `supports`, for a domain that meets others on the regions
    /// `interfaces`.
    ///
    /// A condition on [`BoundaryRegion::Rest`] is placed on each region of the
    /// boundary that is not an interface, for the components of its target that no other condition
    /// constrains there; nowhere if they are all constrained.
    ///
    /// # Errors
    ///
    /// Those of [`Mesh::boundary_nodes`], for a condition on a region the
    /// mesh does not have; `OxiflowError::InvalidDomain` for a
    /// [`Target`](crate::boundary::Target) the model does not have and for two
    /// conditions on the rest of the boundary of one component; those of
    /// [`Mesh::boundary_regions`] for one; those of
    /// [`BoundaryCondition::check_on`].
    pub fn with_fields(
        conditions: &[Arc<dyn BoundaryCondition>],
        fields: &[FieldDefinition],
        supports: &FieldSupports,
        interfaces: &[BoundaryRegion],
    ) -> Result<Self, OxiflowError> {
        let mut sited = Vec::with_capacity(conditions.len());
        let mut place = |condition: &Arc<dyn BoundaryCondition>, region, placement: Placement| {
            if !placement.selection.is_empty() {
                sited.push(site(condition, region, placement, fields, supports)?);
            }
            Ok::<_, OxiflowError>(())
        };
        for (index, condition) in conditions.iter().enumerate() {
            condition.check_on(supports.mesh().as_ref())?;
            let target = condition.target();
            let region = condition.region();
            if region != Some(BoundaryRegion::Rest) {
                let placement = target.resolve(region.as_ref(), fields, supports)?;
                place(condition, region, placement)?;
                continue;
            }
            for region in supports.mesh().boundary_regions()? {
                if interfaces.contains(&region) {
                    continue;
                }
                let mut placement = target.resolve(Some(&region), fields, supports)?;
                for (other_index, other) in conditions.iter().enumerate() {
                    let rest = other.region() == Some(BoundaryRegion::Rest);
                    if other_index == index || !(rest || other.region() == Some(region)) {
                        continue;
                    }
                    let elsewhere = other.target().resolve(Some(&region), fields, supports)?;
                    if elsewhere.field != placement.field {
                        continue;
                    }
                    if rest && elsewhere.selection.intersects(&placement.selection) {
                        return Err(OxiflowError::InvalidDomain(
                            "two boundary conditions are placed on the rest of the boundary of \
                             the same field: only one can be"
                                .to_string(),
                        ));
                    }
                    placement.selection = placement.selection.without(&elsewhere.selection);
                }
                place(condition, Some(region), placement)?;
            }
        }
        Ok(Self {
            conditions: sited,
            fields: fields.iter().map(|f| f.name.clone()).collect(),
            components: OnceLock::new(),
        })
    }

    /// The conditions, in declaration order.
    pub fn iter(&self) -> std::slice::Iter<'_, SitedCondition> {
        self.conditions.iter()
    }

    /// The condition that holds on `region`, for a domain whose state is one
    /// value per node: the one declared last, since the conditions are applied
    /// in declaration order.
    ///
    /// Call it to apply the condition. The solver takes it as read, and
    /// refuses a run in which nothing reads a condition that holds no node.
    ///
    /// `None` too when the domain has several fields or components, which
    /// [`on_component`](Self::on_component) tells apart.
    pub fn on(&self, region: &BoundaryRegion) -> Option<&SitedCondition> {
        self.on_component(region, None, 0)
            .filter(|_| self.is_scalar())
    }

    /// The condition that holds on `region` for one component of the field
    /// named `field`; `None` designates the only field of the domain.
    ///
    /// As [`on`](Self::on), the solver takes the condition as read, for this
    /// component.
    pub fn on_component(
        &self,
        region: &BoundaryRegion,
        field: Option<&str>,
        component: usize,
    ) -> Option<&SitedCondition> {
        let sited = self.find(region, field, component)?;
        sited.mark_read(component);
        Some(sited)
    }

    /// The condition of [`on_component`](Self::on_component), without taking
    /// it as read.
    pub(crate) fn find(
        &self,
        region: &BoundaryRegion,
        field: Option<&str>,
        component: usize,
    ) -> Option<&SitedCondition> {
        let field = match field {
            Some(name) => self.field_index(name)?,
            None if self.fields.len() > 1 => return None,
            None => 0,
        };
        self.conditions.iter().rev().find(|c| {
            c.site.region() == Some(region)
                && c.placement.field == field
                && c.placement.selection.contains(component)
        })
    }

    /// Whether the state is one value per node, as far as is known: the
    /// number of components of a model that does not define its fields is
    /// that of its first state.
    pub(crate) fn is_scalar(&self) -> bool {
        self.fields.len() <= 1 && self.components.get().is_none_or(|c| c.as_slice() == [1])
    }

    /// The name of the field, if the model defines exactly one.
    pub(crate) fn only_field(&self) -> Option<&str> {
        match self.fields.as_slice() {
            [only] => Some(only),
            _ => None,
        }
    }

    /// Position of the field `name` in the state.
    pub(crate) fn field_index(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|field| field == name)
    }

    /// Whether the model of the domain defines its fields.
    pub(crate) fn defines_fields(&self) -> bool {
        !self.fields.is_empty()
    }

    /// Checks that each part of the boundary carries a condition, or is one
    /// of the `interfaces`, for every component of every field whose equation
    /// has spatial derivatives
    /// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    ///
    /// A model that does not define its fields is not checked, and a periodic
    /// grid has no boundary to cover.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain`, listing what is left uncovered; those
    /// of [`Mesh::boundary_regions`].
    pub(crate) fn check_coverage(
        &self,
        fields: &[FieldDefinition],
        supports: &FieldSupports,
        interfaces: &[BoundaryRegion],
    ) -> Result<(), OxiflowError> {
        let mesh = supports.mesh();
        let mut uncovered = Vec::new();
        for (field, definition) in fields.iter().enumerate() {
            if definition.transport == Transport::Local {
                continue;
            }
            let dimension = supports.of(&definition.name).spatial_dimension();
            let count = definition.rank.components(dimension);
            for region in mesh.boundary_regions()? {
                if interfaces.contains(&region) {
                    continue;
                }
                let left: Vec<_> = (0..count)
                    .filter(|&component| {
                        !self.conditions.iter().any(|c| {
                            c.site.region() == Some(&region)
                                && c.placement.field == field
                                && c.placement.selection.contains(component)
                        })
                    })
                    .collect();
                let which = match left.len() {
                    0 => continue,
                    n if n == count => String::new(),
                    _ => format!(" (components {left:?})"),
                };
                let region = mesh.region_name(&region);
                uncovered.push(format!("{}{which} on {region}", definition.name));
            }
        }
        if uncovered.is_empty() {
            return Ok(());
        }
        Err(OxiflowError::InvalidDomain(format!(
            "no boundary condition for {}; each part of the boundary needs one: Outflow leaves \
             it open, Neumann with a zero flux closes it, BoundaryRegion::Rest designates all of \
             these at once",
            uncovered.join(", ")
        )))
    }

    /// The unknowns two conditions or more hold, on a domain whose initial
    /// state is `state`.
    pub(crate) fn shared_unknowns(&self, state: &ContextValue) -> Vec<SharedUnknown> {
        self.observe(state);
        let counts = self.components.get().map_or(&[][..], Vec::as_slice);
        let mut holders: BTreeMap<(usize, usize, usize), Vec<Option<BoundaryRegion>>> =
            BTreeMap::new();
        for sited in &self.conditions {
            let field = sited.placement.field;
            for component in 0..counts.get(field).copied().unwrap_or(0) {
                if !sited.placement.selection.contains(component) {
                    continue;
                }
                for &node in &sited.constrained {
                    holders
                        .entry((field, component, node))
                        .or_default()
                        .push(sited.site.region().copied());
                }
            }
        }
        holders
            .into_iter()
            .filter(|(_, regions)| regions.len() > 1)
            .map(|((field, component, node), regions)| SharedUnknown {
                field: self.fields.get(field).cloned(),
                component,
                node,
                regions,
            })
            .collect()
    }

    /// Keeps the number of components of each field, from the first state.
    fn observe(&self, state: &ContextValue) {
        self.components.get_or_init(|| match state {
            ContextValue::Fields(fields) => fields.iter().map(component_count).collect(),
            single => vec![component_count(single)],
        });
    }

    /// Applies every condition to `state`, in declaration order, with `ctx`
    /// holding the variables they require.
    ///
    /// # Errors
    ///
    /// Those of [`BoundaryCondition::apply`]; `OxiflowError::TypeMismatch`
    /// for a state that is not made of fields, and
    /// `OxiflowError::PreconditionFailed` for a component it does not have.
    pub(crate) fn apply(
        &self,
        state: &mut ContextValue,
        ctx: &ComputeContext,
    ) -> Result<(), OxiflowError> {
        self.observe(state);
        for sited in &self.conditions {
            for values in sited.columns(state)? {
                sited.apply(values, ctx)?;
            }
        }
        Ok(())
    }

    /// Sets `derivative` to zero at the nodes the conditions declare, so
    /// that no integrator or Newton iteration moves them.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` if a declared node is outside the
    /// derivative; those of [`apply`](Self::apply) for its form.
    pub(crate) fn hold(&self, derivative: &mut ContextValue) -> Result<(), OxiflowError> {
        for sited in &self.conditions {
            if sited.constrained.is_empty() {
                continue;
            }
            for values in sited.columns(derivative)? {
                let len = values.len();
                for &i in &sited.constrained {
                    *values
                        .get_mut(i)
                        .ok_or_else(|| OxiflowError::PreconditionFailed {
                            context: "BoundaryCondition::constrained_nodes",
                            message: format!(
                                "node {i} is declared by a {:?} boundary condition, but the \
                                 state has {len} nodes",
                                sited.condition.boundary_type()
                            ),
                        })? = 0.0;
                }
            }
        }
        Ok(())
    }

    /// Checks that every condition takes effect: it holds nodes, or an
    /// operator read what it states, for each component it constrains.
    ///
    /// A condition that states no data acts by itself, through
    /// [`BoundaryCondition::apply`]; an outflow asks for the closure every
    /// operator already uses at an end without a condition.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed`, naming the condition.
    pub(crate) fn check_applied(&self, ctx: &ComputeContext) -> Result<(), OxiflowError> {
        let counts = self.components.get().map_or(&[][..], Vec::as_slice);
        for sited in &self.conditions {
            if !sited.constrained.is_empty() {
                continue;
            }
            let Placement {
                field, selection, ..
            } = &sited.placement;
            let read = sited.read.load(Ordering::Relaxed);
            let count = counts.get(*field).copied().unwrap_or(1);
            let unread =
                (0..count).find(|&c| selection.contains(c) && read & component_bit(c) == 0);
            let data = sited.data(ctx)?.filter(|d| *d != BoundaryData::Outflow);
            if let (Some(component), Some(data)) = (unread, data) {
                let mut place = sited
                    .site
                    .region()
                    .map_or_else(String::new, |r| sited.site.mesh().region_name(r));
                if let Some(name) = self.fields.get(*field) {
                    place.push_str(&format!(", field '{name}'"));
                }
                if count > 1 {
                    place.push_str(&format!(", component {component}"));
                }
                return Err(OxiflowError::PreconditionFailed {
                    context: "Domain::boundary_conditions",
                    message: format!(
                        "no spatial operator of this run applies the condition {data:?} on \
                         {place}; use an operator that reads the conditions of the domain \
                         (FDLaplacianCalculator, FDGradientCalculator, or a flux scheme with \
                         FluxBoundary::Conditions)"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Whether the domain has no boundary condition.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }
}

/// An unknown that several boundary conditions hold, such as the corner of two
/// walls ([DA-075](https://github.com/biface/oxiflow/issues/234)).
///
/// The condition declared last gives its value, since conditions are applied
/// in declaration order. Nothing is wrong when they give the same one;
/// [`Scenario::shared_unknowns`](crate::solver::Scenario::shared_unknowns)
/// lists these unknowns so that the order can be checked otherwise.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedUnknown {
    /// Name of the field; `None` for a model that does not define its fields.
    pub field: Option<Cow<'static, str>>,
    /// Component of the field.
    pub component: usize,
    /// Node of the mesh of the domain.
    pub node: usize,
    /// Regions of the conditions that hold it, in declaration order: the last
    /// one prevails. `None` for a condition that designates no region.
    pub regions: Vec<Option<BoundaryRegion>>,
}

fn component_count(field: &ContextValue) -> usize {
    match field {
        ContextValue::VectorField(matrix) => matrix.ncols(),
        _ => 1,
    }
}

/// Places `condition` on `region`: with the nodes of the region if the field
/// is on those of the domain mesh. Another support does not say which of its
/// unknowns are on a region of the boundary, even if it is a mesh: the ends of
/// a grid of midpoints are not those of the domain.
fn site(
    condition: &Arc<dyn BoundaryCondition>,
    region: Option<BoundaryRegion>,
    placement: Placement,
    fields: &[FieldDefinition],
    supports: &FieldSupports,
) -> Result<SitedCondition, OxiflowError> {
    let mesh = supports.mesh();
    let on_nodes = match fields.get(placement.field).map(|f| supports.of(&f.name)) {
        Some(FieldSupport::Mesh(support)) => Arc::ptr_eq(&support, mesh),
        Some(_) => false,
        None => true,
    };
    let mut site = match region {
        Some(region) => BoundarySite::new(Arc::clone(mesh), region)?,
        None => BoundarySite::without_nodes(Arc::clone(mesh), None),
    };
    let point = site.nodes().first().copied();
    if !on_nodes {
        site = BoundarySite::without_nodes(Arc::clone(mesh), region);
    }
    Ok(SitedCondition {
        constrained: condition.constrained_nodes(&site),
        condition: Arc::clone(condition),
        placement,
        site,
        point,
        read: AtomicU64::new(0),
    })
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

    #[test]
    fn a_state_of_several_values_needs_the_component() {
        let grid: Arc<dyn Mesh> = Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap());
        let end = grid.region("x_min").unwrap();
        let resolved = || DomainConditions::new(&[held(end, 1.0)], &grid).unwrap();
        let ctx = ComputeContext::new(0.0, 0.1);

        let conditions = resolved();
        let mut one = ContextValue::ScalarField(nalgebra::DVector::zeros(5));
        conditions.apply(&mut one, &ctx).unwrap();
        assert!(conditions.on(&end).is_some());

        let conditions = resolved();
        let mut two = ContextValue::VectorField(nalgebra::DMatrix::zeros(5, 2));
        conditions.apply(&mut two, &ctx).unwrap();
        assert!(conditions.on(&end).is_none());
        assert!(conditions.on_component(&end, None, 1).is_some());
        assert!(conditions.on_component(&end, Some("salt"), 1).is_none());

        // A flux scheme cannot tell which component it is given.
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        let ctx = ctx.with_boundary_conditions(Arc::new(conditions));
        let closure = crate::operators::FluxBoundary::Conditions;
        let error = closure.edges(&grid, &ctx).err().unwrap().to_string();
        assert!(error.contains("GhostCell"), "{error}");
    }
}
