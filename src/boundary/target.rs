//! What a boundary condition constrains: a field, and which of its
//! components.
//!
//! A condition acts on the only field of the domain, on every component,
//! unless [`BoundaryCondition::targeting`] gives it a [`Target`]. The solver
//! applies it to each component in turn, so that a condition is written once,
//! for one value per node.

use std::borrow::Cow;

use crate::boundary::{
    BoundaryCondition, BoundaryData, BoundaryLocation, BoundarySite, BoundaryType,
};
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::quantity::PhysicalQuantity;
use crate::context::variable::ContextVariable;
use crate::discretization::{Discretization, FieldSupports};
use crate::mesh::{BoundaryNode, BoundaryRegion, FaceSide, Mesh};
use crate::model::traits::RequiresContext;
use crate::model::{FieldDefinition, FieldRank, Transport};

/// The components of a field a boundary condition constrains.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Components {
    /// Every one: a no-slip wall, the same concentration for every species.
    #[default]
    All,
    /// Those of these indices.
    Only(Vec<usize>),
    /// The component of a [`FieldRank::Vector`] field along the outward
    /// normal, $u \cdot n$: a slip wall, the velocity of an inflow, which is
    /// negative.
    ///
    /// Applied on 1D grids; refused elsewhere until v0.11.5
    /// ([#240](https://github.com/biface/oxiflow/issues/240)).
    Normal,
    /// Those of a [`FieldRank::Vector`] field along the boundary. In 1D
    /// there is none, and the condition constrains nothing; refused
    /// elsewhere, as [`Normal`](Self::Normal).
    Tangential,
}

/// How a target designates its field.
#[derive(Debug, Clone, PartialEq, Eq)]
enum FieldSelector {
    Name(Cow<'static, str>),
    Quantity(PhysicalQuantity),
}

impl std::fmt::Display for FieldSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Name(name) => write!(f, "the field '{name}'"),
            Self::Quantity(quantity) => write!(f, "the field of {quantity:?}"),
        }
    }
}

/// The field and the components a boundary condition constrains
/// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
///
/// The default is every component of the only field of the domain. A model
/// that defines several fields needs the target to designate one.
///
/// # Examples
///
/// ```rust
/// use oxiflow::boundary::{BoundaryCondition, Components, Dirichlet, Target};
/// use oxiflow::context::PhysicalQuantity;
/// use oxiflow::mesh::{Mesh, UniformGrid1D};
///
/// let column = UniformGrid1D::new(5, 0.0, 1.0)?;
/// let feed = Dirichlet::constant(column.region("x_min")?, 1.0);
///
/// // The second species only.
/// let second = feed.clone().targeting(Target::components([1]));
/// // Every component of one field, by its name or its quantity.
/// let mobile = feed.clone().targeting(Target::field("mobile"));
/// let heat = feed.targeting(Target::quantity(PhysicalQuantity::temperature()));
/// // A slip wall.
/// let wall = Dirichlet::constant(column.region("x_max")?, 0.0)
///     .targeting(Target::field("velocity").with(Components::Normal));
/// # let _ = (second, mobile, heat, wall);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Target {
    field: Option<FieldSelector>,
    components: Components,
}

impl Target {
    /// Every component of the field of this name.
    pub fn field(name: impl Into<Cow<'static, str>>) -> Self {
        Self {
            field: Some(FieldSelector::Name(name.into())),
            ..Self::default()
        }
    }

    /// Every component of the field of this quantity.
    pub fn quantity(quantity: PhysicalQuantity) -> Self {
        Self {
            field: Some(FieldSelector::Quantity(quantity)),
            ..Self::default()
        }
    }

    /// These components of the only field of the domain.
    pub fn components(indices: impl IntoIterator<Item = usize>) -> Self {
        Self::default().with(Components::Only(indices.into_iter().collect()))
    }

    /// The same field, with these components.
    pub fn with(mut self, components: Components) -> Self {
        self.components = components;
        self
    }

    /// What the target is on `region`, for a model that defines `fields`,
    /// placed on `supports`.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` for a field that is not defined or that
    /// takes no condition, for a missing one among several, and for
    /// components the field does not have.
    pub(crate) fn resolve(
        &self,
        region: Option<&BoundaryRegion>,
        fields: &[FieldDefinition],
        supports: &FieldSupports,
    ) -> Result<Placement, OxiflowError> {
        let invalid = |message: String| Err(OxiflowError::InvalidDomain(message));
        let field = match &self.field {
            None if fields.len() > 1 => {
                return invalid(format!(
                    "a boundary condition must designate its field among those of the model: {}",
                    names(fields)
                ));
            }
            None => 0,
            Some(selector) => {
                let designated = fields.iter().position(|f| match selector {
                    FieldSelector::Name(name) => f.name == *name,
                    FieldSelector::Quantity(quantity) => f.quantity == *quantity,
                });
                let Some(field) = designated else {
                    return invalid(format!(
                        "a boundary condition is on {selector}, which the model does not \
                         define; its fields are: {}",
                        names(fields)
                    ));
                };
                field
            }
        };
        let definition = fields.get(field);
        if let Some(f) = definition.filter(|f| f.transport == Transport::Local) {
            return invalid(format!(
                "field '{}' takes no boundary condition: its equation has no spatial derivative",
                f.name
            ));
        }
        let dimension = definition.map_or_else(
            || supports.mesh().spatial_dimension(),
            |f| supports.of(&f.name).spatial_dimension(),
        );
        let count = definition.map(|f| f.rank.components(dimension));
        let placed = |selection| Placement {
            field,
            selection,
            sign: 1.0,
        };
        match &self.components {
            Components::All => Ok(placed(match count {
                Some(count) => Selection::Only((0..count).collect()),
                None => Selection::AllBut(Vec::new()),
            })),
            Components::Only(indices) => {
                if let Some(&index) = indices.iter().find(|&&i| count.is_some_and(|n| i >= n)) {
                    return invalid(format!(
                        "a boundary condition is on component {index} of a field that has {}",
                        count.unwrap_or_default()
                    ));
                }
                Ok(placed(Selection::Only(indices.clone())))
            }
            directional => {
                if definition.map(|f| f.rank) != Some(FieldRank::Vector) {
                    return invalid(format!(
                        "{directional:?} components are those of a field the model defines with \
                         FieldRank::Vector"
                    ));
                }
                let Some(BoundaryRegion::Face { axis: 0, side }) =
                    region.filter(|_| dimension == 1)
                else {
                    return invalid(format!(
                        "{directional:?} components are applied at the ends of a 1D grid only, \
                         not on {}",
                        region.map_or_else(|| "no region".to_string(), |r| r.to_string())
                    ));
                };
                if *directional == Components::Tangential {
                    return Ok(placed(Selection::Only(Vec::new())));
                }
                Ok(Placement {
                    sign: match side {
                        FaceSide::Lower => -1.0,
                        FaceSide::Upper => 1.0,
                    },
                    ..placed(Selection::Only(vec![0]))
                })
            }
        }
    }
}

fn names(fields: &[FieldDefinition]) -> String {
    if fields.is_empty() {
        return "none".to_string();
    }
    let names: Vec<_> = fields.iter().map(|f| f.name.as_ref()).collect();
    names.join(", ")
}

/// A target resolved on one region.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Placement {
    /// Index of the field, 0 for a model that defines none.
    pub(crate) field: usize,
    pub(crate) selection: Selection,
    /// Sign of the component along the axis for a positive datum: -1 for the
    /// normal component where the outward normal is opposite to the axis.
    pub(crate) sign: f64,
}

/// A set of components. How many a field has is not known before its state,
/// for a model that does not define its fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Selection {
    AllBut(Vec<usize>),
    Only(Vec<usize>),
}

impl Selection {
    pub(crate) fn contains(&self, component: usize) -> bool {
        match self {
            Self::AllBut(left_out) => !left_out.contains(&component),
            Self::Only(indices) => indices.contains(&component),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Only(indices) if indices.is_empty())
    }

    /// The components of `self` that are not in `other`.
    pub(crate) fn without(&self, other: &Self) -> Self {
        let outside = |indices: &[usize]| -> Vec<usize> {
            let left = indices.iter().filter(|&&i| !other.contains(i));
            left.copied().collect()
        };
        match (self, other) {
            (Self::Only(indices), _) => Self::Only(outside(indices)),
            (Self::AllBut(left_out), Self::Only(indices)) => {
                Self::AllBut([left_out.as_slice(), indices.as_slice()].concat())
            }
            (Self::AllBut(left_out), Self::AllBut(others)) => {
                let kept = others.iter().filter(|i| !left_out.contains(i));
                Self::Only(kept.copied().collect())
            }
        }
    }

    pub(crate) fn intersects(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Only(indices), set) | (set, Self::Only(indices)) => {
                indices.iter().any(|&i| set.contains(i))
            }
            // Both leave out a few components of a field that may have more.
            (Self::AllBut(_), Self::AllBut(_)) => true,
        }
    }
}

/// A boundary condition with a [`Target`], see
/// [`BoundaryCondition::targeting`].
#[derive(Debug, Clone)]
pub struct Targeted<C> {
    condition: C,
    target: Target,
}

impl<C> Targeted<C> {
    pub(crate) fn new(condition: C, target: Target) -> Self {
        Self { condition, target }
    }
}

impl<C: RequiresContext> RequiresContext for Targeted<C> {
    fn required_variables(&self) -> Vec<ContextVariable> {
        self.condition.required_variables()
    }

    fn optional_variables(&self) -> Vec<ContextVariable> {
        self.condition.optional_variables()
    }

    fn depends_on(&self) -> Vec<ContextVariable> {
        self.condition.depends_on()
    }

    fn priority(&self) -> u32 {
        self.condition.priority()
    }
}

impl<C: BoundaryCondition> BoundaryCondition for Targeted<C> {
    fn boundary_type(&self) -> BoundaryType {
        self.condition.boundary_type()
    }

    fn location(&self) -> Option<BoundaryLocation> {
        self.condition.location()
    }

    fn region(&self) -> Option<BoundaryRegion> {
        self.condition.region()
    }

    fn target(&self) -> Target {
        self.target.clone()
    }

    fn apply(
        &self,
        values: &mut [f64],
        ctx: &ComputeContext,
        site: &BoundarySite,
    ) -> Result<(), OxiflowError> {
        self.condition.apply(values, ctx, site)
    }

    fn check_on(&self, mesh: &dyn Mesh) -> Result<(), OxiflowError> {
        self.condition.check_on(mesh)
    }

    fn constrained_nodes(&self, site: &BoundarySite) -> Vec<usize> {
        self.condition.constrained_nodes(site)
    }

    fn data(&self, x: &[f64], ctx: &ComputeContext) -> Result<Option<BoundaryData>, OxiflowError> {
        self.condition.data(x, ctx)
    }

    fn ghost_value(
        &self,
        depth: usize,
        interior_at_depth: f64,
        node: &BoundaryNode,
        ctx: &ComputeContext,
    ) -> Option<f64> {
        self.condition
            .ghost_value(depth, interior_at_depth, node, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::UniformGrid1D;
    use std::sync::Arc;

    fn supports() -> FieldSupports {
        FieldSupports::new(Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap()))
    }

    fn fields() -> [FieldDefinition; 3] {
        [
            FieldDefinition::new("velocity", PhysicalQuantity::velocity(), FieldRank::Vector),
            FieldDefinition::new(
                "mobile",
                PhysicalQuantity::concentration(),
                FieldRank::Components(3),
            ),
            FieldDefinition::new("solid", PhysicalQuantity::temperature(), FieldRank::Scalar)
                .with_transport(Transport::Local),
        ]
    }

    fn end(side: FaceSide) -> BoundaryRegion {
        BoundaryRegion::Face { axis: 0, side }
    }

    #[test]
    fn a_field_is_found_by_name_or_quantity_with_its_components() {
        let resolve = |target: Target| {
            let region = end(FaceSide::Lower);
            let placed = target.resolve(Some(&region), &fields(), &supports());
            placed.unwrap()
        };
        let all = resolve(Target::field("mobile"));
        assert_eq!((all.field, all.sign), (1, 1.0));
        assert_eq!(all.selection, Selection::Only(vec![0, 1, 2]));
        assert_eq!(
            resolve(Target::quantity(PhysicalQuantity::concentration())),
            all
        );
        let one = resolve(Target::field("mobile").with(Components::Only(vec![2])));
        assert_eq!(one.selection, Selection::Only(vec![2]));
    }

    #[test]
    fn the_normal_component_follows_the_outward_normal() {
        let resolve = |components, side| {
            let target = Target::field("velocity").with(components);
            let placed = target.resolve(Some(&end(side)), &fields(), &supports());
            placed.unwrap()
        };
        assert_eq!(resolve(Components::Normal, FaceSide::Lower).sign, -1.0);
        assert_eq!(resolve(Components::Normal, FaceSide::Upper).sign, 1.0);
        let tangential = resolve(Components::Tangential, FaceSide::Upper);
        assert!(tangential.selection.is_empty());
    }

    #[test]
    fn a_target_the_model_does_not_have_is_refused_with_the_reason() {
        let fields = fields();
        let region = end(FaceSide::Lower);
        let group = BoundaryRegion::Group(1);
        let normal = |name| Target::field(name).with(Components::Normal);
        for (target, region, fields, reason) in [
            (
                Target::default(),
                region,
                &fields[..],
                "velocity, mobile, solid",
            ),
            (
                Target::field("salt"),
                region,
                &fields[..],
                "does not define",
            ),
            (
                Target::field("salt"),
                region,
                &[][..],
                "its fields are: none",
            ),
            (
                Target::field("solid"),
                region,
                &fields[..],
                "no spatial derivative",
            ),
            (
                Target::components([3]),
                region,
                &fields[1..2],
                "component 3 of a field that has 3",
            ),
            (normal("mobile"), region, &fields[..], "FieldRank::Vector"),
            (normal("velocity"), group, &fields[..], "not on group_1"),
        ] {
            let error = target.resolve(Some(&region), fields, &supports());
            let error = error.unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn selections_are_sets_of_components() {
        let all_but = |indices: &[usize]| Selection::AllBut(indices.to_vec());
        let only = |indices: &[usize]| Selection::Only(indices.to_vec());
        for (a, b) in [
            (all_but(&[1]), all_but(&[1, 2])),
            (all_but(&[1]), only(&[0, 1])),
            (only(&[0, 1, 3]), all_but(&[1])),
            (only(&[0, 1, 3]), only(&[1])),
            (only(&[0]), only(&[1])),
            (all_but(&[]), all_but(&[])),
        ] {
            let left = a.without(&b);
            let mut shared = false;
            for i in 0..5 {
                assert_eq!(
                    left.contains(i),
                    a.contains(i) && !b.contains(i),
                    "{a:?} {b:?}"
                );
                shared |= a.contains(i) && b.contains(i);
            }
            assert_eq!(a.intersects(&b), shared, "{a:?} {b:?}");
        }
    }
}
