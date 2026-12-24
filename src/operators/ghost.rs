//! Values outside the domain, for the schemes that close their stencil with
//! ghost cells.

use std::ops::Range;

use crate::boundary::{BoundaryCondition, BoundaryType};
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::mesh::{BoundaryNode, BoundaryRegion, Discretization, FaceSide, Mesh, UniformGrid1D};
use crate::operators::FluxBoundary;

/// One end of a 1D grid with the condition that holds there: gives the
/// values of its ghost cells.
pub(crate) struct GhostEdge<'a> {
    condition: &'a dyn BoundaryCondition,
    /// Coordinates of the end node.
    x: &'a [f64],
    node: BoundaryNode,
    /// Whether the condition holds the end node, which is then on the
    /// boundary.
    held: bool,
    /// See `SitedCondition::sign`.
    sign: f64,
    /// Whether the condition is an outflow: no computed cell reads a ghost
    /// value there, see [`GhostEdges::computed_cells`].
    outflow: bool,
}

/// The two ends of a 1D grid.
pub(crate) struct GhostEdges<'a> {
    pub(crate) lower: GhostEdge<'a>,
    pub(crate) upper: GhostEdge<'a>,
}

impl<'a> GhostEdges<'a> {
    /// The ends of `grid`, with the condition at each, whether it holds the
    /// end node, and its sign.
    pub(crate) fn new(
        grid: &'a UniformGrid1D,
        lower: (&'a dyn BoundaryCondition, bool, f64),
        upper: (&'a dyn BoundaryCondition, bool, f64),
    ) -> Self {
        let last = grid.n_dof() - 1;
        let edge = |(condition, held, sign), node, inner| GhostEdge {
            condition,
            held,
            sign,
            outflow: condition.boundary_type() == BoundaryType::Outflow,
            x: grid.coordinates(node),
            node: BoundaryNode::new(node, inner, grid.characteristic_length()),
        };
        Self {
            lower: edge(lower, 0, 1),
            upper: edge(upper, last, last - 1),
        }
    }

    /// The cells, out of `n`, whose divergence is computed: all of them,
    /// except those whose stencil reaches outside at an end where the field
    /// flows out, `margins` at each end.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if no cell remains.
    pub(crate) fn computed_cells(
        &self,
        n: usize,
        margins: (usize, usize),
        context: &'static str,
    ) -> Result<Range<usize>, OxiflowError> {
        let left_out = |edge: &GhostEdge<'_>, margin| if edge.outflow { margin } else { 0 };
        let (first, after) = (
            left_out(&self.lower, margins.0),
            left_out(&self.upper, margins.1),
        );
        if n <= first + after {
            return Err(OxiflowError::InvalidDomain(format!(
                "{context} with an outflow condition requires at least {} cells, got {n}",
                first + after + 1
            )));
        }
        Ok(first..n - after)
    }
}

/// Gives the cells outside `computed` the divergence of the nearest computed
/// one, as [`FluxBoundary::Truncation`] does.
pub(crate) fn close_outflows(divergence: &mut [f64], computed: &Range<usize>) {
    let (first, last) = (divergence[computed.start], divergence[computed.end - 1]);
    divergence[..computed.start].fill(first);
    divergence[computed.end..].fill(last);
}

impl FluxBoundary {
    /// Checks that a periodic `grid` is closed by
    /// [`FluxBoundary::Periodic`]: the other treatments would place two ends
    /// on it. Also that a grid with two ends is not, if the model defines its
    /// fields: the conditions of the ends would be ignored. A model that does
    /// not may close such a grid into a ring.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed`.
    pub(crate) fn check_on(
        &self,
        grid: &UniformGrid1D,
        ctx: &ComputeContext,
    ) -> Result<(), OxiflowError> {
        let periodic = matches!(self, Self::Periodic);
        if periodic && grid.period(0).is_none() {
            return match ctx.boundary_conditions() {
                Ok(conditions) if conditions.defines_fields() => {
                    Err(OxiflowError::PreconditionFailed {
                        context: "FluxBoundary",
                        message: "Periodic closes a grid with two ends, which have conditions of \
                                  their own: use UniformGrid1D::periodic"
                            .to_string(),
                    })
                }
                _ => Ok(()),
            };
        }
        if grid.period(0).is_some() && !periodic {
            return Err(OxiflowError::PreconditionFailed {
                context: "FluxBoundary",
                message: format!(
                    "{self:?} closes the ends of a grid, and this one is periodic: use \
                     FluxBoundary::Periodic"
                ),
            });
        }
        Ok(())
    }

    /// The ends of `grid` for the variants that use ghost cells.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` for [`FluxBoundary::Conditions`] if
    /// the context has no conditions, or none on one of the ends; also for a
    /// variant without ghost cells.
    pub(crate) fn edges<'a>(
        &'a self,
        grid: &'a UniformGrid1D,
        ctx: &'a ComputeContext,
    ) -> Result<GhostEdges<'a>, OxiflowError> {
        let refuse = |message: String| OxiflowError::PreconditionFailed {
            context: "FluxBoundary",
            message,
        };
        match self {
            Self::GhostCell(lower, upper) => Ok(GhostEdges::new(
                grid,
                (lower.as_ref(), false, 1.0),
                (upper.as_ref(), false, 1.0),
            )),
            Self::Conditions => {
                let conditions = ctx.boundary_conditions()?;
                if !conditions.is_scalar() {
                    return Err(refuse(
                        "Conditions closes the scheme of a domain with one value per node; for \
                         a field among several, or a component, give the condition of each end \
                         with GhostCell"
                            .to_string(),
                    ));
                }
                let at = |side| {
                    let region = BoundaryRegion::Face { axis: 0, side };
                    let sited = conditions.on(&region).ok_or_else(|| {
                        refuse(format!(
                            "the domain has no boundary condition on {}",
                            grid.region_name(&region)
                        ))
                    })?;
                    let held = !sited.constrained_nodes().is_empty();
                    Ok((sited.condition(), held, sited.sign()))
                };
                Ok(GhostEdges::new(
                    grid,
                    at(FaceSide::Lower)?,
                    at(FaceSide::Upper)?,
                ))
            }
            Self::Periodic | Self::Truncation => {
                Err(refuse(format!("{self:?} has no ghost cells")))
            }
        }
    }
}

impl GhostEdge<'_> {
    /// The value of the ghost cell at `depth`, 1 being the nearest.
    ///
    /// The boundary is the outer face of the end cell
    /// ([DD-040](https://github.com/biface/oxiflow/issues/96)): ghost cell k
    /// mirrors cell k, counted from the boundary. If the condition holds the
    /// end node, the boundary is that node, and ghost cell k mirrors the k-th
    /// cell after it. Each depth starts
    /// from a real value, never from another ghost cell, so that a Robin
    /// condition stays exact at every depth.
    ///
    /// The condition gives the value itself if it overrides
    /// [`BoundaryCondition::ghost_value`]; it follows from its data
    /// otherwise.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` for a condition that gives neither,
    /// or whose data have no mirror; those of [`BoundaryCondition::data`].
    pub(crate) fn value(
        &self,
        u: &[f64],
        depth: usize,
        context: &'static str,
        ctx: &ComputeContext,
    ) -> Result<f64, OxiflowError> {
        let refuse = |why: String| OxiflowError::PreconditionFailed {
            context,
            message: format!(
                "no ghost value at depth {depth} beyond node {} from its {:?} condition: {why}",
                self.node.node,
                self.condition.boundary_type()
            ),
        };
        if self.outflow {
            // Read by none of the `computed_cells`.
            return Ok(0.0);
        }
        let offset = depth - 1 + usize::from(self.held);
        let inner = if self.node.node == 0 {
            u.get(offset)
        } else {
            u.len().checked_sub(offset + 1).and_then(|i| u.get(i))
        };
        let inner = *inner.ok_or_else(|| refuse(format!("the field has {} cells", u.len())))?;
        let inner = self.sign * inner;
        if let Some(ghost) = self.condition.ghost_value(depth, inner, &self.node, ctx) {
            return Ok(self.sign * ghost);
        }
        let data = self
            .condition
            .data(self.x, ctx)?
            .ok_or_else(|| refuse("it exposes no data".to_string()))?;
        let distance = (depth + offset) as f64 * self.node.distance;
        data.mirror(inner, distance)
            .map(|ghost| self.sign * ghost)
            .ok_or_else(|| refuse(format!("{data:?} has no mirror at distance {distance}")))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::boundary::{
        BoundaryData, BoundarySite, Components, DomainConditions, Robin, Target,
    };
    use crate::context::quantity::PhysicalQuantity;
    use crate::context::value::ContextValue;
    use crate::context::variable::ContextVariable;
    use crate::discretization::FieldSupports;
    use crate::model::traits::RequiresContext;
    use crate::model::{FieldDefinition, FieldRank};
    use crate::operators::adaptive::AdaptiveFlux;
    use crate::operators::fv::{FVCenteredFlux, FVUpwindFlux};
    use crate::operators::limiters::{LimitedFlux, Limiter};
    use crate::operators::weno::{WENO3, WENO5};
    use crate::operators::FluxDivergenceOperator;
    use nalgebra::DVector;

    /// A condition known by its data only.
    #[derive(Debug)]
    struct Stated(BoundaryData);

    impl RequiresContext for Stated {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![]
        }
    }

    impl BoundaryCondition for Stated {
        fn boundary_type(&self) -> BoundaryType {
            BoundaryType::Robin
        }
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
            Ok(Some(self.0))
        }
    }

    type Scheme = Box<dyn FluxDivergenceOperator<MeshType = UniformGrid1D>>;

    /// Every scheme of the crate, with velocity `v` and diffusion 0.05.
    fn schemes(v: f64, b: &FluxBoundary) -> Vec<(&'static str, Scheme)> {
        let d = 0.05;
        let limiter = Limiter::VanLeer;
        vec![
            ("centered", Box::new(FVCenteredFlux::new(v, d, b.clone()))),
            ("upwind", Box::new(FVUpwindFlux::new(v, d, b.clone()))),
            ("WENO3", Box::new(WENO3::new(v, d, b.clone()))),
            ("WENO5", Box::new(WENO5::new(v, d, b.clone()))),
            (
                "limited",
                Box::new(LimitedFlux::new(v, d, limiter, b.clone())),
            ),
            (
                "adaptive",
                Box::new(AdaptiveFlux::new(v, d, limiter, 1.0, b.clone())),
            ),
        ]
    }

    #[test]
    fn a_linear_profile_is_transported_exactly_up_to_the_ends() {
        let grid = UniformGrid1D::new(9, 0.0, 2.0).unwrap();
        let (h, slope) = (0.25, -0.7);
        let u = |x: f64| 1.5 + slope * x;
        let state = DVector::from_iterator(9, (0..9).map(|i| u(i as f64 * h)));
        // The boundary is the outer face of the end cells.
        let (left, right) = (u(-h / 2.0), u(2.0 + h / 2.0));
        let robin = |value: f64, outward: f64| BoundaryData::Robin {
            alpha: 0.8,
            beta: 2.5,
            gamma: 0.8 * value + 2.5 * outward,
        };
        let statements = [
            (BoundaryData::Value(left), BoundaryData::Value(right)),
            (BoundaryData::Flux(-slope), BoundaryData::Flux(slope)),
            (robin(left, -slope), robin(right, slope)),
        ];
        for (lower, upper) in statements {
            let closure = FluxBoundary::GhostCell(Arc::new(Stated(lower)), Arc::new(Stated(upper)));
            for v in [0.6, -0.6] {
                for (name, scheme) in schemes(v, &closure) {
                    let divergence = scheme
                        .apply(
                            &ContextValue::ScalarField(state.clone()),
                            &grid,
                            &ComputeContext::new(0.0, 0.1),
                        )
                        .unwrap();
                    for (i, d) in divergence.as_scalar_field().unwrap().iter().enumerate() {
                        assert!(
                            (d - v * slope).abs() < 1e-12,
                            "{name}, v = {v}, cell {i}: {d}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_periodic_grid_accepts_the_periodic_closure_only() {
        let ring = UniformGrid1D::periodic(16, 0.0, 1.0).unwrap();
        let state = DVector::from_iterator(16, (0..16).map(|i| (i % 5) as f64));
        let state = ContextValue::ScalarField(state);
        let ctx = ComputeContext::new(0.0, 0.1);
        let stated = || Arc::new(Stated(BoundaryData::Value(0.0)));
        for refused in [
            FluxBoundary::Truncation,
            FluxBoundary::Conditions,
            FluxBoundary::GhostCell(stated(), stated()),
        ] {
            for (name, scheme) in schemes(1.0, &refused) {
                let error = scheme.apply(&state, &ring, &ctx).unwrap_err();
                assert!(error.to_string().contains("is periodic"), "{name}: {error}");
            }
        }
        for (name, scheme) in schemes(1.0, &FluxBoundary::Periodic) {
            let divergence = scheme.apply(&state, &ring, &ctx).unwrap();
            let total = divergence.as_scalar_field().unwrap().sum();
            assert!(total.abs() < 1e-9, "{name}: {total}");
        }
    }

    #[test]
    fn a_condition_on_the_normal_velocity_mirrors_the_component_along_the_axis() {
        let grid: Arc<dyn Mesh> = Arc::new(UniformGrid1D::new(16, 0.0, 1.0).unwrap());
        let velocity = [FieldDefinition::new(
            "velocity",
            PhysicalQuantity::velocity(),
            FieldRank::Vector,
        )];
        let supports = FieldSupports::new(Arc::clone(&grid));
        let (inlet, outlet) = (grid.region("x_min").unwrap(), grid.region("x_max").unwrap());
        let context = |[alpha, beta, gamma]: [f64; 3], reversed: f64, components: Components| {
            let target = Target::default().with(components);
            let on = |region, gamma| -> Arc<dyn BoundaryCondition> {
                let condition = Robin::constant(region, alpha, beta, gamma);
                Arc::new(condition.targeting(target.clone()))
            };
            let conditions = [on(inlet, reversed * gamma), on(outlet, gamma)];
            let conditions = DomainConditions::with_fields(&conditions, &velocity, &supports, &[]);
            ComputeContext::new(0.0, 0.1).with_boundary_conditions(Arc::new(conditions.unwrap()))
        };
        let state = DVector::from_iterator(16, (0..16).map(|i| (i % 5) as f64));
        let state = ContextValue::ScalarField(state);
        let axis = UniformGrid1D::new(16, 0.0, 1.0).unwrap();
        // A value, a flux, a combination of both.
        for data in [[1.0, 0.0, 0.8], [0.0, 1.0, 0.8], [1.0, 0.5, 0.8]] {
            let normal = context(data, -1.0, Components::Normal);
            let along_axis = context(data, 1.0, Components::All);
            for (name, scheme) in schemes(1.0, &FluxBoundary::Conditions) {
                let normal = scheme.apply(&state, &axis, &normal).unwrap();
                let along_axis = scheme.apply(&state, &axis, &along_axis).unwrap();
                let (a, b) = (normal.as_scalar_field(), along_axis.as_scalar_field());
                assert!((a.unwrap() - b.unwrap()).amax() < 1e-12, "{name}: {data:?}");
            }
        }
    }

    #[test]
    fn a_condition_without_data_or_without_mirror_is_refused() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        let cancelling = Stated(BoundaryData::Robin {
            alpha: 2.0,
            beta: -0.25,
            gamma: 1.0,
        });
        let edges = GhostEdges::new(&grid, (&cancelling, false, 1.0), (&cancelling, false, 1.0));
        let ctx = ComputeContext::new(0.0, 0.1);
        let ghost = |depth| edges.lower.value(&[1.0; 5], depth, "test", &ctx);
        assert!(matches!(
            ghost(1),
            Err(OxiflowError::PreconditionFailed { .. })
        ));
        assert!(ghost(2).is_ok());
        // Deeper than the field.
        assert!(matches!(
            ghost(6),
            Err(OxiflowError::PreconditionFailed { .. })
        ));
    }
}
