//! # Module `boundary::dirichlet`
//!
//! Dirichlet boundary condition on a boundary region of the mesh ([#202](https://github.com/biface/oxiflow/issues/202)).
//!
//! ## Condition
//!
//! Every node of the region holds a prescribed value: constant, a function of
//! time, or an [`Expression`] of position and time
//! ([#276](https://github.com/biface/oxiflow/issues/276)):
//!
//! $$u = g(x, t) \quad \text{on the region}$$
//!
//! x is the position of each node in the coordinates of the mesh, not a
//! position along the region. The time is read from [`ComputeContext::time`]; the condition requires no
//! context variable.
//!
//! ## Region
//!
//! The condition acts on a [`BoundaryRegion`] the mesh resolves with
//! [`Mesh::boundary_nodes`] ([DA-071](https://github.com/biface/oxiflow/issues/203)): with the default implementation of
//! `Mesh`, either face of a 1D mesh, normal to axis 0. A mesh that does not
//! define the region refuses it with `PreconditionFailed`. Only the nodes of
//! the region are needed, not their interior neighbours: unlike the
//! Danckwerts conditions, a Dirichlet condition also applies on a 1D mesh of
//! a single node.
//!
//! ## Constrained nodes ([DD-070](https://github.com/biface/oxiflow/issues/200))
//!
//! The nodes of the region are declared through
//! [`BoundaryCondition::constrained_nodes`]: the solver keeps their
//! derivative at zero and the solver drivers re-apply the condition to the
//! initial state and at the end of each step, at the exact time of the saved
//! state. Every saved state holds `g(x, t)` at those nodes, bit for bit.
//!
//! ## Location
//!
//! [`BoundaryCondition::location`] keeps its default, `None`: the region
//! already designates where the condition acts, and a
//! [`BoundaryLocation`](crate::boundary::BoundaryLocation) (`Inlet`,
//! `Wall`…) carries a physical role a held value does not imply.
//!
//! ## Serialisation
//!
//! Not serialisable: the value may be a closure. A configuration that needs
//! persistence rebuilds the condition from its own description, as
//! `BoundaryCondition` recommends.
//!
//! [`ComputeContext::time`]: crate::context::compute::ComputeContext::time

use std::sync::Arc;

use crate::boundary::value::PrescribedValue;
use crate::boundary::{BoundaryCondition, BoundaryData, BoundarySite, BoundaryType};
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::variable::ContextVariable;
use crate::expression::Expression;
use crate::mesh::{BoundaryRegion, Mesh};
use crate::model::traits::RequiresContext;

/// Dirichlet condition — every node of a boundary region holds a prescribed
/// value $g(x, t)$, constant, a function of time or an expression of position
/// and time ([#202](https://github.com/biface/oxiflow/issues/202)).
///
/// The nodes of the region are declared as constrained nodes ([DD-070](https://github.com/biface/oxiflow/issues/200)): the
/// solver keeps their derivative at zero, and every saved state holds the
/// value of its own time. See the module documentation.
///
/// Cloning a condition built with [`Self::of_t`] shares its function.
///
/// # Supported meshes
///
/// Any mesh defining the region through [`Mesh::boundary_nodes`]. With the
/// default implementation of `Mesh`: 1D meshes with at least one node.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::boundary::{BoundaryCondition, BoundarySite, BoundaryType, Dirichlet};
/// use oxiflow::context::compute::ComputeContext;
/// use oxiflow::mesh::{BoundaryRegion, FaceSide, UniformGrid1D};
///
/// let mesh = Arc::new(UniformGrid1D::new(5, 0.0, 1.0)?);
/// let lower = BoundaryRegion::Face { axis: 0, side: FaceSide::Lower };
/// let upper = BoundaryRegion::Face { axis: 0, side: FaceSide::Upper };
///
/// // T = 1 at x = 0, T = 1 + t/2 at x = 1.
/// let hot = Dirichlet::constant(lower, 1.0);
/// let ramp = Dirichlet::of_t(upper, |t| 1.0 + 0.5 * t);
/// assert_eq!(hot.boundary_type(), BoundaryType::Dirichlet);
///
/// // What the solver does with them.
/// let ctx = ComputeContext::new(2.0, 1e-3);
/// let mut values = [0.0; 5];
/// for condition in [&hot, &ramp] {
///     let site = BoundarySite::of(condition, mesh.clone())?;
///     condition.apply(&mut values, &ctx, &site)?;
/// }
/// assert_eq!(values, [1.0, 0.0, 0.0, 0.0, 2.0]);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Dirichlet {
    /// Boundary region the condition acts on ([DA-071](https://github.com/biface/oxiflow/issues/203)).
    pub region: BoundaryRegion,
    value: PrescribedValue,
}

impl Dirichlet {
    /// Creates a condition holding `value` on `region`, at every time.
    ///
    /// A non-finite `value` is reported by [`apply`](BoundaryCondition::apply).
    pub fn constant(region: BoundaryRegion, value: f64) -> Self {
        Self::prescribed(region, PrescribedValue::Constant(value))
    }

    /// Creates a condition holding `value(t)` on `region`, `t` being the
    /// context's time at each application.
    ///
    /// `value` should be a pure function of `t`: the solver may evaluate it
    /// several times at the same time, within a step and at its end. A
    /// non-finite result is reported by [`apply`](BoundaryCondition::apply).
    pub fn of_t<F>(region: BoundaryRegion, value: F) -> Self
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        Self::prescribed(region, PrescribedValue::OfTime(Arc::new(value)))
    }

    /// Creates a condition holding `value(x, t)` on `region`, `x` being the
    /// position of each node and `t` the context's time at each application.
    ///
    /// An expression that does not read `x` is evaluated once per
    /// application, not once per node. One that reads a coordinate the mesh
    /// does not have is refused by [`check_on`](BoundaryCondition::check_on),
    /// before the run.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use oxiflow::boundary::{BoundaryCondition, BoundaryData, Dirichlet};
    /// use oxiflow::context::ComputeContext;
    /// use oxiflow::expression::Expression;
    /// use oxiflow::mesh::BoundaryRegion;
    ///
    /// // A parabolic inlet along y, on a side of a triangle mesh.
    /// let y = Expression::Coord(1);
    /// let profile = 4.0 * y.clone() * (1.0 - y);
    /// let inlet = Dirichlet::from_expression(BoundaryRegion::Group(1), profile);
    ///
    /// let ctx = ComputeContext::new(0.0, 0.1);
    /// assert_eq!(inlet.data(&[0.0, 0.5], &ctx)?, Some(BoundaryData::Value(1.0)));
    /// assert_eq!(inlet.data(&[0.0, 1.0], &ctx)?, Some(BoundaryData::Value(0.0)));
    /// # Ok::<(), oxiflow::context::OxiflowError>(())
    /// ```
    pub fn from_expression(region: BoundaryRegion, value: impl Into<Expression>) -> Self {
        Self::prescribed(region, value.into().into())
    }

    pub(crate) fn prescribed(region: BoundaryRegion, value: PrescribedValue) -> Self {
        Self { region, value }
    }

    /// The prescribed value at `x` and `t`, refused if it is not finite.
    /// `place` says where, for the error of an expression.
    fn value_at(
        &self,
        x: &[f64],
        t: f64,
        place: impl FnOnce() -> String,
    ) -> Result<f64, OxiflowError> {
        let value = self
            .value
            .at(x, t)
            .map_err(|error| error.evaluated_for(place))?;
        if !value.is_finite() {
            return Err(OxiflowError::ExternalData(format!(
                "Dirichlet condition on {:?}: non-finite value {value} at t = {t}",
                self.region
            )));
        }
        Ok(value)
    }
}

impl RequiresContext for Dirichlet {
    /// None: the time comes from [`ComputeContext::time`].
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }
}

impl BoundaryCondition for Dirichlet {
    fn boundary_type(&self) -> BoundaryType {
        BoundaryType::Dirichlet
    }

    fn region(&self) -> Option<BoundaryRegion> {
        Some(self.region)
    }

    fn check_on(&self, mesh: &dyn Mesh) -> Result<(), OxiflowError> {
        self.value.check_on(mesh, "Dirichlet", &self.region)
    }

    /// Sets every node of the region to $g(x, t)$, `x` being its position and
    /// `t` being `ctx.time()`.
    ///
    /// Every value is computed before any node is set: a refused condition
    /// leaves the state as is.
    ///
    /// # Errors
    ///
    /// [`OxiflowError::Expression`] if the value is an expression that has
    /// none, naming the region, the node and the time;
    /// [`OxiflowError::ExternalData`] if a constant or a function of time is
    /// not finite, naming the region and the time.
    fn apply(
        &self,
        values: &mut [f64],
        ctx: &ComputeContext,
        site: &BoundarySite,
    ) -> Result<(), OxiflowError> {
        let (mesh, t) = (site.mesh(), ctx.time());
        let named = || mesh.region_name(site.region().unwrap_or(&self.region));
        if !self.value.reads_position() {
            let place = || format!("Dirichlet condition on {}, t = {t}", named());
            let value = self.value_at(&[], t, place)?;
            for &i in site.nodes() {
                values[i] = value;
            }
            return Ok(());
        }
        let computed = site.nodes().iter().map(|&i| {
            let x = mesh.coordinates(i);
            self.value_at(x, t, || {
                format!(
                    "Dirichlet condition on {}, node {i} at {x:?}, t = {t}",
                    named()
                )
            })
        });
        let computed = computed.collect::<Result<Vec<_>, _>>()?;
        for (&i, value) in site.nodes().iter().zip(computed) {
            values[i] = value;
        }
        Ok(())
    }

    /// The value at the point `x` and the time of `ctx`.
    ///
    /// # Errors
    ///
    /// Those of [`apply`](Self::apply), naming the point instead of the node.
    fn data(&self, x: &[f64], ctx: &ComputeContext) -> Result<Option<BoundaryData>, OxiflowError> {
        let t = ctx.time();
        let place = || {
            format!(
                "Dirichlet condition on {}, point {x:?}, t = {t}",
                self.region
            )
        };
        self.value_at(x, t, place)
            .map(BoundaryData::Value)
            .map(Some)
    }

    /// The nodes of its region, set by [`apply`](Self::apply)
    /// ([DD-070](https://github.com/biface/oxiflow/issues/200)).
    fn constrained_nodes(&self, site: &BoundarySite) -> Vec<usize> {
        site.nodes().to_vec()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::site::OnMesh;
    use crate::boundary::Target;
    use crate::expression::ExpressionError;
    use crate::mesh::structured::UniformGrid1D;
    use crate::mesh::{FaceSide, NodeCloud, NodeCoordinates, UnstructuredMesh2D};
    use nalgebra::DVector;

    const LOWER: BoundaryRegion = BoundaryRegion::Face {
        axis: 0,
        side: FaceSide::Lower,
    };
    const UPPER: BoundaryRegion = BoundaryRegion::Face {
        axis: 0,
        side: FaceSide::Upper,
    };

    fn grid() -> Arc<UniformGrid1D> {
        Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap())
    }

    /// `u_i = i + 1`, so every node holds a distinct value.
    fn ramp(n: usize) -> DVector<f64> {
        DVector::from_iterator(n, (0..n).map(|i| (i + 1) as f64))
    }

    fn at(t: f64) -> ComputeContext {
        ComputeContext::new(t, 1e-3)
    }

    // ── apply() ───────────────────────────────────────────────────────────────

    #[test]
    fn a_constant_value_is_set_on_either_face_only() {
        let mesh = grid();
        let mut state = ramp(5);
        Dirichlet::constant(LOWER, -1.0)
            .apply_on(&mut state, &at(0.0), &mesh)
            .unwrap();
        assert_eq!(state.as_slice(), &[-1.0, 2.0, 3.0, 4.0, 5.0]);
        Dirichlet::constant(UPPER, 7.5)
            .apply_on(&mut state, &at(0.0), &mesh)
            .unwrap();
        assert_eq!(state.as_slice(), &[-1.0, 2.0, 3.0, 4.0, 7.5]);
    }

    #[test]
    fn a_time_dependent_value_is_read_at_the_context_time() {
        let mesh = grid();
        let g = |t: f64| 1.0 + t * t;
        let bc = Dirichlet::of_t(UPPER, g);
        for t in [0.0, 0.3, 2.0] {
            let mut state = ramp(5);
            bc.apply_on(&mut state, &at(t), &mesh).unwrap();
            assert_eq!(state[4].to_bits(), g(t).to_bits(), "t = {t}");
            assert_eq!(&state.as_slice()[..4], &[1.0, 2.0, 3.0, 4.0]);
        }
    }

    #[test]
    fn a_single_node_mesh_is_held_from_either_face() {
        let mesh = Arc::new(NodeCloud::new(&[[0.5]], 1.0));
        for region in [LOWER, UPPER] {
            let mut state = DVector::from_element(1, 0.0);
            Dirichlet::constant(region, 3.0)
                .apply_on(&mut state, &at(0.0), &mesh)
                .unwrap();
            assert_eq!(state[0], 3.0, "{region:?}");
        }
    }

    // ── Refusals ──────────────────────────────────────────────────────────────

    fn assert_precondition_failed(result: Result<(), OxiflowError>, what: &str) {
        assert!(
            matches!(result, Err(OxiflowError::PreconditionFailed { .. })),
            "{what}: expected PreconditionFailed, got {result:?}"
        );
    }

    #[test]
    fn a_2d_mesh_is_refused_through_the_region() {
        let mesh = Arc::new(NodeCloud::new(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], 1.0));
        let mut state = ramp(3);
        for region in [LOWER, UPPER] {
            let result = Dirichlet::constant(region, 0.0).apply_on(&mut state, &at(0.0), &mesh);
            assert_precondition_failed(result, &format!("{region:?}"));
        }
        assert_eq!(state.as_slice(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn an_empty_mesh_is_refused_through_the_region() {
        let mesh = Arc::new(NodeCloud::new::<1>(&[], 0.0));
        let mut state = DVector::zeros(0);
        let result = Dirichlet::constant(LOWER, 0.0).apply_on(&mut state, &at(0.0), &mesh);
        assert_precondition_failed(result, "empty mesh");
    }

    #[test]
    fn a_non_finite_value_is_refused_with_its_time() {
        let mesh = grid();
        let cases = [
            ("NaN constant", Dirichlet::constant(LOWER, f64::NAN)),
            (
                "infinite at t = 2",
                Dirichlet::of_t(UPPER, |t| if t >= 2.0 { f64::INFINITY } else { t }),
            ),
        ];
        for (what, bc) in cases {
            let mut state = ramp(5);
            let result = bc.apply_on(&mut state, &at(2.0), &mesh);
            let Err(OxiflowError::ExternalData(message)) = result else {
                panic!("{what}: expected ExternalData, got {result:?}");
            };
            assert!(message.contains("t = 2"), "{what}: {message}");
            assert!(message.contains("Face"), "{what}: {message}");
            assert_eq!(state, ramp(5), "{what}: state modified");
            assert!(bc.data(&[0.0], &at(2.0)).is_err(), "{what}: data accepted");
        }
    }

    // ── Expressions ───────────────────────────────────────────────────────────

    /// A unit square of two triangles, all its sides in one region.
    fn square() -> Arc<UnstructuredMesh2D> {
        let nodes = NodeCoordinates::new([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        Arc::new(UnstructuredMesh2D::new(nodes, vec![[0, 1, 2], [0, 2, 3]]).unwrap())
    }
    const SIDES: BoundaryRegion = BoundaryRegion::Group(0);

    #[test]
    fn an_expression_gives_each_node_what_data_gives_at_its_position() {
        let mesh = square();
        let g = |x: &[f64], t: f64| (0.3 * x[0] + t).sin() * (x[1] - 2.0 * x[0]);
        let (x, y) = (Expression::Coord(0), Expression::Coord(1));
        let expression = (0.3 * x.clone() + Expression::Time).sin() * (y - 2.0 * x);
        let bc = Dirichlet::from_expression(SIDES, expression);
        let mut state = DVector::zeros(4);
        bc.apply_on(&mut state, &at(0.7), &mesh).unwrap();
        for (i, value) in state.iter().enumerate() {
            let x = mesh.coordinates(i);
            assert_eq!(value.to_bits(), g(x, 0.7).to_bits(), "node {i}");
            let data = bc.data(x, &at(0.7)).unwrap();
            assert_eq!(data, Some(BoundaryData::Value(*value)), "node {i}");
        }
    }

    #[test]
    fn an_expression_without_a_value_leaves_the_state_as_is() {
        // Defined on the first two nodes of the region, not on the third.
        let y = Expression::Coord(1);
        let bc = Dirichlet::from_expression(SIDES, (0.5 - y).sqrt());
        let mut state = ramp(4);
        let result = bc.apply_on(&mut state, &at(2.0), &square());
        let Err(OxiflowError::Expression {
            place: Some(place),
            error: ExpressionError::Undefined { operation, .. },
        }) = result
        else {
            panic!("expected an undefined operation, got {result:?}");
        };
        assert_eq!(operation, "square root");
        assert_eq!(
            place,
            "Dirichlet condition on group_0, node 2 at [1.0, 1.0], t = 2"
        );
        assert_eq!(state, ramp(4));
    }

    #[test]
    fn a_coordinate_the_mesh_does_not_have_is_refused_through_a_target_too() {
        let bc = Dirichlet::from_expression(LOWER, Expression::Coord(1));
        assert!(bc.check_on(square().as_ref()).is_ok());
        let line = grid();
        for result in [
            bc.check_on(line.as_ref()),
            bc.targeting(Target::components([0]))
                .check_on(line.as_ref()),
        ] {
            let Err(OxiflowError::InvalidDomain(message)) = result else {
                panic!("expected InvalidDomain, got {result:?}");
            };
            assert_eq!(
                message,
                "Dirichlet condition on x_min: the expression reads coordinate 1 in dimension 1"
            );
        }
    }

    // ── constrained_nodes() ───────────────────────────────────────────────────

    #[test]
    fn constrained_nodes_are_the_nodes_of_the_region() {
        let mesh = grid();
        assert_eq!(
            Dirichlet::constant(LOWER, 0.0)
                .constrained_on(&mesh)
                .unwrap(),
            vec![0]
        );
        assert_eq!(
            Dirichlet::constant(UPPER, 0.0)
                .constrained_on(&mesh)
                .unwrap(),
            vec![4]
        );
    }

    #[test]
    fn a_refused_region_declares_no_node() {
        let plane = Arc::new(NodeCloud::new(&[[0.0, 0.0], [1.0, 0.0]], 1.0));
        let empty = Arc::new(NodeCloud::new::<1>(&[], 0.0));
        assert!(Dirichlet::constant(LOWER, 0.0)
            .constrained_on(&plane)
            .is_err());
        assert!(Dirichlet::constant(LOWER, 0.0)
            .constrained_on(&empty)
            .is_err());
    }

    // ── Classification and requirements ───────────────────────────────────────

    #[test]
    fn classified_as_dirichlet_without_location_or_requirement() {
        let bc = Dirichlet::of_t(LOWER, |t| t);
        assert_eq!(bc.boundary_type(), BoundaryType::Dirichlet);
        assert!(bc.location().is_none());
        assert!(bc.required_variables().is_empty());
        assert!(bc.optional_variables().is_empty());
        assert_eq!(bc.priority(), 100);
    }

    #[test]
    fn usable_as_a_boxed_boundary_condition() {
        let bcs: Vec<Box<dyn BoundaryCondition>> = vec![
            Box::new(Dirichlet::constant(LOWER, 1.0)),
            Box::new(Dirichlet::of_t(UPPER, |t| t)),
        ];
        let mesh = grid();
        let mut state = ramp(5);
        for bc in &bcs {
            bc.apply_on(&mut state, &at(0.25), &mesh).unwrap();
        }
        assert_eq!(state.as_slice(), &[1.0, 2.0, 3.0, 4.0, 0.25]);
    }

    // ── Clone and Debug ───────────────────────────────────────────────────────

    #[test]
    fn a_clone_shares_the_function_and_keeps_the_region() {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let bc = Dirichlet::of_t(UPPER, move |t| {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            2.0 * t
        });
        let copy = bc.clone();
        assert_eq!(copy.region, UPPER);
        let mesh = grid();
        let mut state = ramp(5);
        copy.apply_on(&mut state, &at(1.5), &mesh).unwrap();
        bc.apply_on(&mut state, &at(1.5), &mesh).unwrap();
        assert_eq!(state[4], 3.0);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[test]
    fn debug_shows_the_region_and_the_kind_of_value() {
        let constant = format!("{:?}", Dirichlet::constant(LOWER, 1.25));
        assert!(constant.contains("Lower"), "{constant}");
        assert!(constant.contains("Constant(1.25)"), "{constant}");
        let of_t = format!("{:?}", Dirichlet::of_t(UPPER, |t| t));
        assert!(of_t.contains("Upper"), "{of_t}");
        assert!(of_t.contains("OfTime(<fn>)"), "{of_t}");
    }
}
