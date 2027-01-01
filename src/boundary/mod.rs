//! # Module `boundary`
//!
//! Boundary conditions — [`BoundaryCondition`] trait ([DA-008](https://github.com/biface/oxiflow/issues/8), issue [#34](https://github.com/biface/oxiflow/issues/34))
//! and built-in implementations (issue [#35](https://github.com/biface/oxiflow/issues/35)).
//!
//! ## Classification
//!
//! Two orthogonal enums characterise every boundary condition:
//!
//! | Enum | Axis | Purpose |
//! |---|---|---|
//! | [`BoundaryType`] | Mathematical | Nature of the constraint (Dirichlet, Neumann, Robin, Periodic, Outflow) |
//! | [`BoundaryLocation`] | Geometric | Position in the domain (Inlet, Wall, Interface, …) |
//!
//! `boundary_type()` is required on the trait. `location()` is optional
//! (default `None`) — relevant for structured 1D cases but essential for
//! complex meshes, FEM, and multi-phase problems.
//!
//! ## Available implementations
//!
//! | Type | `BoundaryType` | `BoundaryLocation` |
//! |---|---|---|
//! | [`Dirichlet`] | `Dirichlet` | `None` |
//! | [`Neumann`] | `Neumann` | `None` |
//! | [`Robin`] | `Robin` | `None` |
//! | [`Outflow`] | `Outflow` | `None` |
//! | [`DanckwertsInlet`] | `Robin` | `Some(Inlet)` |
//! | [`DanckwertsOutlet`] | `Neumann` | `Some(Outlet)` |
//! | [`InjectionInlet`] | `Dirichlet` | `None` |
//!
//! Each acts on a boundary region of the mesh
//! ([`BoundaryRegion`], [DA-071](https://github.com/biface/oxiflow/issues/203)), resolved by
//! the mesh, rather than on node indices.
//!
//! ## Role
//!
//! A boundary condition constrains the primary field $u$ at the boundary of a
//! spatial domain. At every derivative evaluation ([DD-070](https://github.com/biface/oxiflow/issues/200)), the solver
//! runs the calculators providing the variables the conditions require, then
//! applies the conditions, then runs the remaining calculators and calls
//! `PhysicalModel::compute_physics`: the calculators that read the state (a
//! gradient, a Laplacian) see the constrained state.
//!
//! ## A value or a flux ([DA-075](https://github.com/biface/oxiflow/issues/234))
//!
//! [`Dirichlet`] sets a value: the nodes of its region are held. [`Neumann`]
//! and [`Robin`] set a flux: the nodes stay unknowns, and the spatial operator
//! brings the flux into their balance. An operator reads what a condition
//! states ([`BoundaryCondition::data`]) in the context; a condition that
//! holds no node and that no operator reads is refused at the first
//! evaluation of the derivative, instead of being left out in silence.
//!
//! ## Constrained nodes ([DD-070](https://github.com/biface/oxiflow/issues/200))
//!
//! A condition that sets node values declares them through
//! [`BoundaryCondition::constrained_nodes`]. These nodes are algebraic, not
//! differential: the solver sets the derivative to zero there, so neither an
//! integrator nor a Newton iteration moves them, and the solver drivers
//! re-apply every condition to the state at the end of each step and to the
//! initial state. Every saved state therefore satisfies the conditions,
//! including a value that depends on time or on neighbouring nodes.
//!
//! ## RequiresContext integration
//!
//! `BoundaryCondition` is a supertrait of [`RequiresContext`], giving every
//! boundary condition the full four-method interface:
//!
//! | Method | Default | Purpose |
//! |---|---|---|
//! | `required_variables()` | — (required) | Variables that must be present in `ctx` |
//! | `optional_variables()` | `vec![]` | Variables used if present |
//! | `depends_on()` | `vec![]` | Ordering relative to other BCs (reserved) |
//! | `priority()` | `100` | Ordering relative to other BCs (reserved) |
//!
//! ## Execution order
//!
//! The solver applies the boundary conditions of a domain in the order they
//! were declared with `Domain::with_boundary_conditions`. `priority()` and
//! `depends_on()` are available but not consumed for boundary conditions —
//! ordering them is reserved, with no milestone assigned. Conditions that
//! set distinct nodes and read none of the nodes another one sets do not
//! depend on that order; conditions that share nodes do.
//!
//! ## Object safety
//!
//! `BoundaryCondition` is object-safe. The solver stores BCs as
//! `Vec<Arc<dyn BoundaryCondition>>` inside [`Domain`].
//!
//! [`ComputeContext`]: crate::context::ComputeContext
//! [`RequiresContext`]: crate::model::RequiresContext
//! [`Domain`]: crate::solver::scenario::Domain
//! [`DanckwertsInlet`]: crate::boundary::DanckwertsInlet
//! [`DanckwertsOutlet`]: crate::boundary::DanckwertsOutlet

use std::borrow::Cow;

use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::mesh::{BoundaryNode, BoundaryRegion, Mesh};
use crate::model::traits::RequiresContext;

pub mod danckwerts;
pub use danckwerts::{DanckwertsInlet, DanckwertsOutlet};

pub mod dirichlet;
pub use dirichlet::Dirichlet;

pub mod flux;
pub use flux::{Neumann, Robin};

pub mod injection;
pub use injection::{dirac_initial_state, InjectionInlet, TemporalInjection};

mod conditions;
pub use conditions::{DomainConditions, SharedUnknown, SitedCondition};

mod data;
pub use data::BoundaryData;

pub mod outflow;
pub use outflow::Outflow;

pub mod target;
pub use target::{Components, Target, Targeted};

mod value;

mod site;
pub use site::BoundarySite;

pub mod spec;
#[allow(deprecated)] // re-exported until its removal
pub use spec::TimeFunctionSpec;
pub use spec::{BoundaryConditionSpec, BoundaryValueSpec};

// ── BoundaryType ──────────────────────────────────────────────────────────────

/// Mathematical classification of a boundary condition.
///
/// Describes the nature of the constraint imposed on the primary field $u$:
///
/// | Variant | Constraint | Example |
/// |---|---|---|
/// | `Dirichlet` | $u = g$ on $\partial\Omega$ | Fixed concentration at inlet |
/// | `Neumann` | $\nabla u \cdot \mathbf{n} = g$ | Zero flux at outlet |
/// | `Robin` | $\alpha u + \beta \nabla u \cdot \mathbf{n} = g$ | Danckwerts inlet |
/// | `Periodic` | $u(x_0) = u(x_L)$ | Periodic column simulation |
///
/// # Serialisation
///
/// Implements `Serialize` / `Deserialize` under the `serde` feature flag.
///
/// # Examples
///
/// ```rust
/// use oxiflow::boundary::BoundaryType;
///
/// assert_eq!(BoundaryType::Robin.clone(), BoundaryType::Robin);
/// assert_ne!(BoundaryType::Dirichlet, BoundaryType::Neumann);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundaryType {
    /// Prescribed value: $u = g$ on the boundary.
    Dirichlet,
    /// Prescribed normal flux: $\nabla u \cdot \mathbf{n} = g$.
    ///
    /// `g = 0` gives the homogeneous Neumann (no-flux, insulation) condition.
    Neumann,
    /// Linear combination: $\alpha u + \beta \nabla u \cdot \mathbf{n} = g$.
    ///
    /// Generalises Dirichlet ($\beta = 0$) and Neumann ($\alpha = 0$).
    /// Used for Danckwerts inlet, convective heat transfer, impedance BCs.
    Robin,
    /// Periodic link: $u(x_0) = u(x_L)$ with matching normal flux.
    Periodic,
    /// Neither value nor flux: the stencil is closed from the inside.
    Outflow,
}

// ── BoundaryLocation ──────────────────────────────────────────────────────────

/// Geometric location of a boundary condition within the domain.
///
/// Describes *where* in the spatial domain the condition is applied. Optional
/// for simple 1D structured problems, but essential for complex meshes (FEM,
/// unstructured grids), multi-phase flows, and inter-domain coupling.
///
/// # Extensibility
///
/// `#[non_exhaustive]` allows future variants at minor versions without
/// breaking downstream code. The `Custom` variant covers user-defined locations
/// with a `Cow<'static, str>` key, consistent with
/// [`ContextVariable::External`](crate::context::variable::ContextVariable::External).
///
/// # Serialisation
///
/// Implements `Serialize` / `Deserialize` under the `serde` feature flag.
///
/// # Examples
///
/// ```rust
/// use oxiflow::boundary::BoundaryLocation;
///
/// let loc = BoundaryLocation::Inlet;
/// assert_ne!(loc, BoundaryLocation::Outlet);
///
/// let custom = BoundaryLocation::Custom("membrane_left".into());
/// assert!(matches!(custom, BoundaryLocation::Custom(_)));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundaryLocation {
    /// Upstream entry — convective flux enters here.
    Inlet,
    /// Downstream exit — convective flux leaves here.
    Outlet,
    /// Solid wall — no-slip or no-flux depending on the physics.
    Wall,
    /// Symmetry plane — zero normal gradient and zero normal velocity.
    Symmetry,
    /// Periodic face — linked to another `Periodic` face of the domain.
    Periodic,
    /// Interface between two distinct materials or porous media.
    ///
    /// Used for heterogeneous columns, composite materials, soil layers.
    Interface,
    /// Phase interface — boundary between two thermodynamic phases.
    ///
    /// Relevant for Stefan problems, solidification fronts, boiling,
    /// condensation. The interface position may evolve during the simulation.
    PhaseInterface,
    /// Coupling interface between two domains (INV-3, J3).
    ///
    /// Managed by `CouplingOperator` — reserved from v0.3.0.
    CouplingInterface,
    /// User-defined location not covered by built-in variants.
    Custom(Cow<'static, str>),
}

// ── BoundaryCondition ─────────────────────────────────────────────────────────

/// Constrains the primary field $u$ at the boundary of a spatial domain.
///
/// A boundary condition receives the current field state and the fully populated
/// [`ComputeContext`], then modifies the field in-place to enforce the constraint.
///
/// # Contract
///
/// - `apply` is called at every derivative evaluation, after the calculators
///   providing the variables declared in `required_variables()` and before
///   the other calculators and `PhysicalModel::compute_physics` ([DD-070](https://github.com/biface/oxiflow/issues/200)). The
///   solver drivers also call it on the initial state and at the end of each
///   step.
/// - `apply` changes `values` only.
/// - Variables declared in `required_variables()` are guaranteed to be present
///   in `ctx` when `apply` is called. They are computed on the state *before*
///   the conditions are applied, so a condition should only require variables
///   that do not depend on the state (time, a feed concentration): a gradient
///   read there would come from the unconstrained state.
/// - `apply` only modifies the nodes returned by
///   [`constrained_nodes`](Self::constrained_nodes), if it declares any.
///
/// # Fields and components
///
/// A condition is written for one value per node: `apply` receives one
/// component of one field, without a copy. The solver calls it for each
/// component of its [`target`](Self::target), by default every component of
/// the only field of the domain ([DA-075](https://github.com/biface/oxiflow/issues/234)).
/// The conditions of a [`VectorField`](crate::context::ContextValue::VectorField)
/// or of a state with several fields are declared as those of a scalar one,
/// with [`targeting`](Self::targeting) to select what they constrain.
///
/// A field that is not on the nodes of the domain mesh, such as velocities at
/// the midpoints of the cells, has a [`site`](BoundarySite) without nodes: a
/// condition on it acts through its [`data`](Self::data), which the operator
/// of that field reads in the context.
///
/// # Classification
///
/// Every implementation must declare its mathematical nature via `boundary_type()`.
/// The geometric location may be declared via `location()` (default `None`) —
/// essential for complex meshes, FEM, and multi-phase problems.
///
/// # Serialisation
///
/// `BoundaryCondition` does not implement `serde::Serialize` / `serde::Deserialize`.
/// Concrete implementations may hold arbitrary state that cannot be serialised
/// generically (a closure, for a time-dependent [`Dirichlet`] value). The
/// conditions of this crate are described as data by [`BoundaryConditionSpec`]
/// ([#108](https://github.com/biface/oxiflow/issues/108)), which builds them from a configuration; a condition defined
/// outside the crate provides its own configuration type and reconstructs
/// itself from it, as `SimulationSnapshot` ([DT-025](https://github.com/biface/oxiflow/issues/66)) expects.
///
/// # Examples
///
/// ```rust
/// use oxiflow::boundary::{BoundaryCondition, BoundarySite, BoundaryType};
/// use oxiflow::context::compute::ComputeContext;
/// use oxiflow::context::error::OxiflowError;
/// use oxiflow::context::variable::ContextVariable;
/// use oxiflow::model::traits::RequiresContext;
///
/// #[derive(Debug)]
/// struct ZeroFluxBC;
///
/// impl RequiresContext for ZeroFluxBC {
///     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
/// }
///
/// impl BoundaryCondition for ZeroFluxBC {
///     fn boundary_type(&self) -> BoundaryType { BoundaryType::Neumann }
///
///     fn apply(
///         &self,
///         _values: &mut [f64],
///         _ctx: &ComputeContext,
///         _site: &BoundarySite,
///     ) -> Result<(), OxiflowError> { Ok(()) }
/// }
///
/// let bc = ZeroFluxBC;
/// assert_eq!(bc.boundary_type(), BoundaryType::Neumann);
/// assert!(bc.location().is_none());
/// ```
///
/// [`RequiresContext`]: crate::model::RequiresContext
/// [`ComputeContext`]: crate::context::ComputeContext
///
/// # `Send + Sync` ([DA-037](https://github.com/biface/oxiflow/issues/90))
///
/// Added alongside [DA-037](https://github.com/biface/oxiflow/issues/90) ([#45](https://github.com/biface/oxiflow/issues/45)): [`crate::solver::methods::imex::SplitOperator`]
/// is the first place in the engine where a `Domain` is *owned* by a type
/// that must itself be `Send + Sync` (`Solver: Send + Sync`) rather than
/// only borrowed as `&Domain`. Without this bound, `Box<dyn BoundaryCondition>`
/// — and therefore `Domain` — would not be `Send + Sync`, and
/// `OperatorSplittingSolver` could not implement `Solver`. Both concrete
/// implementations (`DanckwertsInlet`, `DanckwertsOutlet`) already satisfy
/// this trivially (plain `f64`/`ContextVariable` fields or no fields at
/// all) — non-breaking in practice, though technically a new bound on the
/// trait for any future external implementor.
pub trait BoundaryCondition: RequiresContext + std::fmt::Debug + Send + Sync {
    /// Returns the mathematical type of this boundary condition.
    ///
    /// Required — every implementation must declare whether it enforces a
    /// Dirichlet, Neumann, Robin, or Periodic constraint.
    fn boundary_type(&self) -> BoundaryType;

    /// Returns the geometric location of this boundary condition, if known.
    ///
    /// Optional — defaults to `None` for simple or location-agnostic BCs.
    /// Override for complex meshes, FEM, and multi-phase problems where the
    /// location carries semantic meaning for the solver or post-processor.
    fn location(&self) -> Option<BoundaryLocation> {
        None
    }

    /// The region of the boundary the condition is about.
    ///
    /// The solver works out its nodes on the mesh of the domain once, before
    /// the first step, and gives them to [`apply`](Self::apply) and to
    /// [`constrained_nodes`](Self::constrained_nodes); a region the mesh does
    /// not have stops the run there.
    ///
    /// Defaults to `None`: the condition finds by itself where it acts, from
    /// [`BoundarySite::mesh`].
    fn region(&self) -> Option<BoundaryRegion> {
        None
    }

    /// The field and the components the condition constrains
    /// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    ///
    /// Defaults to every component of the only field of the domain. A user
    /// sets it with [`targeting`](Self::targeting).
    fn target(&self) -> Target {
        Target::default()
    }

    /// This condition, on `target` only.
    fn targeting(self, target: Target) -> Targeted<Self>
    where
        Self: Sized,
    {
        Targeted::new(self, target)
    }

    /// Applies the boundary condition to the field.
    ///
    /// Called at every derivative evaluation and by the solver drivers (see
    /// the *Contract* section). Modifies `values` in-place to enforce the
    /// constraint.
    ///
    /// # Parameters
    ///
    /// - `values` — one component of the current field $u$, one value per
    ///   unknown; modified in-place.
    /// - `ctx`   — context holding the time, the time step and the variables
    ///   declared in `required_variables()`.
    /// - `site`  — the nodes of the [`region`](Self::region) of the
    ///   condition, and the mesh of the domain.
    ///
    /// # Errors
    ///
    /// Returns [`OxiflowError`] if the constraint cannot be applied.
    fn apply(
        &self,
        values: &mut [f64],
        ctx: &ComputeContext,
        site: &BoundarySite,
    ) -> Result<(), OxiflowError>;

    /// Checks that the condition can act on `mesh`, the mesh of its domain:
    /// that its positions have the coordinates the condition reads, for
    /// instance ([#276](https://github.com/biface/oxiflow/issues/276)).
    ///
    /// Called before a run, by [`Scenario::validate`](crate::solver::Scenario::validate)
    /// and when a domain is built from its spec. Whether the mesh has the
    /// region is checked apart.
    ///
    /// Defaults to accepting every mesh. A condition that wraps another one
    /// must forward the method.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain`, naming the region.
    fn check_on(&self, mesh: &dyn Mesh) -> Result<(), OxiflowError> {
        let _ = mesh;
        Ok(())
    }

    /// Indices of the nodes [`apply`](Self::apply) sets, on `site` ([DD-070](https://github.com/biface/oxiflow/issues/200),
    /// [#200](https://github.com/biface/oxiflow/issues/200)).
    ///
    /// The solver treats these nodes as algebraic: it sets the derivative to
    /// zero there at every evaluation, so that the integrators and the Newton
    /// iterations of the implicit methods leave them alone (their rows of the
    /// implicit system become identity rows), and the condition alone fixes
    /// their value, within a step as well as at its end.
    ///
    /// The solver asks once, before the first step.
    ///
    /// Defaults to an empty list: a condition that declares nothing keeps the
    /// derivative the model gives its nodes. The solver drivers still restore
    /// it at the end of each step, but its nodes move within the step: a
    /// direct call to `SteppableSolver::step` returns them moved, and the
    /// error estimate of an adaptive method or the residual of a Newton
    /// iteration includes that movement. Return only nodes `apply` actually
    /// sets — a declared node that `apply` leaves alone would keep its
    /// initial value.
    ///
    /// # Errors reported by the solver
    ///
    /// An index outside the state is reported as
    /// `OxiflowError::PreconditionFailed` at the first derivative evaluation.
    fn constrained_nodes(&self, site: &BoundarySite) -> Vec<usize> {
        let _ = site;
        Vec::new()
    }

    /// What the condition states at the point `x` of the boundary, at the
    /// time of `ctx` ([DA-075](https://github.com/biface/oxiflow/issues/234)):
    /// a value, a flux or a combination of the two, without any formula of a
    /// discretisation.
    ///
    /// `ctx` holds the variables declared in `required_variables()`.
    ///
    /// Defaults to `None`: the condition acts through [`apply`](Self::apply)
    /// only, and is refused where data are needed.
    ///
    /// # Errors
    ///
    /// [`OxiflowError`] if the data cannot be computed: a missing variable, a
    /// value that is not finite.
    fn data(&self, x: &[f64], ctx: &ComputeContext) -> Result<Option<BoundaryData>, OxiflowError> {
        let _ = (x, ctx);
        Ok(None)
    }

    /// Value the condition imposes in the ghost cell at `depth`, in place of
    /// the one that follows from its [`data`](Self::data)
    /// ([DD-042](https://github.com/biface/oxiflow/issues/100),
    /// [#188](https://github.com/biface/oxiflow/issues/188)).
    ///
    /// Schemes with ghost cells mirror the interior value through the
    /// boundary ([`BoundaryData::mirror`]), which suits a condition on the
    /// value or on the gradient. Override this method for another meaning:
    /// [`InjectionInlet`] gives the state of the fluid that enters, whatever
    /// the interior holds. The finite-difference calculators read it too, at
    /// `depth` 1, as the value one spacing beyond the end node.
    ///
    /// # Parameters
    ///
    /// - `depth` — ghost layer, counted outwards from the boundary: `1` is
    ///   the nearest.
    /// - `interior_at_depth` — value of the interior cell it mirrors.
    /// - `node` — the boundary node, its inner neighbour and their distance.
    /// - `ctx` — context of the evaluation, with its time.
    fn ghost_value(
        &self,
        depth: usize,
        interior_at_depth: f64,
        node: &BoundaryNode,
        ctx: &ComputeContext,
    ) -> Option<f64> {
        let _ = (depth, interior_at_depth, node, ctx);
        None
    }
}

// ── Test condition ────────────────────────────────────────────────────────────

/// Test condition setting some nodes to a value that may depend on time,
/// declared as constrained nodes ([DD-070](https://github.com/biface/oxiflow/issues/200)) or not, and counting its
/// applications. Shared by the solver tests.
#[cfg(test)]
pub(crate) struct PinnedNodes {
    nodes: Vec<usize>,
    value: Box<dyn Fn(f64) -> f64 + Send + Sync>,
    declared: Vec<usize>,
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

#[cfg(test)]
impl PinnedNodes {
    /// Sets `nodes` to `value(t)` without declaring them, as a condition
    /// written before [DD-070](https://github.com/biface/oxiflow/issues/200).
    pub(crate) fn new(nodes: &[usize], value: impl Fn(f64) -> f64 + Send + Sync + 'static) -> Self {
        Self {
            nodes: nodes.to_vec(),
            value: Box::new(value),
            declared: Vec::new(),
            calls: Default::default(),
        }
    }

    /// Declares the pinned nodes through `constrained_nodes`.
    pub(crate) fn declared(self) -> Self {
        let nodes = self.nodes.clone();
        self.declaring(&nodes)
    }

    /// Declares `nodes` through `constrained_nodes`, whatever `apply` sets —
    /// for the tests of an inconsistent declaration.
    pub(crate) fn declaring(mut self, nodes: &[usize]) -> Self {
        self.declared = nodes.to_vec();
        self
    }

    /// Counter of the calls to `apply`.
    pub(crate) fn calls(&self) -> std::sync::Arc<std::sync::atomic::AtomicUsize> {
        std::sync::Arc::clone(&self.calls)
    }
}

#[cfg(test)]
impl std::fmt::Debug for PinnedNodes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedNodes")
            .field("nodes", &self.nodes)
            .field("declared", &self.declared)
            .finish()
    }
}

#[cfg(test)]
impl RequiresContext for PinnedNodes {
    fn required_variables(&self) -> Vec<crate::context::variable::ContextVariable> {
        vec![]
    }
}

#[cfg(test)]
impl BoundaryCondition for PinnedNodes {
    fn boundary_type(&self) -> BoundaryType {
        BoundaryType::Dirichlet
    }

    fn apply(
        &self,
        values: &mut [f64],
        ctx: &ComputeContext,
        _site: &BoundarySite,
    ) -> Result<(), OxiflowError> {
        let value = (self.value)(ctx.time());
        for &i in &self.nodes {
            values[i] = value;
        }
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    fn constrained_nodes(&self, _site: &BoundarySite) -> Vec<usize> {
        self.declared.clone()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::site::OnMesh;
    use crate::context::variable::ContextVariable;
    use crate::mesh::structured::UniformGrid1D;
    use crate::mesh::Discretization;
    use nalgebra::DVector;
    use std::sync::Arc;

    // ── Fixtures ──────────────────────────────────────────────────────────────

    #[derive(Debug)]
    struct ZeroFluxBC;

    impl RequiresContext for ZeroFluxBC {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![]
        }
    }

    impl BoundaryCondition for ZeroFluxBC {
        fn boundary_type(&self) -> BoundaryType {
            BoundaryType::Neumann
        }
        fn apply(
            &self,
            _values: &mut [f64],
            _ctx: &ComputeContext,
            _site: &BoundarySite,
        ) -> Result<(), OxiflowError> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct FixedInletBC {
        value: f64,
    }

    impl RequiresContext for FixedInletBC {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![]
        }
        fn priority(&self) -> u32 {
            50
        }
    }

    impl BoundaryCondition for FixedInletBC {
        fn boundary_type(&self) -> BoundaryType {
            BoundaryType::Dirichlet
        }
        fn location(&self) -> Option<BoundaryLocation> {
            Some(BoundaryLocation::Inlet)
        }
        fn apply(
            &self,
            values: &mut [f64],
            _ctx: &ComputeContext,
            _site: &BoundarySite,
        ) -> Result<(), OxiflowError> {
            if !values.is_empty() {
                values[0] = self.value;
            }
            Ok(())
        }
    }

    #[derive(Debug)]
    struct TimeDependentBC;

    impl RequiresContext for TimeDependentBC {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![ContextVariable::Time]
        }
    }

    impl BoundaryCondition for TimeDependentBC {
        fn boundary_type(&self) -> BoundaryType {
            BoundaryType::Dirichlet
        }
        fn apply(
            &self,
            values: &mut [f64],
            ctx: &ComputeContext,
            _site: &BoundarySite,
        ) -> Result<(), OxiflowError> {
            if !values.is_empty() {
                values[0] = ctx.time();
            }
            Ok(())
        }
    }

    fn make_mesh() -> Arc<UniformGrid1D> {
        Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap())
    }

    fn make_state(n: usize) -> DVector<f64> {
        DVector::from_element(n, 0.0)
    }

    // ── BoundaryType ──────────────────────────────────────────────────────────

    #[test]
    fn boundary_type_variants_are_distinct() {
        assert_ne!(BoundaryType::Dirichlet, BoundaryType::Neumann);
        assert_ne!(BoundaryType::Neumann, BoundaryType::Robin);
        assert_ne!(BoundaryType::Robin, BoundaryType::Periodic);
    }

    #[test]
    fn boundary_type_clone_preserves_equality() {
        assert_eq!(BoundaryType::Robin.clone(), BoundaryType::Robin);
    }

    #[test]
    fn boundary_type_debug_non_empty() {
        for t in [
            BoundaryType::Dirichlet,
            BoundaryType::Neumann,
            BoundaryType::Robin,
            BoundaryType::Periodic,
        ] {
            assert!(!format!("{:?}", t).is_empty());
        }
    }

    // ── BoundaryLocation ──────────────────────────────────────────────────────

    #[test]
    fn boundary_location_variants_are_distinct() {
        assert_ne!(BoundaryLocation::Inlet, BoundaryLocation::Outlet);
        assert_ne!(BoundaryLocation::Wall, BoundaryLocation::Symmetry);
        assert_ne!(
            BoundaryLocation::Interface,
            BoundaryLocation::PhaseInterface
        );
        assert_ne!(
            BoundaryLocation::PhaseInterface,
            BoundaryLocation::CouplingInterface,
        );
    }

    #[test]
    fn boundary_location_custom_equality_by_name() {
        let a = BoundaryLocation::Custom("membrane".into());
        let b = BoundaryLocation::Custom("membrane".into());
        let c = BoundaryLocation::Custom("wall_left".into());
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn boundary_location_clone_preserves_equality() {
        let loc = BoundaryLocation::Custom("top".into());
        assert_eq!(loc.clone(), loc);
    }

    #[test]
    fn boundary_location_debug_non_empty() {
        let locations = [
            BoundaryLocation::Inlet,
            BoundaryLocation::Outlet,
            BoundaryLocation::Wall,
            BoundaryLocation::Symmetry,
            BoundaryLocation::Periodic,
            BoundaryLocation::Interface,
            BoundaryLocation::PhaseInterface,
            BoundaryLocation::CouplingInterface,
            BoundaryLocation::Custom("test".into()),
        ];
        for loc in &locations {
            assert!(!format!("{:?}", loc).is_empty());
        }
    }

    // ── Object safety ─────────────────────────────────────────────────────────

    #[test]
    fn trait_is_object_safe() {
        let bcs: Vec<Box<dyn BoundaryCondition>> =
            vec![Box::new(ZeroFluxBC), Box::new(FixedInletBC { value: 1.0 })];
        assert_eq!(bcs.len(), 2);
    }

    #[test]
    fn boxed_bc_can_be_applied() {
        let bc: Box<dyn BoundaryCondition> = Box::new(FixedInletBC {
            value: std::f64::consts::PI,
        });
        let mesh = make_mesh();
        let mut state = make_state(mesh.n_dof());
        let ctx = ComputeContext::new(0.0, 0.01);
        assert!(bc.apply_on(&mut state, &ctx, &mesh).is_ok());
        assert!((state[0] - std::f64::consts::PI).abs() < 1e-12);
    }

    // ── boundary_type() ───────────────────────────────────────────────────────

    #[test]
    fn boundary_type_returned_correctly() {
        assert_eq!(ZeroFluxBC.boundary_type(), BoundaryType::Neumann);
        assert_eq!(
            FixedInletBC { value: 0.0 }.boundary_type(),
            BoundaryType::Dirichlet
        );
        assert_eq!(TimeDependentBC.boundary_type(), BoundaryType::Dirichlet);
    }

    #[test]
    fn boundary_type_accessible_via_dyn() {
        let bc: &dyn BoundaryCondition = &ZeroFluxBC;
        assert_eq!(bc.boundary_type(), BoundaryType::Neumann);
    }

    // ── location() ────────────────────────────────────────────────────────────

    #[test]
    fn location_default_is_none() {
        assert!(ZeroFluxBC.location().is_none());
        assert!(TimeDependentBC.location().is_none());
    }

    #[test]
    fn location_override_returned_correctly() {
        assert_eq!(
            FixedInletBC { value: 0.0 }.location(),
            Some(BoundaryLocation::Inlet)
        );
    }

    #[test]
    fn location_accessible_via_dyn() {
        let bc: &dyn BoundaryCondition = &FixedInletBC { value: 0.0 };
        assert_eq!(bc.location(), Some(BoundaryLocation::Inlet));
    }

    // ── RequiresContext supertrait ─────────────────────────────────────────────

    #[test]
    fn required_variables_forwarded_via_dyn() {
        let bc: &dyn BoundaryCondition = &TimeDependentBC;
        assert!(bc.required_variables().contains(&ContextVariable::Time));
    }

    #[test]
    fn optional_variables_default_is_empty() {
        assert!(ZeroFluxBC.optional_variables().is_empty());
    }

    #[test]
    fn depends_on_default_is_empty() {
        assert!(ZeroFluxBC.depends_on().is_empty());
    }

    #[test]
    fn priority_default_is_100() {
        assert_eq!(ZeroFluxBC.priority(), 100);
    }

    #[test]
    fn priority_can_be_overridden() {
        assert_eq!(FixedInletBC { value: 0.0 }.priority(), 50);
    }

    // ── apply() ───────────────────────────────────────────────────────────────

    #[test]
    fn zero_flux_bc_does_not_modify_state() {
        let mesh = make_mesh();
        let mut state = DVector::from_element(mesh.n_dof(), 2.0);
        let ctx = ComputeContext::new(0.0, 0.01);
        ZeroFluxBC.apply_on(&mut state, &ctx, &mesh).unwrap();
        assert!(state.iter().all(|&v| (v - 2.0).abs() < 1e-12));
    }

    #[test]
    fn fixed_inlet_bc_sets_first_dof() {
        let mesh = make_mesh();
        let mut state = make_state(mesh.n_dof());
        let ctx = ComputeContext::new(0.0, 0.01);
        FixedInletBC { value: 42.0 }
            .apply_on(&mut state, &ctx, &mesh)
            .unwrap();
        assert!((state[0] - 42.0).abs() < 1e-12);
        assert!(state.iter().skip(1).all(|&v| v == 0.0));
    }

    #[test]
    fn time_dependent_bc_reads_context_time() {
        let mesh = make_mesh();
        let mut state = make_state(mesh.n_dof());
        let ctx = ComputeContext::new(3.5, 0.01);
        TimeDependentBC.apply_on(&mut state, &ctx, &mesh).unwrap();
        assert!((state[0] - 3.5).abs() < 1e-12);
    }

    // ── ghost_value() (DD-042) ─────────────────────────────────────────────

    #[test]
    fn ghost_value_defaults_to_none() {
        let ctx = ComputeContext::new(0.0, 0.01);
        assert_eq!(
            ZeroFluxBC.ghost_value(1, 2.0, &BoundaryNode::new(0, 1, 0.1), &ctx),
            None
        );
        assert_eq!(
            FixedInletBC { value: 0.0 }.ghost_value(2, 2.0, &BoundaryNode::new(0, 1, 0.1), &ctx),
            None
        );
    }

    // ── Debug supertrait ──────────────────────────────────────────────────────

    #[test]
    fn debug_output_is_non_empty() {
        let bc: &dyn BoundaryCondition = &ZeroFluxBC;
        assert!(!format!("{:?}", bc).is_empty());
    }
}
