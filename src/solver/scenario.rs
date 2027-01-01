//! # Module `solver::scenario`
//!
//! Problem declaration — `Scenario` (WHAT pole, [DD-020](https://github.com/biface/oxiflow/issues/57), issue [#32](https://github.com/biface/oxiflow/issues/32)).
//!
//! ## Design
//!
//! `Scenario` is unified: it handles both single-domain (J1) and multi-domain
//! (J3) problems. The single-domain case is the degenerate case with one element
//! in `domains` and empty `couplings`. Ergonomic helpers cover the single-domain
//! case without verbosity; additional domains and coupling operators are added
//! without any API change ([DD-020](https://github.com/biface/oxiflow/issues/57)).

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use crate::boundary::{BoundaryCondition, BoundaryConditionSpec, BoundarySite, SharedUnknown};
use crate::context::error::OxiflowError;
use crate::context::variable::ContextVariable;
use crate::coupling::{CouplingOperator, Interface};
use crate::discretization::support::{BoundSupport, BoundSupports};
use crate::discretization::{FieldSupport, FieldSupports};
use crate::expression::Expression;
use crate::mesh::spec::DescribedMesh;
use crate::mesh::{BoundaryRegion, Discretization, Mesh, MeshSpec};
use crate::model::spec::InitialSource;
use crate::model::traits::PhysicalModel;
use crate::model::{InitialStateSpec, ModelSpec, PrescribedInitialState};
use crate::solver::initialisation::{initial_state, InitialExpression};
use crate::solver::prepared::domain_conditions;

// ── DomainId ──────────────────────────────────────────────────────────────────

/// Typed identifier for a domain within a multi-domain scenario.
///
/// A single-domain scenario uses `DomainId::default()` ("default"). In a
/// multi-domain scenario, each domain gets a meaningful identifier for
/// coupling resolution.
///
/// # Examples
///
/// ```rust
/// use oxiflow::solver::scenario::DomainId;
///
/// let id = DomainId::new("column");
/// assert_eq!(id.as_str(), "column");
///
/// let default_id = DomainId::default();
/// assert_eq!(default_id.as_str(), "default");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DomainId(String);

impl DomainId {
    /// Creates a new domain identifier.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the identifier as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for DomainId {
    fn default() -> Self {
        Self("default".to_string())
    }
}

impl std::fmt::Display for DomainId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<&str> for DomainId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

// ── Domain ────────────────────────────────────────────────────────────────────

/// Single physical domain: model + mesh + boundary conditions.
///
/// `boundary_conditions` is empty unless conditions are added with the
/// `Domain::with_boundary_conditions` builder.
///
/// # Serialisation
///
/// `Domain` does not implement `serde::Serialize` / `serde::Deserialize`.
/// It holds `Box<dyn PhysicalModel>`, `Arc<dyn Mesh>`, and
/// `Box<dyn BoundaryCondition>` (trait objects), which cannot be serialised
/// directly. See `SimulationSnapshot` ([DT-025](https://github.com/biface/oxiflow/issues/66) Option B).
#[non_exhaustive]
pub struct Domain {
    /// Unique identifier for this domain.
    pub id: DomainId,
    /// Physical model — declares and computes field equations.
    pub model: Box<dyn PhysicalModel>,
    /// Spatial mesh, the geometry of the domain — INV-1.
    ///
    /// Shared, so that what is built on this geometry (the support of a
    /// field, a flux scheme, a calculator) can hold it without copying the
    /// nodes ([DA-074](https://github.com/biface/oxiflow/issues/233), item 8).
    pub mesh: Arc<dyn Mesh>,
    /// Boundary conditions applied after context calculation, before physics.
    pub boundary_conditions: Vec<Arc<dyn BoundaryCondition>>,
    /// Supports bound to the fields of the model, by name; the nodes of the
    /// mesh for the others.
    bound_supports: BoundSupports,
    /// Expressions the fields start from, in the order of the calls.
    initial_expressions: Vec<InitialExpression>,
}

impl Domain {
    /// Creates a new domain with the given id, model, and mesh.
    ///
    /// `boundary_conditions` is initialised to an empty list. Use
    /// `with_boundary_conditions` to attach BCs.
    ///
    /// The domain takes the boxed mesh over as a shared one, `domain.mesh`:
    /// clone that `Arc` to build a component on the same nodes.
    pub fn new(
        id: impl Into<DomainId>,
        model: Box<dyn PhysicalModel>,
        mesh: Box<dyn Mesh>,
    ) -> Self {
        Self {
            id: id.into(),
            model,
            mesh: Arc::from(mesh),
            boundary_conditions: vec![],
            bound_supports: BoundSupports::default(),
            initial_expressions: vec![],
        }
    }

    /// Places the unknowns of a field the model defines
    /// ([`PhysicalModel::fields`]) on `support`
    /// ([DA-074](https://github.com/biface/oxiflow/issues/233), item 3).
    ///
    /// A field without a support of its own is on the nodes of the domain
    /// mesh. The model does not know its supports: the same one runs on
    /// other supports by changing the domain (INV-8).
    ///
    /// The binding is checked with the initial state, by
    /// [`Scenario::validate`] and by the solvers: a field the model does not
    /// define, a field bound twice or a support of another dimension than the
    /// mesh is an `OxiflowError::InvalidDomain`.
    ///
    /// # Examples
    ///
    /// The velocity of an acoustic model on the midpoints of the grid that
    /// carries the pressure:
    ///
    /// ```rust
    /// use std::sync::Arc;
    /// use oxiflow::discretization::{Discretization, FieldSupport};
    /// use oxiflow::mesh::UniformGrid1D;
    /// use oxiflow::solver::Domain;
    /// # use oxiflow::context::{ComputeContext, ContextValue, ContextVariable, OxiflowError, PhysicalQuantity};
    /// # use oxiflow::mesh::Mesh;
    /// # use oxiflow::model::{FieldDefinition, FieldRank, PhysicalModel, RequiresContext};
    /// # struct Acoustics;
    /// # impl RequiresContext for Acoustics {
    /// #     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
    /// # }
    /// # impl PhysicalModel for Acoustics {
    /// #     fn compute_physics(&self, state: &ContextValue, _: &ComputeContext)
    /// #         -> Result<ContextValue, OxiflowError> { Ok(state.clone()) }
    /// #     fn initial_state(&self, _: &dyn Mesh) -> ContextValue { ContextValue::Scalar(0.0) }
    /// #     fn name(&self) -> &str { "acoustics" }
    /// #     fn fields(&self) -> Vec<FieldDefinition> {
    /// #         vec![
    /// #             FieldDefinition::new("pressure", PhysicalQuantity::pressure(), FieldRank::Scalar),
    /// #             FieldDefinition::new("velocity", PhysicalQuantity::velocity(), FieldRank::Vector),
    /// #         ]
    /// #     }
    /// # }
    /// let midpoints = UniformGrid1D::new(4, 0.125, 0.875)?;
    /// let domain = Domain::new("pipe", Box::new(Acoustics), Box::new(UniformGrid1D::new(5, 0.0, 1.0)?))
    ///     .with_field_support("velocity", FieldSupport::Mesh(Arc::new(midpoints)));
    ///
    /// assert_eq!(domain.supports().of("pressure").n_dof(), 5);
    /// assert_eq!(domain.supports().of("velocity").n_dof(), 4);
    /// # Ok::<(), OxiflowError>(())
    /// ```
    pub fn with_field_support(
        mut self,
        field: impl Into<Cow<'static, str>>,
        support: FieldSupport,
    ) -> Self {
        self.bound_supports = self.bound_supports.with(field.into(), support);
        self
    }

    /// The supports bound to fields, in the order of the calls.
    pub(crate) fn bound_supports(&self) -> &[BoundSupport] {
        self.bound_supports.as_slice()
    }

    /// The supports of the fields, over the mesh of the domain: what the
    /// engine places in each [`ComputeContext`](crate::context::ComputeContext).
    pub fn supports(&self) -> FieldSupports {
        FieldSupports::from_parts(Arc::clone(&self.mesh), self.bound_supports.clone())
    }

    /// Starts the only field of the domain from `value`, a function u₀(x, t)
    /// written as data ([DD-072](https://github.com/biface/oxiflow/issues/215)),
    /// instead of the initial condition of the model.
    ///
    /// It is evaluated at the position of each unknown of the support of the
    /// field, and at the time the run starts: the same expression describes
    /// the state on any mesh, in 1D, 2D or 3D. For a model that defines no
    /// field ([`PhysicalModel::fields`]), the state is a `ScalarField` on the
    /// nodes of the mesh. For one that defines several, use
    /// [`with_field_initial_expression`](Self::with_field_initial_expression).
    ///
    /// A state prescribed by [`PrescribedInitialState`], a snapshot for
    /// instance, takes precedence over the expression.
    ///
    /// The expression is checked with the initial state, by
    /// [`Scenario::validate`] and by the solvers: a coordinate the mesh does
    /// not have is an `OxiflowError::InvalidDomain`, a point where the
    /// expression has no value an `OxiflowError::Expression` that gives the
    /// position and the time.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use oxiflow::expression::Expression;
    /// use oxiflow::mesh::UniformGrid1D;
    /// use oxiflow::solver::{initialisation::initial_state, Domain};
    /// # use oxiflow::context::{ComputeContext, ContextValue, ContextVariable, OxiflowError};
    /// # use oxiflow::model::{PhysicalModel, RequiresContext};
    /// # struct Heat;
    /// # impl RequiresContext for Heat {
    /// #     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
    /// # }
    /// # impl PhysicalModel for Heat {
    /// #     fn compute_physics(&self, state: &ContextValue, _: &ComputeContext)
    /// #         -> Result<ContextValue, OxiflowError> { Ok(state.clone()) }
    /// #     fn name(&self) -> &str { "heat" }
    /// # }
    /// let grid = UniformGrid1D::new(3, 0.0, 1.0)?;
    /// let bar = Domain::new("bar", Box::new(Heat), Box::new(grid))
    ///     .with_initial_expression(300.0 + 10.0 * Expression::Coord(0));
    ///
    /// let start = initial_state(&bar, 0.0)?;
    /// assert_eq!(start.as_scalar_field()?.as_slice(), &[300.0, 305.0, 310.0]);
    /// # Ok::<(), OxiflowError>(())
    /// ```
    pub fn with_initial_expression(mut self, value: impl Into<Expression>) -> Self {
        self.initial_expressions.push(InitialExpression {
            field: None,
            components: vec![value.into()],
        });
        self
    }

    /// Starts the field `field` of the model from `components`, one
    /// expression per component of the field; see
    /// [`with_initial_expression`](Self::with_initial_expression).
    ///
    /// The fields without an expression keep the initial condition of the
    /// model. A field the model does not define, one given twice and a wrong
    /// number of components are each an `OxiflowError::InvalidDomain`, found
    /// with the initial state.
    ///
    /// # Examples
    ///
    /// A pressure pulse in a pipe, the velocity being at rest:
    ///
    /// ```rust
    /// # use oxiflow::expression::Expression;
    /// # use oxiflow::solver::Domain;
    /// # fn start(pipe: Domain) -> Domain {
    /// let x = Expression::Coord(0);
    /// pipe.with_field_initial_expression("pressure", [(-(x - 0.5).powi(2) / 0.01).exp()])
    ///     .with_field_initial_expression("velocity", [0.0.into()])
    /// # }
    /// ```
    pub fn with_field_initial_expression(
        mut self,
        field: impl Into<Cow<'static, str>>,
        components: impl IntoIterator<Item = Expression>,
    ) -> Self {
        self.initial_expressions.push(InitialExpression {
            field: Some(field.into()),
            components: components.into_iter().collect(),
        });
        self
    }

    /// The initial expressions, in the order of the calls.
    pub(crate) fn initial_expressions(&self) -> &[InitialExpression] {
        &self.initial_expressions
    }

    /// Attaches boundary conditions to this domain.
    ///
    /// Replaces any previously set boundary conditions.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use oxiflow::boundary::{DanckwertsInlet, DanckwertsOutlet};
    /// use oxiflow::mesh::UniformGrid1D;
    /// use oxiflow::solver::Domain;
    /// # use nalgebra::DVector;
    /// # use oxiflow::context::{ComputeContext, ContextValue, ContextVariable, OxiflowError};
    /// # use oxiflow::mesh::Mesh;
    /// # use oxiflow::model::{PhysicalModel, RequiresContext};
    /// # struct Decay;
    /// # impl RequiresContext for Decay {
    /// #     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
    /// # }
    /// # impl PhysicalModel for Decay {
    /// #     fn compute_physics(
    /// #         &self,
    /// #         state: &ContextValue,
    /// #         _ctx: &ComputeContext,
    /// #     ) -> Result<ContextValue, OxiflowError> {
    /// #         Ok(ContextValue::ScalarField(-state.as_scalar_field()?.clone()))
    /// #     }
    /// #     fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
    /// #         ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 1.0))
    /// #     }
    /// #     fn name(&self) -> &str { "decay" }
    /// # }
    /// # let model = Box::new(Decay);
    /// let mesh = Box::new(UniformGrid1D::new(50, 0.0, 1.0)?);
    /// let inlet_bc = DanckwertsInlet::new(
    ///     1e-3, // dispersion
    ///     0.1,  // velocity
    ///     ContextVariable::External { name: "feed".into() },
    /// );
    /// let outlet_bc = DanckwertsOutlet::new();
    /// let domain = Domain::new("column", model, mesh)
    ///     .with_boundary_conditions(vec![Box::new(inlet_bc), Box::new(outlet_bc)]);
    /// # Ok::<(), OxiflowError>(())
    /// ```
    pub fn with_boundary_conditions(mut self, bcs: Vec<Box<dyn BoundaryCondition>>) -> Self {
        self.boundary_conditions = bcs.into_iter().map(Arc::from).collect();
        self
    }
}

// ── DomainSpec ────────────────────────────────────────────────────────────────

/// External, serialisable description of a [`Domain`]: its mesh, model,
/// boundary conditions and initial state, each given by its own spec
/// ([DT-027](https://github.com/biface/oxiflow/issues/75) amendment 1,
/// [#108](https://github.com/biface/oxiflow/issues/108)).
///
/// A `DomainSpec` is consumed once, by `TryFrom<DomainSpec> for Domain`:
/// the mesh is built once and shared between the domain and the model that
/// needs it (a flux scheme), the model is wrapped in a
/// [`PrescribedInitialState`] when `initial_state` gives values (an
/// expression is given to the domain instead), and the domain is checked against its mesh as [`Scenario::validate`] would. `Domain`
/// itself stays non-serialisable ([DT-025](https://github.com/biface/oxiflow/issues/66)):
/// the spec is the external form, never a serialised domain.
///
/// With the `serde` feature, a domain reads from a configuration file:
///
/// ```text
/// id: column
/// mesh:
///   UniformGrid1D: { n_points: 200, x_start: 0.0, x_end: 0.25 }
/// model:
///   Discretized:
///     scheme:
///       FVUpwind: { velocity: 1.0e-3, diffusion: 1.0e-6, boundary: Truncation }
/// boundary_conditions:
///   - DanckwertsInlet: { dispersion: 1.0e-6, velocity: 1.0e-3, feed_variable: { External: { name: feed } } }
///   - DanckwertsOutlet: {}
/// initial_state: { Uniform: 0.0 }   # optional, the model's own state otherwise
/// ```
///
/// # Examples
///
/// ```rust
/// use oxiflow::boundary::{BoundaryConditionSpec, BoundaryValueSpec};
/// use oxiflow::mesh::MeshSpec;
/// use oxiflow::model::{InitialStateSpec, ModelSpec};
/// use oxiflow::operators::{FluxBoundarySpec, FluxSchemeSpec};
/// use oxiflow::solver::{Domain, DomainSpec};
///
/// let spec = DomainSpec::new(
///     "column",
///     MeshSpec::UniformGrid1D { n_points: 51, x_start: 0.0, x_end: 1.0 },
///     ModelSpec::Discretized {
///         scheme: FluxSchemeSpec::FVUpwind {
///             velocity: 1.0,
///             diffusion: 1e-3,
///             boundary: FluxBoundarySpec::Truncation,
///         },
///         name: None,
///     },
/// )
/// .with_boundary_conditions(vec![BoundaryConditionSpec::Dirichlet {
///     region: "x_min".into(),
///     value: BoundaryValueSpec::Constant(1.0),
/// }])
/// .with_initial_state(InitialStateSpec::Uniform(0.0));
///
/// let domain = Domain::try_from(spec)?;
/// assert_eq!(domain.mesh.n_dof(), 51);
/// assert_eq!(domain.model.name(), "fv_upwind");
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct DomainSpec {
    /// Identifier of the domain.
    pub id: DomainId,
    /// The mesh.
    pub mesh: MeshSpec,
    /// The physical model.
    pub model: ModelSpec,
    /// Boundary conditions, none when absent.
    #[cfg_attr(feature = "serde", serde(default))]
    pub boundary_conditions: Vec<BoundaryConditionSpec>,
    /// Initial state; the model's own when absent.
    #[cfg_attr(feature = "serde", serde(default))]
    pub initial_state: Option<InitialStateSpec>,
}

impl DomainSpec {
    /// A domain `id` with `mesh` and `model`, no boundary condition, and the
    /// model's own initial state.
    pub fn new(id: impl Into<DomainId>, mesh: MeshSpec, model: ModelSpec) -> Self {
        Self {
            id: id.into(),
            mesh,
            model,
            boundary_conditions: vec![],
            initial_state: None,
        }
    }

    /// Sets the boundary conditions, replacing any set before.
    pub fn with_boundary_conditions(mut self, conditions: Vec<BoundaryConditionSpec>) -> Self {
        self.boundary_conditions = conditions;
        self
    }

    /// Sets the initial state.
    pub fn with_initial_state(mut self, state: InitialStateSpec) -> Self {
        self.initial_state = Some(state);
        self
    }
}

impl TryFrom<DomainSpec> for Domain {
    type Error = OxiflowError;

    /// Builds the domain `spec` describes.
    ///
    /// # Errors
    ///
    /// - those of `Arc::<dyn Mesh>::try_from` if the mesh parameters are
    ///   invalid ([`MeshSpec`]);
    /// - `OxiflowError::InvalidDomain` if the mesh is not a uniform 1D grid:
    ///   every model [`ModelSpec`] describes is built on one, until the
    ///   finite-element discretisation
    ///   ([#218](https://github.com/biface/oxiflow/issues/218));
    /// - `OxiflowError::InvalidDomain` if a boundary condition is on a region
    ///   whose name the mesh does not know, with those it knows;
    /// - `OxiflowError::ExternalData` if a tabulated value of a boundary
    ///   condition has fewer than two points or unordered times;
    /// - `OxiflowError::InvalidDomain` if a boundary condition cannot act on
    ///   the mesh ([`BoundaryCondition::check_on`]);
    /// - `OxiflowError::InvalidDomain` if the initial state does not have one
    ///   value per node of the mesh, or is an expression that reads a
    ///   coordinate the mesh does not have;
    /// - `OxiflowError::Expression` if the initial expression has no value at
    ///   a node. One that reads the time is evaluated when the run starts,
    ///   since the start time belongs to the [`Scenario`].
    fn try_from(spec: DomainSpec) -> Result<Self, OxiflowError> {
        let grid = match spec.mesh.describe()? {
            DescribedMesh::Grid(grid) => grid,
            DescribedMesh::Elements(mesh) => {
                return Err(OxiflowError::InvalidDomain(format!(
                    "domain '{}': its model needs a uniform 1D grid, its mesh is made of \
                     elements in dimension {}; no model on such a mesh can be described yet",
                    spec.id,
                    mesh.spatial_dimension()
                )))
            }
        };
        let mut model = spec.model.into_model(Arc::clone(&grid));
        let mut initial_expressions = vec![];
        let mut starts_from_time = false;
        match spec.initial_state.map(|s| s.into_source(grid.n_dof())) {
            Some(InitialSource::State(state)) => {
                model = Box::new(PrescribedInitialState::new(model, state));
            }
            Some(InitialSource::Expression(expression)) => {
                starts_from_time = expression.reads_time();
                initial_expressions.push(InitialExpression {
                    field: None,
                    components: vec![expression],
                });
            }
            None => {}
        }
        let boundary_conditions = spec
            .boundary_conditions
            .into_iter()
            .map(|condition| condition.into_condition(grid.as_ref()).map(Arc::from))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| in_domain(&spec.id, error))?;
        let domain = Domain {
            id: spec.id,
            model,
            mesh: grid,
            boundary_conditions,
            bound_supports: BoundSupports::default(),
            initial_expressions,
        };
        check_mesh(&domain)?;
        for condition in &domain.boundary_conditions {
            condition
                .check_on(domain.mesh.as_ref())
                .map_err(|error| in_domain(&domain.id, error))?;
        }
        match initial_state(&domain, 0.0) {
            // It may have a value at the start time of the scenario.
            Err(OxiflowError::Expression { .. }) if starts_from_time => {}
            Err(error) => return Err(error),
            Ok(_) => {}
        }
        Ok(domain)
    }
}

// ── Scenario ──────────────────────────────────────────────────────────────────

/// Complete problem declaration — WHAT pole.
///
/// Holds one or more `Domain`s, coupling operators between them (J3), and
/// the simulation start time. Single-domain problems use the ergonomic helper
/// `Scenario::single()`. Multi-domain problems add domains and couplings without
/// any breaking change ([DD-020](https://github.com/biface/oxiflow/issues/57)).
///
/// `Scenario` is declarative — it contains no solving logic. The `Solver`
/// receives it and validates it via `context_requirements()` before solving.
///
/// # Serialisation
///
/// `Scenario` does not implement `serde::Serialize` / `serde::Deserialize`.
/// It contains `Vec<Domain>`, which holds trait objects (`Box<dyn PhysicalModel>`,
/// `Arc<dyn Mesh>`). Restoring a simulation from a snapshot requires user code
/// to reconstruct `Scenario` from its own configuration and inject the physical
/// state from `SimulationSnapshot` ([DT-025](https://github.com/biface/oxiflow/issues/66) Option B, v0.6.0).
///
/// # Examples
///
/// ```rust
/// use oxiflow::solver::scenario::Scenario;
/// use oxiflow::model::traits::{PhysicalModel, RequiresContext};
/// use oxiflow::context::variable::ContextVariable;
/// use oxiflow::context::value::ContextValue;
/// use oxiflow::context::compute::ComputeContext;
/// use oxiflow::context::error::OxiflowError;
/// use oxiflow::mesh::{Mesh, UniformGrid1D};
/// use nalgebra::DVector;
///
/// struct ConstantModel;
/// impl RequiresContext for ConstantModel {
///     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
/// }
/// impl PhysicalModel for ConstantModel {
///     fn compute_physics(&self, s: &ContextValue, _: &ComputeContext)
///         -> Result<ContextValue, OxiflowError> { Ok(s.clone()) }
///     fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
///         ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 0.0))
///     }
///     fn name(&self) -> &str { "constant" }
/// }
///
/// let mesh = Box::new(UniformGrid1D::new(10, 0.0, 1.0).unwrap());
/// let scenario = Scenario::single(Box::new(ConstantModel), mesh);
/// assert_eq!(scenario.n_domains(), 1);
/// ```
pub struct Scenario {
    /// Physical domains — at least one required.
    domains: Vec<Domain>,
    /// Coupling operators between domains (J3, [DA-011](https://github.com/biface/oxiflow/issues/11), INV-3).
    couplings: Vec<Box<dyn CouplingOperator>>,
    /// Interfaces shared between domains (J3, [DA-011](https://github.com/biface/oxiflow/issues/11)).
    interfaces: Vec<Interface>,
    /// Simulation start time.
    pub t_start: f64,
}

impl Scenario {
    // ── Constructors ──────────────────────────────────────────────────────────

    /// Creates a single-domain scenario (J1 default).
    ///
    /// Uses `DomainId::default()` as the domain identifier.
    /// `t_start` defaults to `0.0`.
    pub fn single(model: Box<dyn PhysicalModel>, mesh: Box<dyn Mesh>) -> Self {
        Self {
            domains: vec![Domain::new(DomainId::default(), model, mesh)],
            couplings: vec![],
            interfaces: vec![],
            t_start: 0.0,
        }
    }

    /// Creates a single-domain scenario with a custom start time.
    pub fn single_from(model: Box<dyn PhysicalModel>, mesh: Box<dyn Mesh>, t_start: f64) -> Self {
        Self {
            domains: vec![Domain::new(DomainId::default(), model, mesh)],
            couplings: vec![],
            interfaces: vec![],
            t_start,
        }
    }

    /// Creates a multi-domain scenario from a list of domains (J3 path).
    ///
    /// Domains are provided as pre-built `Domain` instances, each under its
    /// own identifier: the solvers and the orchestrator key states, histories
    /// and couplings by [`DomainId`].
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if `domains` is empty or if two domains
    /// share an identifier ([#230](https://github.com/biface/oxiflow/issues/230)).
    pub fn multi(domains: Vec<Domain>) -> Result<Self, OxiflowError> {
        if domains.is_empty() {
            return Err(OxiflowError::InvalidDomain(
                "Scenario requires at least one domain".into(),
            ));
        }
        check_unique_ids(&domains)?;
        Ok(Self {
            domains,
            couplings: vec![],
            interfaces: vec![],
            t_start: 0.0,
        })
    }

    /// Sets the simulation start time.
    pub fn with_t_start(mut self, t_start: f64) -> Self {
        self.t_start = t_start;
        self
    }

    /// Adds a coupling operator and its associated interface (J3, INV-3).
    ///
    /// The interface is extracted from the operator via `CouplingOperator::interface()`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use oxiflow::context::MultiDomainState;
    /// # use oxiflow::coupling::{CouplingContext, CouplingOperator, Interface};
    /// use oxiflow::mesh::UniformGrid1D;
    /// use oxiflow::solver::{Domain, DomainId, Scenario};
    /// # use nalgebra::DVector;
    /// # use oxiflow::context::{ComputeContext, ContextValue, ContextVariable, OxiflowError};
    /// # use oxiflow::mesh::Mesh;
    /// # use oxiflow::model::{PhysicalModel, RequiresContext};
    /// # struct Decay;
    /// # impl RequiresContext for Decay {
    /// #     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
    /// # }
    /// # impl PhysicalModel for Decay {
    /// #     fn compute_physics(
    /// #         &self,
    /// #         state: &ContextValue,
    /// #         _ctx: &ComputeContext,
    /// #     ) -> Result<ContextValue, OxiflowError> {
    /// #         Ok(ContextValue::ScalarField(-state.as_scalar_field()?.clone()))
    /// #     }
    /// #     fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
    /// #         ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 1.0))
    /// #     }
    /// #     fn name(&self) -> &str { "decay" }
    /// # }
    /// # struct Transfer { interface: Interface }
    /// # impl RequiresContext for Transfer {
    /// #     fn required_variables(&self) -> Vec<ContextVariable> { vec![] }
    /// # }
    /// # impl CouplingOperator for Transfer {
    /// #     fn apply(
    /// #         &self,
    /// #         states: &MultiDomainState,
    /// #         _ctx: &CouplingContext,
    /// #         _interface: &Interface,
    /// #     ) -> Result<MultiDomainState, OxiflowError> {
    /// #         Ok(states.clone())
    /// #     }
    /// #     fn interface(&self) -> &Interface { &self.interface }
    /// # }
    /// let domains = vec![
    ///     Domain::new("lahar", Box::new(Decay), Box::new(UniformGrid1D::new(20, 0.0, 1.0)?)),
    ///     Domain::new("lake", Box::new(Decay), Box::new(UniformGrid1D::new(10, 0.0, 1.0)?)),
    /// ];
    /// # let my_coupling_op = Transfer {
    /// #     interface: Interface::new(DomainId::new("lahar"), DomainId::new("lake")),
    /// # };
    /// let scenario = Scenario::multi(domains)?
    ///     .with_coupling(Box::new(my_coupling_op));
    /// # Ok::<(), OxiflowError>(())
    /// ```
    pub fn with_coupling(mut self, coupling: Box<dyn CouplingOperator>) -> Self {
        self.interfaces.push(coupling.interface().clone());
        self.couplings.push(coupling);
        self
    }

    // ── Accessors ─────────────────────────────────────────────────────────────

    /// Returns the number of domains.
    pub fn n_domains(&self) -> usize {
        self.domains.len()
    }

    /// Returns the number of coupling operators.
    pub fn n_couplings(&self) -> usize {
        self.couplings.len()
    }

    /// Returns a reference to all coupling operators.
    pub fn couplings(&self) -> &[Box<dyn CouplingOperator>] {
        &self.couplings
    }

    /// Returns a reference to all interfaces.
    pub fn interfaces(&self) -> &[Interface] {
        &self.interfaces
    }

    /// Returns a reference to all domains.
    pub fn domains(&self) -> &[Domain] {
        &self.domains
    }

    /// Returns the single domain — convenience for J1 single-domain scenarios.
    ///
    /// # Errors
    ///
    /// Returns `OxiflowError::InvalidDomain` if the scenario has more than one domain.
    pub fn single_domain(&self) -> Result<&Domain, OxiflowError> {
        if self.domains.len() != 1 {
            return Err(OxiflowError::InvalidDomain(format!(
                "expected 1 domain, found {}",
                self.domains.len()
            )));
        }
        Ok(&self.domains[0])
    }

    // ── Context aggregation ───────────────────────────────────────────────────

    /// Aggregates context variable requirements from all domains.
    ///
    /// Collects the requirements of the models, of the boundary conditions
    /// and of the coupling operators, sorted and deduplicated.
    pub fn context_requirements(&self) -> Vec<ContextVariable> {
        self.requirements_where(|_| true)
    }

    /// The variables required on the domain `id`: by its model, by its
    /// boundary conditions, and by the coupling operators whose interface
    /// has it on one side, since an operator reads its requirements on both
    /// ([`CouplingContext`](crate::coupling::CouplingContext)). Sorted and
    /// deduplicated.
    pub(crate) fn domain_requirements(&self, id: &DomainId) -> Vec<ContextVariable> {
        self.requirements_where(|domain| domain == id)
    }

    /// The requirements of the domains `wanted` and of the couplings with
    /// one of them on a side, sorted and deduplicated.
    fn requirements_where(&self, wanted: impl Fn(&DomainId) -> bool) -> Vec<ContextVariable> {
        let mut requirements = Vec::new();
        for domain in self.domains.iter().filter(|domain| wanted(&domain.id)) {
            requirements.extend(domain.model.required_variables());
            for condition in &domain.boundary_conditions {
                requirements.extend(condition.required_variables());
            }
        }
        for coupling in &self.couplings {
            let interface = coupling.interface();
            if wanted(interface.source()) || wanted(interface.target()) {
                requirements.extend(coupling.required_variables());
            }
        }
        requirements.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
        requirements.dedup();
        requirements
    }

    // ── Validation ────────────────────────────────────────────────────────────

    /// Validates scenario consistency before solving.
    ///
    /// Verifies that at least one domain is present, that no two domains
    /// share an identifier, that every coupling interface names two domains
    /// of the scenario ([#230](https://github.com/biface/oxiflow/issues/230)),
    /// that no domain has an empty mesh, and that the initial state of each
    /// domain can be built and has the shape of its fields
    /// ([`initial_state`]):
    ///
    /// - a model that defines fields ([`PhysicalModel::fields`]) has each of
    ///   them bound to one support at most, of the dimension of the mesh, and
    ///   an initial state with as many rows as the support has unknowns and
    ///   as many components as the definition gives;
    /// - for a model that defines none, the length of a `ScalarField` or the
    ///   row count of a `VectorField` is the number of nodes of the mesh. The
    ///   other `ContextValue` variants are not sized by the mesh and are left
    ///   unchecked.
    ///
    /// The boundary conditions of each domain must designate regions its mesh
    /// has and fields its model defines, and only one of them the rest of the
    /// boundary of a field. If the model defines its fields, each part of the
    /// boundary must be covered for every field whose equation has spatial
    /// derivatives: by a condition, or by a coupling interface placed there
    /// with [`Interface::with_regions`]
    /// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    ///
    /// Context requirements are not checked here: a requirement that no
    /// calculator provides is reported when the calculator chain is built
    /// ([`build_calculator_chain`](crate::solver::chain::build_calculator_chain)).
    ///
    /// This method builds the initial states and drops them.
    /// [`Solver::solve`](crate::solver::Solver::solve) and the orchestrator
    /// make the same checks before the first step, on the state they start
    /// from; a caller that drives
    /// [`SteppableSolver::step`](crate::solver::methods::SteppableSolver::step)
    /// in its own loop calls this method, or `initial_state`, itself.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if the scenario has no domain, if two
    /// domains share an identifier, if an interface names a domain the
    /// scenario does not hold or a region its mesh does not have, if a
    /// domain's mesh is empty, if a part of a boundary is not covered; the
    /// errors of
    /// [`DomainConditions::with_fields`](crate::boundary::DomainConditions::with_fields);
    /// and those of `initial_state`.
    pub fn validate(&self) -> Result<(), OxiflowError> {
        self.check_structure()?;
        self.domains.iter().try_for_each(|domain| {
            initial_state(domain, self.t_start)?;
            domain_conditions(domain, &self.interface_regions(&domain.id)).map(drop)
        })
    }

    /// The unknowns of the domain `id` that several boundary conditions hold:
    /// the corner of two walls, or a region designated twice
    /// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    ///
    /// The condition declared last prevails. The solvers do not call this
    /// method: it is there to check a scenario.
    ///
    /// # Errors
    ///
    /// Those of [`validate`](Self::validate) for this domain;
    /// `OxiflowError::InvalidDomain` if the scenario does not hold it.
    pub fn shared_unknowns(&self, id: &DomainId) -> Result<Vec<SharedUnknown>, OxiflowError> {
        let domain = self.domain(id).ok_or_else(|| {
            OxiflowError::InvalidDomain(format!("the scenario does not hold domain '{id}'"))
        })?;
        let state = initial_state(domain, self.t_start)?;
        let conditions = domain_conditions(domain, &self.interface_regions(id))?;
        Ok(conditions.shared_unknowns(&state))
    }

    fn domain(&self, id: &DomainId) -> Option<&Domain> {
        self.domains.iter().find(|domain| &domain.id == id)
    }

    /// The regions of the boundary of the domain `id` that belong to a
    /// coupling interface.
    pub(crate) fn interface_regions(&self, id: &DomainId) -> Vec<BoundaryRegion> {
        let sides = self.interfaces.iter().flat_map(Interface::sides);
        sides
            .filter(|(domain, _)| *domain == id)
            .filter_map(|(_, region)| region)
            .collect()
    }

    /// The part of [`validate`](Self::validate) that does not need the
    /// initial states: the solvers call it, then build each state, checked,
    /// once.
    pub(crate) fn check_structure(&self) -> Result<(), OxiflowError> {
        if self.domains.is_empty() {
            return Err(OxiflowError::InvalidDomain(
                "Scenario has no domains".into(),
            ));
        }
        check_unique_ids(&self.domains)?;
        self.check_interfaces()?;
        self.domains.iter().try_for_each(check_mesh)?;
        self.check_derived_quantities()
    }

    /// Checks that every derived quantity required on a domain exists there:
    /// its field, its axis and the rank its operator applies to
    /// ([DA-079](https://github.com/biface/oxiflow/issues/267)).
    fn check_derived_quantities(&self) -> Result<(), OxiflowError> {
        self.domains.iter().try_for_each(|domain| {
            let required = self.domain_requirements(&domain.id);
            check_derived(domain, &required)
        })
    }

    /// Checks that every coupling interface names two domains of the
    /// scenario, and regions of their boundaries: the orchestrator reads and
    /// writes the coupled states under these identifiers.
    fn check_interfaces(&self) -> Result<(), OxiflowError> {
        for interface in &self.interfaces {
            for (id, region) in interface.sides() {
                let Some(domain) = self.domain(id) else {
                    return Err(OxiflowError::InvalidDomain(format!(
                        "{interface} names domain '{id}', which the scenario does not hold"
                    )));
                };
                if let Some(region) = region {
                    BoundarySite::new(Arc::clone(&domain.mesh), region).map_err(|error| {
                        OxiflowError::InvalidDomain(format!(
                            "{interface} is on {region} of domain '{id}': {error}"
                        ))
                    })?;
                }
            }
        }
        Ok(())
    }
}

/// Checks that no two of `domains` share an identifier.
fn check_unique_ids(domains: &[Domain]) -> Result<(), OxiflowError> {
    let mut seen = HashSet::with_capacity(domains.len());
    for domain in domains {
        if !seen.insert(&domain.id) {
            return Err(OxiflowError::InvalidDomain(format!(
                "two domains share the identifier '{}'",
                domain.id
            )));
        }
    }
    Ok(())
}

/// Checks that the derived quantities among `variables` exist for the model of
/// `domain`.
pub(crate) fn check_derived(
    domain: &Domain,
    variables: &[ContextVariable],
) -> Result<(), OxiflowError> {
    let mut derived = variables
        .iter()
        .filter_map(|variable| match variable {
            ContextVariable::Derived(derivation) => Some(derivation),
            _ => None,
        })
        .peekable();
    if derived.peek().is_none() {
        return Ok(());
    }
    let (fields, dimension) = (domain.model.fields(), domain.mesh.spatial_dimension());
    derived.try_for_each(|derivation| {
        derivation.check(&fields, dimension).map_err(|reason| {
            OxiflowError::InvalidDomain(format!("domain '{}': {derivation}: {reason}", domain.id))
        })
    })
}

/// Names the domain an `InvalidDomain` error is about.
pub(crate) fn in_domain(id: &DomainId, error: OxiflowError) -> OxiflowError {
    match error {
        OxiflowError::InvalidDomain(message) => {
            OxiflowError::InvalidDomain(format!("domain '{id}': {message}"))
        }
        other => other,
    }
}

/// Checks that `domain` has a non-empty mesh.
fn check_mesh(domain: &Domain) -> Result<(), OxiflowError> {
    if domain.mesh.n_dof() == 0 {
        return Err(OxiflowError::InvalidDomain(format!(
            "domain '{}' has empty mesh",
            domain.id
        )));
    }
    Ok(())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::compute::ComputeContext;
    use crate::context::error::OxiflowError;
    use crate::context::value::ContextValue;
    use crate::context::variable::ContextVariable;
    use crate::mesh::structured::UniformGrid1D;
    use crate::model::traits::{PhysicalModel, RequiresContext};
    use nalgebra::DVector;

    // ── Fixtures ──────────────────────────────────────────────────────────────

    struct NeedsTime;
    impl RequiresContext for NeedsTime {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![ContextVariable::Time]
        }
    }
    impl PhysicalModel for NeedsTime {
        fn compute_physics(
            &self,
            s: &ContextValue,
            _: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            Ok(s.clone())
        }
        fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
            ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 0.0))
        }
        fn name(&self) -> &str {
            "needs_time"
        }
    }

    struct NeedsGradient;
    impl RequiresContext for NeedsGradient {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![ContextVariable::partial(0)]
        }
    }
    impl PhysicalModel for NeedsGradient {
        fn compute_physics(
            &self,
            s: &ContextValue,
            _: &ComputeContext,
        ) -> Result<ContextValue, OxiflowError> {
            Ok(s.clone())
        }
        fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
            ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 0.0))
        }
        fn name(&self) -> &str {
            "needs_gradient"
        }
    }

    fn make_mesh() -> Box<dyn Mesh> {
        Box::new(UniformGrid1D::new(10, 0.0, 1.0).unwrap())
    }

    // ── DomainId ──────────────────────────────────────────────────────────────

    #[test]
    fn domain_id_new() {
        let id = DomainId::new("col_a");
        assert_eq!(id.as_str(), "col_a");
    }

    #[test]
    fn domain_id_default_is_default() {
        assert_eq!(DomainId::default().as_str(), "default");
    }

    #[test]
    fn domain_id_from_str() {
        let id: DomainId = "lake".into();
        assert_eq!(id.as_str(), "lake");
    }

    #[test]
    fn domain_id_display() {
        assert_eq!(format!("{}", DomainId::new("river")), "river");
    }

    #[test]
    fn domain_id_equality() {
        assert_eq!(DomainId::new("a"), DomainId::new("a"));
        assert_ne!(DomainId::new("a"), DomainId::new("b"));
    }

    // ── Scenario::single ──────────────────────────────────────────────────────

    #[test]
    fn single_creates_one_domain() {
        let s = Scenario::single(Box::new(NeedsTime), make_mesh());
        assert_eq!(s.n_domains(), 1);
    }

    #[test]
    fn single_t_start_defaults_to_zero() {
        let s = Scenario::single(Box::new(NeedsTime), make_mesh());
        assert_eq!(s.t_start, 0.0);
    }

    #[test]
    fn single_from_sets_t_start() {
        let s = Scenario::single_from(Box::new(NeedsTime), make_mesh(), 5.0);
        assert_eq!(s.t_start, 5.0);
    }

    #[test]
    fn with_t_start_builder() {
        let s = Scenario::single(Box::new(NeedsTime), make_mesh()).with_t_start(2.5);
        assert_eq!(s.t_start, 2.5);
    }

    // ── Scenario::multi ───────────────────────────────────────────────────────

    #[test]
    fn multi_with_two_domains() {
        let d1 = Domain::new("a", Box::new(NeedsTime), make_mesh());
        let d2 = Domain::new("b", Box::new(NeedsGradient), make_mesh());
        let s = Scenario::multi(vec![d1, d2]).unwrap();
        assert_eq!(s.n_domains(), 2);
    }

    #[test]
    fn multi_empty_returns_error() {
        assert!(Scenario::multi(vec![]).is_err());
    }

    #[test]
    fn multi_rejects_two_domains_with_the_same_identifier() {
        let d1 = Domain::new("lake", Box::new(NeedsTime), make_mesh());
        let d2 = Domain::new("lake", Box::new(NeedsGradient), make_mesh());
        let err = Scenario::multi(vec![d1, d2]).err().unwrap();
        assert!(matches!(err, OxiflowError::InvalidDomain(ref m) if m.contains("'lake'")));
    }

    // ── single_domain ─────────────────────────────────────────────────────────

    #[test]
    fn single_domain_ok_for_one_domain() {
        let s = Scenario::single(Box::new(NeedsTime), make_mesh());
        assert!(s.single_domain().is_ok());
        assert_eq!(s.single_domain().unwrap().id, DomainId::default());
    }

    #[test]
    fn single_domain_err_for_multi() {
        let d1 = Domain::new("a", Box::new(NeedsTime), make_mesh());
        let d2 = Domain::new("b", Box::new(NeedsGradient), make_mesh());
        let s = Scenario::multi(vec![d1, d2]).unwrap();
        assert!(s.single_domain().is_err());
    }

    // ── context_requirements ─────────────────────────────────────────────────

    #[test]
    fn requirements_from_single_domain() {
        let s = Scenario::single(Box::new(NeedsTime), make_mesh());
        let reqs = s.context_requirements();
        assert!(reqs.contains(&ContextVariable::Time));
    }

    #[test]
    fn requirements_aggregated_and_deduped_across_domains() {
        let d1 = Domain::new("a", Box::new(NeedsTime), make_mesh());
        let d2 = Domain::new("b", Box::new(NeedsTime), make_mesh());
        let s = Scenario::multi(vec![d1, d2]).unwrap();
        // Time appears in both domains — dedup → only once
        let reqs = s.context_requirements();
        assert_eq!(
            reqs.iter().filter(|v| **v == ContextVariable::Time).count(),
            1
        );
    }

    #[test]
    fn requirements_union_of_all_domains() {
        let d1 = Domain::new("a", Box::new(NeedsTime), make_mesh());
        let d2 = Domain::new("b", Box::new(NeedsGradient), make_mesh());
        let s = Scenario::multi(vec![d1, d2]).unwrap();
        let reqs = s.context_requirements();
        assert!(reqs.contains(&ContextVariable::Time));
        assert!(reqs.contains(&ContextVariable::partial(0)));
    }

    // ── validate ──────────────────────────────────────────────────────────────

    #[test]
    fn validate_ok_for_valid_scenario() {
        let s = Scenario::single(Box::new(NeedsTime), make_mesh());
        assert!(s.validate().is_ok());
    }

    /// `ZeroDerivative` started from `state`, on the 10-node `make_mesh()`.
    fn prescribed_scenario(state: ContextValue) -> Scenario {
        use crate::model::{PrescribedInitialState, ZeroDerivative};
        let model = PrescribedInitialState::new(Box::new(ZeroDerivative { initial: 0.0 }), state);
        Scenario::single(Box::new(model), make_mesh())
    }

    #[test]
    fn validate_accepts_initial_fields_sized_by_the_mesh() {
        use nalgebra::DMatrix;
        let scalar = ContextValue::ScalarField(DVector::zeros(10));
        let vector = ContextValue::VectorField(DMatrix::zeros(10, 3));
        assert!(prescribed_scenario(scalar).validate().is_ok());
        assert!(prescribed_scenario(vector).validate().is_ok());
    }

    #[test]
    fn validate_rejects_a_scalar_initial_field_of_the_wrong_length() {
        let state = ContextValue::ScalarField(DVector::zeros(9));
        let err = prescribed_scenario(state).validate().unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(ref m)
            if m.contains("9 rows") && m.contains("10 nodes")));
    }

    #[test]
    fn validate_rejects_a_vector_initial_field_with_the_wrong_row_count() {
        use nalgebra::DMatrix;
        let state = ContextValue::VectorField(DMatrix::zeros(11, 2));
        let err = prescribed_scenario(state).validate().unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(ref m)
            if m.contains("11 rows") && m.contains("10 nodes")));
    }

    #[test]
    fn validate_leaves_initial_values_not_sized_by_the_mesh_unchecked() {
        assert!(prescribed_scenario(ContextValue::Scalar(1.0))
            .validate()
            .is_ok());
    }

    #[test]
    fn validate_names_the_domain_whose_initial_state_is_mis_sized() {
        use crate::model::{PrescribedInitialState, ZeroDerivative};
        let wrong = PrescribedInitialState::new(
            Box::new(ZeroDerivative { initial: 0.0 }),
            ContextValue::ScalarField(DVector::zeros(3)),
        );
        let s = Scenario::multi(vec![
            Domain::new("first", Box::new(NeedsTime), make_mesh()),
            Domain::new("second", Box::new(wrong), make_mesh()),
        ])
        .unwrap();
        let err = s.validate().unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(ref m) if m.contains("'second'")));
    }

    /// Two domains, `a` and `b`, coupled across `interface`.
    fn coupled_scenario(interface: crate::coupling::Interface) -> Scenario {
        use crate::coupling::PassthroughCoupling;
        Scenario::multi(vec![
            Domain::new("a", Box::new(NeedsTime), make_mesh()),
            Domain::new("b", Box::new(NeedsTime), make_mesh()),
        ])
        .unwrap()
        .with_coupling(Box::new(PassthroughCoupling { interface }))
    }

    #[test]
    fn validate_accepts_an_interface_between_two_domains_of_the_scenario() {
        use crate::coupling::Interface;
        let s = coupled_scenario(Interface::new(DomainId::new("a"), DomainId::new("b")));
        assert!(s.validate().is_ok());
    }

    #[test]
    fn validate_rejects_an_interface_on_an_unknown_source() {
        use crate::coupling::Interface;
        let s = coupled_scenario(Interface::new(DomainId::new("river"), DomainId::new("b")));
        let err = s.validate().unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(ref m)
            if m.contains("Interface(river → b)") && m.contains("'river'")));
    }

    #[test]
    fn validate_rejects_an_interface_on_an_unknown_target() {
        use crate::coupling::Interface;
        let s = coupled_scenario(Interface::new(DomainId::new("a"), DomainId::new("lake")));
        let err = s.validate().unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(ref m) if m.contains("'lake'")));
    }

    #[test]
    fn validate_rejects_two_domains_with_the_same_identifier() {
        // `multi` refuses them; `validate` guards any other way to build the
        // list, so the check is exercised on the list directly.
        let domains = vec![
            Domain::new("lake", Box::new(NeedsTime), make_mesh()),
            Domain::new("lake", Box::new(NeedsTime), make_mesh()),
        ];
        let s = Scenario {
            domains,
            couplings: vec![],
            interfaces: vec![],
            t_start: 0.0,
        };
        let err = s.validate().unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(ref m) if m.contains("'lake'")));
    }

    // ── BoundaryCondition integration ─────────────────────────────────────────

    use crate::boundary::BoundaryCondition;
    use crate::context::compute::ComputeContext as Ctx;

    #[derive(Debug)]
    struct TimeDependentBC;

    impl RequiresContext for TimeDependentBC {
        fn required_variables(&self) -> Vec<ContextVariable> {
            vec![ContextVariable::Time]
        }
    }

    impl BoundaryCondition for TimeDependentBC {
        fn boundary_type(&self) -> crate::boundary::BoundaryType {
            crate::boundary::BoundaryType::Dirichlet
        }
        fn apply(
            &self,
            _values: &mut [f64],
            _ctx: &Ctx,
            _site: &crate::boundary::BoundarySite,
        ) -> Result<(), OxiflowError> {
            Ok(())
        }
    }

    #[test]
    fn domain_with_boundary_conditions_stores_bcs() {
        let bc: Box<dyn BoundaryCondition> = Box::new(TimeDependentBC);
        let domain =
            Domain::new("col", Box::new(NeedsTime), make_mesh()).with_boundary_conditions(vec![bc]);
        assert_eq!(domain.boundary_conditions.len(), 1);
    }

    #[test]
    fn the_domain_mesh_is_shared_without_a_copy() {
        let grid = Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap());
        let nodes = grid.coordinates(0).as_ptr();
        let domain = Domain::new("d", Box::new(NeedsTime), Box::new(Arc::clone(&grid)));
        assert_eq!(domain.mesh.coordinates(0).as_ptr(), nodes);

        let held = Arc::clone(&domain.mesh);
        drop(domain);
        assert_eq!(held.n_dof(), 5);
        assert_eq!(held.coordinates(0).as_ptr(), nodes);
    }

    #[test]
    fn domain_new_has_empty_bcs() {
        let domain = Domain::new("col", Box::new(NeedsTime), make_mesh());
        assert!(domain.boundary_conditions.is_empty());
    }

    #[test]
    fn context_requirements_includes_bc_variables() {
        let bc: Box<dyn BoundaryCondition> = Box::new(TimeDependentBC);
        let domain = Domain::new("col", Box::new(NeedsGradient), make_mesh())
            .with_boundary_conditions(vec![bc]);
        let scenario = Scenario::multi(vec![domain]).unwrap();
        let reqs = scenario.context_requirements();
        // NeedsGradient requires a derivative; TimeDependentBC requires Time.
        assert!(reqs.contains(&ContextVariable::Time));
        assert!(reqs.contains(&ContextVariable::partial(0)));
    }

    #[test]
    fn context_requirements_deduplicates_bc_and_model_variables() {
        // Both model and BC require Time — must appear only once.
        let bc: Box<dyn BoundaryCondition> = Box::new(TimeDependentBC);
        let domain =
            Domain::new("col", Box::new(NeedsTime), make_mesh()).with_boundary_conditions(vec![bc]);
        let scenario = Scenario::multi(vec![domain]).unwrap();
        let reqs = scenario.context_requirements();
        assert_eq!(
            reqs.iter().filter(|v| **v == ContextVariable::Time).count(),
            1
        );
    }

    // ── Field supports ───────────────────────────────────────────────────────

    #[test]
    fn a_bound_support_reaches_the_supports_of_the_domain() {
        use crate::discretization::support::tests::Midpoints;
        use crate::model::DefinedFields;

        let grid = Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap());
        let domain = Domain::new(
            "pipe",
            Box::new(DefinedFields::acoustic()),
            Box::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap()),
        )
        .with_field_support("velocity", FieldSupport::Nodal(Arc::new(Midpoints(grid))));

        let supports = domain.supports();
        assert_eq!(supports.of("velocity").n_dof(), 4);
        assert!(Arc::ptr_eq(supports.mesh(), &domain.mesh));
    }
}
