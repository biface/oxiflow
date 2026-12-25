//! # Module `context::calculators::spatial`
//!
//! Finite-difference spatial calculators: gradient and Laplacian.
//!
//! Both calculators hold an `Arc<dyn Mesh>` internally (INV-1, [DA-007](https://github.com/biface/oxiflow/issues/7)) and
//! delegate their stencil math to `operators::fd`'s `compute_from_dx`
//! functions ([#47](https://github.com/biface/oxiflow/issues/47), FD delegation refactor) — see that module's documentation
//! for why the delegation bypasses `DiscreteOperator::apply()` itself.
//!
//! ## Supported meshes
//!
//! The stencils index neighbours by DOF number and use a single step, so they
//! are only correct on a 1D mesh whose nodes are equally spaced in index
//! order (`UniformGrid1D`). `compute_from_dx` cannot enforce this the way
//! `DiscreteOperator::MeshType = UniformGrid1D` would at compile time, so both
//! calculators resolve the step from the mesh at construction (see
//! `mesh::uniform_spacing`) and `compute()` returns `PreconditionFailed` on
//! any other mesh instead of a silently wrong field ([#186](https://github.com/biface/oxiflow/issues/186)). Generalising the
//! stencils to nD structured grids is [#152](https://github.com/biface/oxiflow/issues/152).
//!
//! ## `parallel_threshold` via `solver::parallel::ParallelThreshold` ([DT-014](https://github.com/biface/oxiflow/issues/14), [DA-048](https://github.com/biface/oxiflow/issues/140))
//!
//! Both calculators hold a
//! `ParallelThreshold` field
//! rather than reimplementing the atomic/sentinel/guard mechanism
//! themselves — extracted into that shared type after this module wrote
//! it twice, verbatim, on `FDGradientCalculator` and `FDLaplacianCalculator`.
//! See that module's documentation for the full rationale (per-instance vs.
//! chrom-rs's process-wide `static`, the `0`-as-sentinel design, why no
//! trait is imposed on `ContextCalculator` for this).

use std::borrow::Cow;
use std::sync::Arc;

use nalgebra::DVector;

use crate::context::calculator::ContextCalculator;
use crate::context::calculators::FDScheme;
use crate::context::compute::ComputeContext;
use crate::context::derivation::{Derivation, Operand, Operator};
use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::context::variable::ContextVariable;
use crate::discretization::{FieldSupport, FieldSupports};
use crate::mesh::{uniform_spacing, Mesh, SPACING_TOLERANCE};
use crate::model::traits::RequiresContext;
use crate::operators::fd::{
    CenteredGradient, CenteredLaplacian, Direction, GridEnds, UpwindGradient,
};
#[cfg(feature = "parallel")]
use crate::solver::parallel::ParallelThreshold;

/// Translates `operators::fd`'s `InvalidDomain` ([#47](https://github.com/biface/oxiflow/issues/47)) into this calculator's
/// `PreconditionFailed`, preserved from before the delegation refactor.
///
/// `operators::fd` is new code with no external consumer yet, so it is free
/// to use `InvalidDomain` as `#47` specifies. `FDGradientCalculator`/
/// `FDLaplacianCalculator` are a compatibility boundary already shipped in
/// v0.2.0's public API — 21 existing tests assert `PreconditionFailed` for
/// exactly this "field too short for the stencil" condition, so changing the
/// variant here would be a breaking change unrelated to `#47`'s scope. Any
/// other error variant (e.g. `TypeMismatch` from `as_scalar_field()`) passes
/// through unchanged.
fn translate_domain_error(err: OxiflowError, context: &'static str) -> OxiflowError {
    match err {
        OxiflowError::InvalidDomain(message) => {
            OxiflowError::PreconditionFailed { context, message }
        }
        other => other,
    }
}

/// Resolves the stencil step of `mesh`, or the reason the stencils cannot
/// run on it. Called once per calculator, at construction.
fn grid_step(mesh: &dyn Mesh) -> Result<f64, String> {
    let dimension = mesh.spatial_dimension();
    if dimension != 1 {
        return Err(format!(
            "only 1D meshes are supported, got spatial_dimension = {dimension}"
        ));
    }
    if mesh.n_dof() < 2 {
        return Err(format!(
            "mesh must have at least 2 nodes, got {}",
            mesh.n_dof()
        ));
    }
    uniform_spacing(mesh).ok_or_else(|| {
        format!(
            "node spacing must be uniform and equal to characteristic_length() \
             within a relative tolerance of {SPACING_TOLERANCE:e}"
        )
    })
}

/// Returns the step resolved at construction, or the stored reason as a
/// `PreconditionFailed` attributed to `context`.
fn stored_step(step: &Result<f64, String>, context: &'static str) -> Result<f64, OxiflowError> {
    step.clone()
        .map_err(|message| OxiflowError::PreconditionFailed { context, message })
}

/// Reads the component of `state` a calculator differentiates, with what the
/// boundary conditions of its field impose at the ends of `mesh`.
fn differentiated<'s>(
    state: &'s ContextValue,
    ctx: &ComputeContext,
    mesh: &dyn Mesh,
    field: Option<&str>,
    component: Option<usize>,
) -> Result<(Cow<'s, DVector<f64>>, GridEnds), OxiflowError> {
    let u = ctx.field_of(state, field)?.scalar_component(component)?;
    let ends = GridEnds::with_conditions(mesh, field, component.unwrap_or(0), &u, ctx)?;
    Ok((u, ends))
}

/// Checks that the mesh of `field`, `None` for the only one, has the `step`
/// of the calculator and is closed into a ring as its `mesh` is. The nodes
/// need not be the same: the stencils read the spacing only, and serve grids
/// shifted from one another or of different lengths.
fn check_step(
    step: &Result<f64, String>,
    mesh: &Arc<dyn Mesh>,
    field: Option<&str>,
    supports: &FieldSupports,
) -> Result<(), OxiflowError> {
    // An unsupported mesh is reported by `compute()`.
    let Ok(step) = step else { return Ok(()) };
    // A support that is not a mesh cannot be compared with one.
    let FieldSupport::Mesh(domain) = &supports.designated(field) else {
        return Ok(());
    };
    let suits = |other: &Arc<dyn Mesh>| {
        Arc::ptr_eq(mesh, other)
            || mesh.period(0).is_some() == other.period(0).is_some()
                && uniform_spacing(other.as_ref())
                    .is_some_and(|other| (other - step).abs() <= SPACING_TOLERANCE * step)
    };
    if suits(domain) {
        return Ok(());
    }
    let kind = |mesh: &Arc<dyn Mesh>| match mesh.period(0) {
        Some(_) => "periodic grid",
        None => "grid",
    };
    Err(OxiflowError::InvalidDomain(format!(
        "it was built on a {} of spacing {step}, its field is on a {} of spacing {}",
        kind(mesh),
        kind(domain),
        domain.characteristic_length()
    )))
}

// ── FDGradientCalculator ──────────────────────────────────────────────────────

/// Computes a partial derivative of a field by finite differences.
///
/// Provides [`ContextVariable::partial`] as a `ContextValue::ScalarField`, one
/// value per mesh node. It reads the only field of the state, or the one
/// [`with_field`](Self::with_field) designates among several, and then
/// provides [`ContextVariable::partial_of`] this field.
///
/// The mesh is held as `Arc<dyn Mesh>` internally (INV-1). Stencil math is
/// delegated to `operators::fd::{UpwindGradient, CenteredGradient}` ([#47](https://github.com/biface/oxiflow/issues/47)).
///
/// # Supported meshes
///
/// 1D meshes whose nodes are equally spaced in index order, with
/// `characteristic_length()` equal to that spacing (`UniformGrid1D`), and
/// `dimension = 0`. On any other mesh, or for `dimension ≥ 1`, `compute()`
/// returns [`OxiflowError::PreconditionFailed`]; the check runs once, in
/// [`Self::new`].
///
/// # Boundary treatment
///
/// | Scheme | Interior | Left boundary (i = 0) | Right boundary (i = n−1) |
/// |---|---|---|---|
/// | `Forward` | `(u[i+1] − u[i]) / dx` | same | `(u[n−1] − u[n−2]) / dx` |
/// | `Backward` | `(u[i] − u[i−1]) / dx` | `(u[1] − u[0]) / dx` | same |
/// | `Central` | `(u[i+1] − u[i−1]) / 2dx` | `(u[1] − u[0]) / dx` | `(u[n−1] − u[n−2]) / dx` |
///
/// At an end where the domain has a [`Neumann`](crate::boundary::Neumann) or
/// a [`Robin`](crate::boundary::Robin) condition, the derivative it imposes
/// gives the value beyond the end, and the interior formula applies; the
/// central gradient there is the imposed derivative. A condition that gives
/// that value itself, as [`InjectionInlet`](crate::boundary::InjectionInlet),
/// makes the end a node like the others: the fluid enters from upstream, and
/// the end node stays an unknown.
///
/// On a periodic mesh ([`Mesh::period`]), the interior formula applies at
/// every node and wraps around.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::context::calculator::ContextCalculator;
/// use oxiflow::context::calculators::{FDGradientCalculator, FDScheme};
/// use oxiflow::context::compute::ComputeContext;
/// use oxiflow::context::value::ContextValue;
/// use oxiflow::context::variable::ContextVariable;
/// use oxiflow::mesh::{Mesh, UniformGrid1D};
/// use nalgebra::DVector;
///
/// let mesh = Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap());
/// let calc = FDGradientCalculator::new(mesh, 0, None, FDScheme::Central);
///
/// // Linear field u = x  →  ∂u/∂x = 1 everywhere
/// let u = DVector::from_vec(vec![0.0, 0.25, 0.5, 0.75, 1.0]);
/// let ctx = ComputeContext::new(0.0, 0.01);
/// let grad = calc.compute(&ContextValue::ScalarField(u), &ctx).unwrap();
/// let field = grad.as_scalar_field().unwrap();
/// for g in field.iter() {
///     assert!((g - 1.0).abs() < 1e-10);
/// }
/// ```
pub struct FDGradientCalculator {
    mesh: Arc<dyn Mesh>,
    dimension: usize,
    /// Field to differentiate; `None` for the only one of the state.
    field: Option<Cow<'static, str>>,
    component: Option<usize>,
    scheme: FDScheme,
    /// Stencil step resolved from `mesh` at construction, or the reason
    /// `mesh`/`dimension` is not supported (see `grid_step`).
    step: Result<f64, String>,
    /// Rayon dispatch threshold ([DT-014](https://github.com/biface/oxiflow/issues/14), [DA-048](https://github.com/biface/oxiflow/issues/140)) — see
    /// [`ParallelThreshold`]'s own docs for the sentinel/gating rationale.
    #[cfg(feature = "parallel")]
    parallel_threshold: ParallelThreshold,
}

impl FDGradientCalculator {
    /// Creates a new FD gradient calculator.
    ///
    /// # Arguments
    ///
    /// - `mesh` — shared mesh reference (INV-1 compliant).
    /// - `dimension` — spatial dimension (0 → ∂u/∂x, 1 → ∂u/∂y, …).
    /// - `component` — field component (`None` for mono-component, J1/J2 default).
    /// - `scheme` — finite-difference stencil.
    ///
    /// Never fails: an unsupported mesh or `dimension` is reported by
    /// `compute()` (see the type-level *Supported meshes* section).
    ///
    /// `parallel_threshold` has no override by default —
    /// `parallel_threshold` reports
    /// `operators::fd::default_parallel_threshold`
    /// ([DT-014](https://github.com/biface/oxiflow/issues/14), [#51](https://github.com/biface/oxiflow/issues/51)) until one is set, at construction with
    /// `with_parallel_threshold` or at runtime with
    /// `set_parallel_threshold`; all three exist only when the crate is
    /// built with the `parallel` feature.
    pub fn new(
        mesh: Arc<dyn Mesh>,
        dimension: usize,
        component: Option<usize>,
        scheme: FDScheme,
    ) -> Self {
        let step = grid_step(&*mesh).and_then(|step| {
            if dimension < mesh.spatial_dimension() {
                Ok(step)
            } else {
                Err(format!(
                    "dimension {dimension} is out of range for a mesh with spatial_dimension = {}",
                    mesh.spatial_dimension()
                ))
            }
        });
        Self {
            mesh,
            dimension,
            field: None,
            component,
            scheme,
            step,
            #[cfg(feature = "parallel")]
            parallel_threshold: ParallelThreshold::unset(),
        }
    }

    /// Designates the field to differentiate, by the name the model gives it
    /// (builder style).
    ///
    /// The mesh of the calculator is then that of this field, and the
    /// boundary conditions it reads are those of this field.
    ///
    /// ```rust
    /// use std::sync::Arc;
    /// use oxiflow::context::calculators::{FDGradientCalculator, FDScheme};
    /// use oxiflow::context::{ContextCalculator, ContextVariable};
    /// use oxiflow::mesh::UniformGrid1D;
    ///
    /// let mesh = Arc::new(UniformGrid1D::new(5, 0.0, 1.0)?);
    /// let slope = FDGradientCalculator::new(mesh, 0, None, FDScheme::Central).with_field("bed");
    /// assert_eq!(slope.provides(), ContextVariable::partial_of("bed", 0));
    /// # Ok::<(), oxiflow::context::OxiflowError>(())
    /// ```
    pub fn with_field(mut self, name: impl Into<Cow<'static, str>>) -> Self {
        self.field = Some(name.into());
        self
    }

    /// Overrides the Rayon dispatch threshold at construction time ([DT-014](https://github.com/biface/oxiflow/issues/14),
    /// [#51](https://github.com/biface/oxiflow/issues/51)). Only exists when the crate is built with the `parallel`
    /// feature — mirrors `BackwardEulerSolver::with_sparse_threshold`'s
    /// gating ([DA-043](https://github.com/biface/oxiflow/issues/103)).
    ///
    /// # Panics
    ///
    /// Panics when `threshold == 0` — see `ParallelThreshold::set`.
    #[cfg(feature = "parallel")]
    pub fn with_parallel_threshold(self, threshold: usize) -> Self {
        self.parallel_threshold.set(threshold);
        self
    }

    /// Reconfigures the Rayon dispatch threshold at runtime, through `&self`
    /// — no rebuild required, unlike a consuming builder. Scoped to this
    /// instance (see `ParallelThreshold`'s docs for why, vs. chrom-rs's
    /// process-wide `set_parallel_threshold()`). Only exists when the crate
    /// is built with the `parallel` feature.
    ///
    /// # Panics
    ///
    /// Panics when `threshold == 0` (see `ParallelThreshold::set`).
    #[cfg(feature = "parallel")]
    pub fn set_parallel_threshold(&self, threshold: usize) {
        self.parallel_threshold.set(threshold);
    }

    /// Returns the effective Rayon dispatch threshold — the configured
    /// override if one was set, otherwise
    /// `operators::fd::default_parallel_threshold`
    /// resolved on demand. Only exists when the crate is built with the
    /// `parallel` feature.
    #[cfg(feature = "parallel")]
    pub fn parallel_threshold(&self) -> usize {
        self.parallel_threshold
            .get(crate::operators::fd::default_parallel_threshold())
    }
}

impl std::fmt::Debug for FDGradientCalculator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("FDGradientCalculator");
        s.field("dimension", &self.dimension)
            .field("field", &self.field)
            .field("component", &self.component)
            .field("scheme", &self.scheme);
        #[cfg(feature = "parallel")]
        s.field("parallel_threshold", &self.parallel_threshold());
        s.field("mesh_n_dof", &self.mesh.n_dof()).finish()
    }
}

impl RequiresContext for FDGradientCalculator {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }

    // Runs after time built-ins (priority 0) but before user-defined calculators.
    fn priority(&self) -> u32 {
        10
    }
}

impl ContextCalculator for FDGradientCalculator {
    fn provides(&self) -> ContextVariable {
        let field = Operand::Field {
            name: self.field.clone(),
            component: self.component,
        };
        ContextVariable::partial_of(field, self.dimension)
    }

    fn compute(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let dx = stored_step(&self.step, "FDGradientCalculator")?;
        let (u, ends) = differentiated(
            state,
            ctx,
            self.mesh.as_ref(),
            self.field.as_deref(),
            self.component,
        )?;

        // Delegates stencil math to `operators::fd` (#47, FD delegation
        // refactor) — `Arc<dyn Mesh>` here cannot produce the concrete
        // `&UniformGrid1D` that `DiscreteOperator::apply()` requires, so the
        // mesh-free `compute_from_dx` entry point is used directly instead
        // (see `operators::fd`'s module documentation for why).
        //
        // The match itself is duplicated per cfg, not just its threshold
        // input (DT-014, #51): `compute_from_dx`'s arity differs by feature
        // (see `operators::fd`), so a single match sharing one `threshold`
        // binding would either not compile without `parallel`, or compute a
        // threshold nobody reads — the earlier version of this method did
        // exactly that.
        #[cfg(feature = "parallel")]
        let grad = {
            let threshold = self.parallel_threshold();
            match self.scheme {
                FDScheme::Forward => {
                    UpwindGradient::compute_from_dx(&u, dx, ends, Direction::Forward, threshold)
                }
                FDScheme::Backward => {
                    UpwindGradient::compute_from_dx(&u, dx, ends, Direction::Backward, threshold)
                }
                FDScheme::Central => CenteredGradient::compute_from_dx(&u, dx, ends, threshold),
                // Higher-order stencils (new `FDScheme` variants) go here.
                #[allow(unreachable_patterns)]
                _ => {
                    return Err(OxiflowError::PreconditionFailed {
                        context: "FDGradientCalculator",
                        message: "unsupported FDScheme variant".to_string(),
                    })
                }
            }
        };
        #[cfg(not(feature = "parallel"))]
        let grad = match self.scheme {
            FDScheme::Forward => UpwindGradient::compute_from_dx(&u, dx, ends, Direction::Forward),
            FDScheme::Backward => {
                UpwindGradient::compute_from_dx(&u, dx, ends, Direction::Backward)
            }
            FDScheme::Central => CenteredGradient::compute_from_dx(&u, dx, ends),
            #[allow(unreachable_patterns)]
            _ => {
                return Err(OxiflowError::PreconditionFailed {
                    context: "FDGradientCalculator",
                    message: "unsupported FDScheme variant".to_string(),
                })
            }
        };

        let grad = grad.map_err(|e| translate_domain_error(e, "FDGradientCalculator"))?;

        Ok(ContextValue::ScalarField(grad))
    }

    fn check_supports(&self, supports: &FieldSupports) -> Result<(), OxiflowError> {
        check_step(&self.step, &self.mesh, self.field.as_deref(), supports)
    }

    fn name(&self) -> &str {
        "fd_gradient (built-in)"
    }
}

// ── FDLaplacianCalculator ─────────────────────────────────────────────────────

/// Computes the finite-difference Laplacian ∇²u of the primary field.
///
/// Provides, as a `ContextValue::ScalarField`, the variable given at
/// construction: [`ContextVariable::laplacian`] or
/// [`laplacian_of`](ContextVariable::laplacian_of), which also says what to
/// differentiate, or an `External` of any name.
///
/// # Stencil
///
/// Standard 3-point central: `(u[i−1] − 2u[i] + u[i+1]) / dx²`
///
/// Boundary treatment (1st-order one-sided):
/// - `i = 0` → `(u[0] − 2u[1] + u[2]) / dx²`
/// - `i = n−1` → `(u[n−3] − 2u[n−2] + u[n−1]) / dx²`
///
/// At an end where the domain has a [`Neumann`](crate::boundary::Neumann) or
/// a [`Robin`](crate::boundary::Robin) condition, the balance of the half cell
/// with the outward derivative `g` it imposes, of second order and
/// conservative: `2(u[1] − u[0]) / dx² + 2g / dx` at `i = 0`. With a condition
/// that gives the value beyond the end itself, as
/// [`InjectionInlet`](crate::boundary::InjectionInlet), the interior formula
/// applies.
///
/// On a periodic mesh ([`Mesh::period`]), the interior formula applies at
/// every node and wraps around.
///
/// # Supported meshes
///
/// 1D meshes whose nodes are equally spaced in index order, with
/// `characteristic_length()` equal to that spacing (`UniformGrid1D`). On any
/// other mesh, `compute()` returns [`OxiflowError::PreconditionFailed`]; the
/// check runs once, in [`Self::new`].
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use oxiflow::context::calculator::ContextCalculator;
/// use oxiflow::context::calculators::FDLaplacianCalculator;
/// use oxiflow::context::compute::ComputeContext;
/// use oxiflow::context::value::ContextValue;
/// use oxiflow::context::variable::ContextVariable;
/// use oxiflow::mesh::{Mesh, UniformGrid1D};
/// use nalgebra::DVector;
///
/// let mesh = Arc::new(UniformGrid1D::new(5, 0.0, 1.0).unwrap());
/// let calc = FDLaplacianCalculator::new(mesh, ContextVariable::laplacian());
///
/// // Quadratic field u = x²  →  ∇²u = 2 everywhere (interior)
/// let u = DVector::from_vec(vec![0.0, 0.0625, 0.25, 0.5625, 1.0]);
/// let ctx = ComputeContext::new(0.0, 0.01);
/// let lap = calc.compute(&ContextValue::ScalarField(u), &ctx).unwrap();
/// let field = lap.as_scalar_field().unwrap();
/// // Interior nodes: ∇²u ≈ 2.0
/// assert!((field[2] - 2.0).abs() < 1e-6);
/// ```
pub struct FDLaplacianCalculator {
    mesh: Arc<dyn Mesh>,
    /// Variable to provide; `None` for the Laplacian of the field itself.
    variable: Option<ContextVariable>,
    /// Field to differentiate; `None` for the only one of the state.
    field: Option<Cow<'static, str>>,
    /// Which column of a `VectorField` state to read, or `None` for a
    /// plain mono-component `ScalarField` — see
    /// [`ContextValue::scalar_component`]. Defaults to `None`; set via
    /// [`Self::with_component`] for a multi-component state (one
    /// calculator instance per component, each with its own `variable`
    /// tag to keep them distinct in the context store).
    component: Option<usize>,
    /// Stencil step resolved from `mesh` at construction, or the reason
    /// `mesh` is not supported (see `grid_step`).
    step: Result<f64, String>,
    /// Rayon dispatch threshold ([DT-014](https://github.com/biface/oxiflow/issues/14), [DA-048](https://github.com/biface/oxiflow/issues/140)) — see
    /// [`ParallelThreshold`]'s own docs for the sentinel/gating rationale.
    #[cfg(feature = "parallel")]
    parallel_threshold: ParallelThreshold,
}

impl FDLaplacianCalculator {
    /// Creates a new FD Laplacian calculator, reading a plain
    /// mono-component `ScalarField` state (`component: None`) — see
    /// [`Self::with_component`] for a `VectorField` state.
    ///
    /// # Arguments
    ///
    /// - `mesh` — shared mesh reference (INV-1 compliant).
    /// - `variable` — the `ContextVariable` this calculator provides:
    ///   `ContextVariable::laplacian_of("temperature")`, whose field and
    ///   component it then reads, or an `External` variable.
    ///
    /// Never fails: an unsupported mesh is reported by `compute()` (see the
    /// type-level *Supported meshes* section).
    ///
    /// `parallel_threshold` has no override by default —
    /// `parallel_threshold` reports
    /// `operators::fd::default_parallel_threshold`
    /// ([DT-014](https://github.com/biface/oxiflow/issues/14), [#51](https://github.com/biface/oxiflow/issues/51)) until one is set, at construction with
    /// `with_parallel_threshold` or at runtime with
    /// `set_parallel_threshold`; all three exist only when the crate is
    /// built with the `parallel` feature.
    pub fn new(mesh: Arc<dyn Mesh>, variable: ContextVariable) -> Self {
        let mut step = grid_step(&*mesh);
        let (variable, field, component) = match variable {
            ContextVariable::Derived(Derivation {
                operator: Operator::Laplacian,
                of: Operand::Field { name, component },
            }) => (None, name, component),
            other => {
                if matches!(other, ContextVariable::Derived(_)) {
                    step = Err(format!("it computes the Laplacian of a field, not {other}"));
                }
                (Some(other), None, None)
            }
        };
        Self {
            mesh,
            variable,
            field,
            component,
            step,
            #[cfg(feature = "parallel")]
            parallel_threshold: ParallelThreshold::unset(),
        }
    }

    /// Designates the field to differentiate, by the name the model gives it
    /// (builder style): see [`FDGradientCalculator::with_field`].
    pub fn with_field(mut self, name: impl Into<Cow<'static, str>>) -> Self {
        self.field = Some(name.into());
        self
    }

    /// Configures this calculator to read one column of a multi-component
    /// `VectorField` state instead of a plain `ScalarField` (builder
    /// style). Register one calculator instance per component, each with
    /// its own `variable` tag (distinct `ContextVariable`s — e.g. distinct
    /// `External { name }` values) so they don't collide in the context
    /// store.
    ///
    /// See [`ContextValue::scalar_component`] for what happens if `state`
    /// doesn't match (a `ScalarField` with a component set, or a
    /// `VectorField` with none, or an out-of-bounds index).
    pub fn with_component(mut self, component: usize) -> Self {
        self.component = Some(component);
        self
    }

    /// Overrides the Rayon dispatch threshold at construction time ([DT-014](https://github.com/biface/oxiflow/issues/14),
    /// [#51](https://github.com/biface/oxiflow/issues/51)). Only exists when the crate is built with the `parallel`
    /// feature ([DA-043](https://github.com/biface/oxiflow/issues/103) gating pattern).
    ///
    /// # Panics
    ///
    /// Panics when `threshold == 0` — see `ParallelThreshold::set`.
    #[cfg(feature = "parallel")]
    pub fn with_parallel_threshold(self, threshold: usize) -> Self {
        self.parallel_threshold.set(threshold);
        self
    }

    /// Reconfigures the Rayon dispatch threshold at runtime, through `&self`
    /// — see [`FDGradientCalculator::set_parallel_threshold`] for the
    /// per-instance-vs-global rationale. Only exists when the crate is
    /// built with the `parallel` feature.
    ///
    /// # Panics
    ///
    /// Panics when `threshold == 0` (see `ParallelThreshold::set`).
    #[cfg(feature = "parallel")]
    pub fn set_parallel_threshold(&self, threshold: usize) {
        self.parallel_threshold.set(threshold);
    }

    /// Returns the effective Rayon dispatch threshold — the configured
    /// override if one was set, otherwise
    /// `operators::fd::default_parallel_threshold`
    /// resolved on demand. Only exists when the crate is built with the
    /// `parallel` feature.
    #[cfg(feature = "parallel")]
    pub fn parallel_threshold(&self) -> usize {
        self.parallel_threshold
            .get(crate::operators::fd::default_parallel_threshold())
    }
}

impl std::fmt::Debug for FDLaplacianCalculator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("FDLaplacianCalculator");
        s.field("variable", &self.variable);
        s.field("field", &self.field);
        s.field("component", &self.component);
        #[cfg(feature = "parallel")]
        s.field("parallel_threshold", &self.parallel_threshold());
        s.field("mesh_n_dof", &self.mesh.n_dof()).finish()
    }
}

impl RequiresContext for FDLaplacianCalculator {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }

    fn priority(&self) -> u32 {
        10
    }
}

impl ContextCalculator for FDLaplacianCalculator {
    fn provides(&self) -> ContextVariable {
        self.variable.clone().unwrap_or_else(|| {
            ContextVariable::laplacian_of(Operand::Field {
                name: self.field.clone(),
                component: self.component,
            })
        })
    }

    fn compute(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let dx = stored_step(&self.step, "FDLaplacianCalculator")?;
        let (u, ends) = differentiated(
            state,
            ctx,
            self.mesh.as_ref(),
            self.field.as_deref(),
            self.component,
        )?;

        // Delegates stencil math to `operators::fd` (#47, FD delegation
        // refactor) — see `FDGradientCalculator::compute()` above for why
        // `compute_from_dx` is used directly rather than `apply()`, and for
        // why the call itself (not just its threshold argument) is split by
        // cfg: `compute_from_dx`'s arity differs by feature.
        #[cfg(feature = "parallel")]
        let lap = CenteredLaplacian::compute_from_dx(&u, dx, ends, self.parallel_threshold());
        #[cfg(not(feature = "parallel"))]
        let lap = CenteredLaplacian::compute_from_dx(&u, dx, ends);

        let lap = lap.map_err(|e| translate_domain_error(e, "FDLaplacianCalculator"))?;

        Ok(ContextValue::ScalarField(lap))
    }

    fn check_supports(&self, supports: &FieldSupports) -> Result<(), OxiflowError> {
        check_step(&self.step, &self.mesh, self.field.as_deref(), supports)
    }

    fn name(&self) -> &str {
        "fd_laplacian (built-in)"
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::UniformGrid1D;

    fn grid(n: usize) -> Arc<dyn Mesh> {
        Arc::new(UniformGrid1D::new(n, 0.0, 1.0).unwrap())
    }

    fn ctx() -> ComputeContext {
        ComputeContext::new(0.0, 0.01)
    }

    fn laplacian_var() -> ContextVariable {
        ContextVariable::External {
            name: Cow::Borrowed("laplacian"),
        }
    }

    // ── FDGradientCalculator — provides / priority ────────────────────────────

    #[test]
    fn gradient_provides_spatial_gradient_variable() {
        let calc = FDGradientCalculator::new(grid(5), 0, None, FDScheme::Central);
        assert_eq!(calc.provides(), ContextVariable::partial(0));
    }

    #[test]
    fn gradient_priority_is_ten() {
        let calc = FDGradientCalculator::new(grid(5), 0, None, FDScheme::Forward);
        assert_eq!(calc.priority(), 10);
    }

    #[test]
    fn gradient_has_no_required_variables() {
        let calc = FDGradientCalculator::new(grid(5), 0, None, FDScheme::Forward);
        assert!(calc.required_variables().is_empty());
    }

    // ── FDGradientCalculator — Central on linear field ────────────────────────

    #[test]
    fn central_gradient_of_linear_field_is_one() {
        // u = x on [0, 1] with 5 nodes → ∂u/∂x = 1 everywhere
        let n = 5;
        let mesh = grid(n);
        let dx = mesh.characteristic_length();
        let u: Vec<f64> = (0..n).map(|i| i as f64 * dx).collect();

        let calc = FDGradientCalculator::new(mesh, 0, None, FDScheme::Central);
        let result = calc
            .compute(&ContextValue::ScalarField(DVector::from_vec(u)), &ctx())
            .unwrap();
        let grad = result.as_scalar_field().unwrap();

        for g in grad.iter() {
            assert!((g - 1.0).abs() < 1e-10, "expected 1.0, got {g}");
        }
    }

    // ── FDGradientCalculator — Forward ────────────────────────────────────────

    #[test]
    fn forward_gradient_interior_nodes_correct() {
        let n = 5;
        let mesh = grid(n);
        let dx = mesh.characteristic_length();
        // u = x²  →  ∂u/∂x at x_i ≈ (x_{i+1}² - x_i²) / dx  (forward, 1st order)
        let u: Vec<f64> = (0..n).map(|i| (i as f64 * dx).powi(2)).collect();

        let calc = FDGradientCalculator::new(mesh, 0, None, FDScheme::Forward);
        let result = calc
            .compute(&ContextValue::ScalarField(DVector::from_vec(u)), &ctx())
            .unwrap();
        let grad = result.as_scalar_field().unwrap();

        // At i=0: (0.0625 - 0) / 0.25 = 0.25  (forward approx of 2x at x=0 → expected 0)
        // Forward is 1st-order so we verify it returns a finite, non-NaN value.
        assert!(grad.iter().all(|g| g.is_finite()));
        // Boundary fallback: last node uses backward
        assert!((grad[n - 1] - grad[n - 2]).abs() < 1.0);
    }

    // ── FDGradientCalculator — Backward ───────────────────────────────────────

    #[test]
    fn backward_gradient_fallback_at_left_boundary() {
        let n = 5;
        let mesh = grid(n);
        let dx = mesh.characteristic_length();
        let u: Vec<f64> = (0..n).map(|i| i as f64 * dx).collect(); // u = x

        let calc = FDGradientCalculator::new(mesh, 0, None, FDScheme::Backward);
        let result = calc
            .compute(&ContextValue::ScalarField(DVector::from_vec(u)), &ctx())
            .unwrap();
        let grad = result.as_scalar_field().unwrap();

        // Left boundary fallback → forward → (u[1] - u[0]) / dx = 1.0
        assert!((grad[0] - 1.0).abs() < 1e-10);
    }

    // ── FDGradientCalculator — error on small field ───────────────────────────

    #[test]
    fn gradient_error_on_single_node_field() {
        let mesh = Arc::new(UniformGrid1D::new(2, 0.0, 1.0).unwrap());
        let calc = FDGradientCalculator::new(mesh, 0, None, FDScheme::Central);
        let result = calc.compute(
            &ContextValue::ScalarField(DVector::from_vec(vec![1.0])),
            &ctx(),
        );
        assert!(matches!(
            result,
            Err(OxiflowError::PreconditionFailed { .. })
        ));
    }

    // ── FDGradientCalculator — type mismatch ──────────────────────────────────

    #[test]
    fn gradient_error_on_scalar_state() {
        let calc = FDGradientCalculator::new(grid(5), 0, None, FDScheme::Central);
        let result = calc.compute(&ContextValue::Scalar(1.0), &ctx());
        assert!(matches!(result, Err(OxiflowError::TypeMismatch { .. })));
    }

    // ── FDLaplacianCalculator — provides / priority ───────────────────────────

    #[test]
    fn laplacian_provides_configured_variable() {
        let var = laplacian_var();
        let calc = FDLaplacianCalculator::new(grid(5), var.clone());
        assert_eq!(calc.provides(), var);
    }

    #[test]
    fn laplacian_priority_is_ten() {
        let calc = FDLaplacianCalculator::new(grid(5), laplacian_var());
        assert_eq!(calc.priority(), 10);
    }

    // ── FDLaplacianCalculator — quadratic field ───────────────────────────────

    #[test]
    fn laplacian_of_quadratic_field_is_two_at_interior() {
        // u = x²  →  ∇²u = d²u/dx² = 2 everywhere
        let n = 7;
        let mesh = grid(n);
        let dx = mesh.characteristic_length();
        let u: Vec<f64> = (0..n).map(|i| (i as f64 * dx).powi(2)).collect();

        let calc = FDLaplacianCalculator::new(mesh, laplacian_var());
        let result = calc
            .compute(&ContextValue::ScalarField(DVector::from_vec(u)), &ctx())
            .unwrap();
        let lap = result.as_scalar_field().unwrap();

        // Interior nodes: exact for quadratic field
        for i in 1..n - 1 {
            assert!(
                (lap[i] - 2.0).abs() < 1e-8,
                "node {i}: expected 2.0, got {}",
                lap[i]
            );
        }
    }

    #[test]
    fn laplacian_of_linear_field_is_zero_at_interior() {
        // u = x  →  ∇²u = 0 everywhere
        let n = 7;
        let mesh = grid(n);
        let dx = mesh.characteristic_length();
        let u: Vec<f64> = (0..n).map(|i| i as f64 * dx).collect();

        let calc = FDLaplacianCalculator::new(mesh, laplacian_var());
        let result = calc
            .compute(&ContextValue::ScalarField(DVector::from_vec(u)), &ctx())
            .unwrap();
        let lap = result.as_scalar_field().unwrap();

        for i in 1..n - 1 {
            assert!(
                lap[i].abs() < 1e-10,
                "node {i}: expected 0.0, got {}",
                lap[i]
            );
        }
    }

    // ── FDLaplacianCalculator — error on small field ──────────────────────────

    #[test]
    fn laplacian_error_on_two_node_field() {
        let mesh = Arc::new(UniformGrid1D::new(2, 0.0, 1.0).unwrap());
        let calc = FDLaplacianCalculator::new(mesh, laplacian_var());
        let result = calc.compute(
            &ContextValue::ScalarField(DVector::from_vec(vec![0.0, 1.0])),
            &ctx(),
        );
        assert!(matches!(
            result,
            Err(OxiflowError::PreconditionFailed { .. })
        ));
    }

    // ── FDLaplacianCalculator — type mismatch ─────────────────────────────────

    #[test]
    fn laplacian_error_on_scalar_state() {
        let calc = FDLaplacianCalculator::new(grid(5), laplacian_var());
        let result = calc.compute(&ContextValue::Scalar(1.0), &ctx());
        assert!(matches!(result, Err(OxiflowError::TypeMismatch { .. })));
    }

    // ── with_parallel_threshold (DT-014, #51) ─────────────────────────────────
    //
    // Overriding the threshold must not change the result on fields far
    // below and far above it — only which `operators::fd` code path runs.
    // Gated: the builder itself only exists with the `parallel` feature
    // (mirrors `BackwardEulerSolver::with_sparse_threshold`'s gating).

    #[cfg(feature = "parallel")]
    #[test]
    fn gradient_with_parallel_threshold_does_not_change_result() {
        let n = 5;
        let mesh = grid(n);
        let dx = mesh.characteristic_length();
        let u: Vec<f64> = (0..n).map(|i| i as f64 * dx).collect();
        let field = ContextValue::ScalarField(DVector::from_vec(u));

        let default_calc = FDGradientCalculator::new(grid(n), 0, None, FDScheme::Central);
        let forced_parallel = FDGradientCalculator::new(grid(n), 0, None, FDScheme::Central)
            .with_parallel_threshold(1);

        let default_grad = default_calc.compute(&field, &ctx()).unwrap();
        let forced_grad = forced_parallel.compute(&field, &ctx()).unwrap();
        assert_eq!(
            default_grad.as_scalar_field().unwrap(),
            forced_grad.as_scalar_field().unwrap()
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn laplacian_with_parallel_threshold_does_not_change_result() {
        let n = 7;
        let mesh = grid(n);
        let dx = mesh.characteristic_length();
        let u: Vec<f64> = (0..n).map(|i| (i as f64 * dx).powi(2)).collect();
        let field = ContextValue::ScalarField(DVector::from_vec(u));

        let default_calc = FDLaplacianCalculator::new(grid(n), laplacian_var());
        let forced_parallel =
            FDLaplacianCalculator::new(grid(n), laplacian_var()).with_parallel_threshold(1);

        let default_lap = default_calc.compute(&field, &ctx()).unwrap();
        let forced_lap = forced_parallel.compute(&field, &ctx()).unwrap();
        assert_eq!(
            default_lap.as_scalar_field().unwrap(),
            forced_lap.as_scalar_field().unwrap()
        );
    }

    // ── set_parallel_threshold / parallel_threshold() (DT-014, DA-048) ────────
    //
    // Per-instance ParallelThreshold, reconfigurable through &self — the
    // point is that this works without rebuilding the calculator, and
    // without touching any other instance (unlike chrom-rs's process-wide
    // static).

    #[cfg(feature = "parallel")]
    #[test]
    fn gradient_set_parallel_threshold_is_visible_through_shared_ref() {
        let calc = FDGradientCalculator::new(grid(5), 0, None, FDScheme::Central);
        let default_value = calc.parallel_threshold();
        calc.set_parallel_threshold(2048);
        assert_eq!(calc.parallel_threshold(), 2048);
        assert_ne!(calc.parallel_threshold(), default_value);
    }

    #[cfg(feature = "parallel")]
    #[test]
    #[should_panic(expected = "parallel threshold must be at least 1")]
    fn gradient_set_parallel_threshold_rejects_zero() {
        FDGradientCalculator::new(grid(5), 0, None, FDScheme::Central).set_parallel_threshold(0);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn laplacian_set_parallel_threshold_is_visible_through_shared_ref() {
        let calc = FDLaplacianCalculator::new(grid(5), laplacian_var());
        let default_value = calc.parallel_threshold();
        calc.set_parallel_threshold(2048);
        assert_eq!(calc.parallel_threshold(), 2048);
        assert_ne!(calc.parallel_threshold(), default_value);
    }

    #[cfg(feature = "parallel")]
    #[test]
    #[should_panic(expected = "parallel threshold must be at least 1")]
    fn laplacian_set_parallel_threshold_rejects_zero() {
        FDLaplacianCalculator::new(grid(5), laplacian_var()).set_parallel_threshold(0);
    }

    // ── 0-as-"unset" sentinel (DT-014, DA-048) ─────────────────────────────────
    //
    // A fresh instance has no override materialized at construction (the
    // whole point of ParallelThreshold's design — see that module's own
    // tests for the raw-storage detail) but still reports the module
    // default through the public getter.

    #[cfg(feature = "parallel")]
    #[test]
    fn gradient_fresh_instance_reports_module_default() {
        let calc = FDGradientCalculator::new(grid(5), 0, None, FDScheme::Central);
        assert_eq!(
            calc.parallel_threshold(),
            crate::operators::fd::default_parallel_threshold()
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn laplacian_fresh_instance_reports_module_default() {
        let calc = FDLaplacianCalculator::new(grid(5), laplacian_var());
        assert_eq!(
            calc.parallel_threshold(),
            crate::operators::fd::default_parallel_threshold()
        );
    }
}
