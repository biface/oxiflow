//! # Module `operators::fd`
//!
//! Finite-difference [`DiscreteOperator`] implementations for
//! [`UniformGrid1D`] — `UpwindGradient` (1st order, advection-dominant),
//! `CenteredGradient` (2nd order, diffusion-dominant), `CenteredLaplacian`
//! (2nd order) ([#47](https://github.com/biface/oxiflow/issues/47), [DA-012](https://github.com/biface/oxiflow/issues/12)).
//!
//! ## `Direction` rather than two separate structs
//!
//! `Forward` and `Backward` differences share the exact same boundary
//! fallback (each is the other's substitute at the far boundary), so a
//! single `UpwindGradient` parameterized by [`Direction`] avoids duplicating
//! that fallback logic in two otherwise-identical structs — validated in
//! this sprint's design review before implementation.
//!
//! ## `*_from_dx` associated functions — why the stencil math is mesh-free
//!
//! [`crate::context::calculators::spatial::FDGradientCalculator`] and
//! `FDLaplacianCalculator` (the FD delegation refactor landing alongside
//! `#47`) hold `Arc<dyn Mesh>` (INV-1, object-safe interface) — not a
//! concrete mesh type. [`DiscreteOperator::apply`] requires `&Self::MeshType`
//! (a concrete type, [DA-012](https://github.com/biface/oxiflow/issues/12)), which a `dyn Mesh` cannot produce without
//! downcasting. The only mesh datum any FD stencil actually needs is the
//! single scalar `dx = mesh.characteristic_length()` — already part of the
//! object-safe `Mesh` trait. The stencil math is therefore factored into
//! `pub(crate)` `compute_from_dx(..., dx: f64, ...)` functions, called from
//! both `apply()` (concrete mesh, e.g. a future generic pipeline consumer)
//! and directly from the calculators (`Arc<dyn Mesh>` path) — one
//! implementation of the math either way, no change needed to the `Mesh`
//! trait itself, no breaking change to the calculators' existing
//! `Arc<dyn Mesh>`-based public API.
//!
//! [`UniformGrid1D`]: crate::mesh::structured::UniformGrid1D
//!
//! ## Rayon dispatch (`parallel` feature, [DT-014](https://github.com/biface/oxiflow/issues/14), [#51](https://github.com/biface/oxiflow/issues/51))
//!
//! Each `compute_from_dx` takes an explicit `parallel_threshold: usize`. Past
//! that node count, the stencil runs over the field through Rayon instead of
//! a sequential loop; below it, the
//! sequential path always runs, `parallel` feature or not. The
//! threshold is a parameter rather than a field on these operator structs —
//! the actual value is owned by the calculators that call this function
//! directly (see [`crate::context::calculators::spatial::FDGradientCalculator`]
//! and `FDLaplacianCalculator`'s `parallel_threshold` field), mirroring how
//! `SparseLinearSolver`'s threshold ([DA-043](https://github.com/biface/oxiflow/issues/103)) lives on the caller rather
//! than the callee. [`DiscreteOperator::apply`] has no such caller to draw a
//! value from, so it uses `default_parallel_threshold`, an indicative
//! value of 49_999: sequential cost of a single stencil evaluation
//! here (2-3 flops) is ~1 ns/node, the same order of magnitude as typical
//! Rayon dispatch overhead well below that count. This does not transfer
//! from `chrom-rs`'s threshold of 999, which was calibrated for a much
//! heavier per-node cost (e.g. an isotherm evaluation) — only the
//! operation-volume semantics carries over, not the number itself.
//!
//! There is no single right threshold. The crossover depends on the model
//! and its per-node cost, the problem size, how models and calculators are
//! chained within a time step, and the machine (core count, memory
//! bandwidth, thermal state) -- see [DA-048](https://github.com/biface/oxiflow/issues/140) and [#140](https://github.com/biface/oxiflow/issues/140). The default is a
//! starting point; the benchmarks under `benches/` are there to build the
//! charts that replace it for a given use.
//!
//! A stencil loop is limited by memory bandwidth more than by arithmetic,
//! so its own crossover lies far above the default: in the reference run
//! for v0.10.0 ([#214](https://github.com/biface/oxiflow/issues/214)), the Laplacian ran 1.7x slower in parallel at
//! 100,000 nodes, broke even around 10⁷ and gained under 5 % at 3·10⁷.
//! How to read a crossover is explained in the documentation of
//! `solver::parallel` (`parallel` feature); the abaques of every dispatch
//! site are on the wiki: [Dispatch abaques](https://github.com/biface/oxiflow/wiki/Dispatch-abaques).

use nalgebra::DVector;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::boundary::BoundaryData;
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::mesh::structured::UniformGrid1D;
use crate::mesh::{BoundaryNode, BoundaryRegion, FaceSide, Mesh};
use crate::operators::DiscreteOperator;

/// Default Rayon dispatch threshold for the `compute_from_dx` functions in
/// this module ([DT-014](https://github.com/biface/oxiflow/issues/14), [#51](https://github.com/biface/oxiflow/issues/51)) — an indicative value, see the module
/// documentation for its reasoning and limits. Used by [`DiscreteOperator::apply`], which has
/// no per-calculator config to draw a threshold from; calculators
/// (`FDGradientCalculator`/`FDLaplacianCalculator`) use this as their own
/// field default but may override it via `with_parallel_threshold`, and so do
/// the flux schemes of `fv`, `limiters`, `weno` and `adaptive`. Gated
/// like everything else here: every call site already only exists under
/// `parallel`, so an unconditional definition would sit unused (and warn)
/// in a default build.
#[cfg(feature = "parallel")]
pub(crate) fn default_parallel_threshold() -> usize {
    49_999
}

// ── GridEnds ──────────────────────────────────────────────────────────────────

/// What the stencils read beyond the first and the last node of a 1D grid
/// ([DA-075](https://github.com/biface/oxiflow/issues/234)).
///
/// `None` at an end whose condition states neither a flux nor a value
/// outside: the stencils are one-sided there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum GridEnds {
    /// Two ends, each with what its boundary condition imposes.
    Open {
        lower: Option<Beyond>,
        upper: Option<Beyond>,
    },
    /// None: the first node follows the last one.
    Periodic,
}

/// What a boundary condition imposes beyond an end node that it does not
/// hold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Beyond {
    /// The outward derivative `g`, $\partial u/\partial n$. The stencils read
    /// the node that is missing outside at distance `dx`, `u[1] + 2·dx·g` at
    /// the lower end. The Laplacian of the end node is then the balance of
    /// its half cell, `2·(u[1] − u[0])/dx² + 2·g/dx`: second order, and no
    /// quantity is gained or lost at the boundary.
    Slope(f64),
    /// The value at that missing node, given by a condition that overrides
    /// [`BoundaryCondition::ghost_value`](crate::boundary::BoundaryCondition::ghost_value):
    /// the state of the fluid that enters. The end node is then a node like
    /// the others.
    Value(f64),
}

impl GridEnds {
    /// Those of `mesh` without any condition.
    pub(crate) fn of(mesh: &dyn Mesh) -> Self {
        match mesh.period(0) {
            Some(_) => Self::Periodic,
            None => Self::Open {
                lower: None,
                upper: None,
            },
        }
    }

    /// The one-sided differences that reach outside: the backward one at the
    /// first node and the forward one at the last. The other one-sided
    /// difference stands in for them at a free end.
    fn one_sided(&self, u: &[f64], dx: f64) -> (f64, f64) {
        let n = u.len();
        match *self {
            Self::Open { lower, upper } => (
                match lower {
                    None => (u[1] - u[0]) / dx,
                    Some(Beyond::Slope(g)) => (u[0] - u[1]) / dx - 2.0 * g,
                    Some(Beyond::Value(v)) => (u[0] - v) / dx,
                },
                match upper {
                    None => (u[n - 1] - u[n - 2]) / dx,
                    Some(Beyond::Slope(g)) => (u[n - 2] - u[n - 1]) / dx + 2.0 * g,
                    Some(Beyond::Value(v)) => (v - u[n - 1]) / dx,
                },
            ),
            Self::Periodic => {
                let closing = (u[0] - u[n - 1]) / dx;
                (closing, closing)
            }
        }
    }

    /// The centered gradient at the two end nodes: the imposed derivative
    /// along the axis, the centered difference with the value outside, or a
    /// 1st-order one-sided difference.
    fn centered(&self, u: &[f64], dx: f64) -> (f64, f64) {
        let n = u.len();
        match *self {
            Self::Open { lower, upper } => (
                match lower {
                    None => (u[1] - u[0]) / dx,
                    Some(Beyond::Slope(g)) => -g,
                    Some(Beyond::Value(v)) => (u[1] - v) / (2.0 * dx),
                },
                match upper {
                    None => (u[n - 1] - u[n - 2]) / dx,
                    Some(Beyond::Slope(g)) => g,
                    Some(Beyond::Value(v)) => (v - u[n - 2]) / (2.0 * dx),
                },
            ),
            Self::Periodic => (
                (u[1] - u[n - 1]) / (2.0 * dx),
                (u[0] - u[n - 2]) / (2.0 * dx),
            ),
        }
    }

    /// The Laplacian at the two end nodes: balance of the half cell with an
    /// imposed derivative, centered stencil with the value outside, one-sided
    /// stencil on three nodes otherwise.
    fn laplacian(&self, u: &[f64], dx: f64) -> (f64, f64) {
        let (n, dx2) = (u.len(), dx * dx);
        match *self {
            Self::Open { lower, upper } => (
                match lower {
                    Some(Beyond::Slope(g)) => 2.0 * (u[1] - u[0]) / dx2 + 2.0 * g / dx,
                    Some(Beyond::Value(v)) => (v - 2.0 * u[0] + u[1]) / dx2,
                    None => (u[0] - 2.0 * u[1] + u[2]) / dx2,
                },
                match upper {
                    Some(Beyond::Slope(g)) => 2.0 * (u[n - 2] - u[n - 1]) / dx2 + 2.0 * g / dx,
                    Some(Beyond::Value(v)) => (u[n - 2] - 2.0 * u[n - 1] + v) / dx2,
                    None => (u[n - 3] - 2.0 * u[n - 2] + u[n - 1]) / dx2,
                },
            ),
            Self::Periodic => (
                (u[n - 1] - 2.0 * u[0] + u[1]) / dx2,
                (u[n - 2] - 2.0 * u[n - 1] + u[0]) / dx2,
            ),
        }
    }

    /// Those of `mesh`, with what the conditions of `ctx` impose on `u`,
    /// component `component` of the field `field`; `None` designates the
    /// only field of the domain.
    ///
    /// The value a condition gives outside comes first, as for the schemes
    /// with ghost cells, then the derivative that follows from its data. A
    /// condition that holds its node imposes nothing here, nor does one that
    /// only states a value: the grid does not say where it is. A context without conditions, outside the engine, has none
    /// either.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` for a Robin condition without its
    /// gradient term; those of
    /// [`BoundaryCondition::data`](crate::boundary::BoundaryCondition::data).
    pub(crate) fn with_conditions(
        mesh: &dyn Mesh,
        field: Option<&str>,
        component: usize,
        u: &[f64],
        ctx: &ComputeContext,
    ) -> Result<Self, OxiflowError> {
        let free = Self::of(mesh);
        let (Self::Open { .. }, Ok(conditions)) = (free, ctx.boundary_conditions()) else {
            return Ok(free);
        };
        let last = u.len().saturating_sub(1);
        let at = |side, end: usize, inner: usize| -> Result<Option<Beyond>, OxiflowError> {
            let region = BoundaryRegion::Face { axis: 0, side };
            let (Some(sited), Some(&u_end)) =
                (conditions.find(&region, field, component), u.get(end))
            else {
                return Ok(None);
            };
            if !sited.constrained_nodes().is_empty() {
                return Ok(None);
            }
            let node = BoundaryNode::new(end, inner, mesh.characteristic_length());
            let sign = sited.sign();
            if let Some(value) = sited.condition().ghost_value(1, sign * u_end, &node, ctx) {
                sited.mark_read(component);
                return Ok(Some(Beyond::Value(sign * value)));
            }
            let data = match sited.data(ctx)? {
                Some(data @ (BoundaryData::Flux(_) | BoundaryData::Robin { .. })) => data,
                _ => return Ok(None),
            };
            sited.mark_read(component);
            let slope = data.outward_derivative(u_end).map(Beyond::Slope);
            slope
                .map(Some)
                .ok_or_else(|| OxiflowError::PreconditionFailed {
                    context: "finite-difference operator",
                    message: format!(
                        "{data:?} on {region} sets no derivative; a condition on the value \
                         alone is a Dirichlet condition"
                    ),
                })
        };
        Ok(Self::Open {
            lower: at(FaceSide::Lower, 0, 1)?,
            upper: at(FaceSide::Upper, last, last.saturating_sub(1))?,
        })
    }
}

// ── Stencil loops ─────────────────────────────────────────────────────────────

/// The field made of `lower`, of `stencil` applied to each window of `width`
/// consecutive nodes of `u`, then of `upper`: the ends that a window does not
/// reach.
///
/// The values are appended to the allocation, which is not filled with zeros
/// first. That fill is one more pass over the whole field, of a cost comparable
/// to the stencil's, and sequential even when the stencil is dispatched.
fn map_windows(
    u: &[f64],
    width: usize,
    (lower, upper): (Option<f64>, Option<f64>),
    stencil: impl Fn(&[f64]) -> f64,
) -> DVector<f64> {
    let mut values = Vec::with_capacity(u.len());
    values.extend(lower);
    values.extend(u.windows(width).map(stencil));
    values.extend(upper);
    DVector::from_vec(values)
}

/// [`map_windows`] through Rayon: same values, bit for bit.
#[cfg(feature = "parallel")]
fn par_map_windows(
    u: &[f64],
    width: usize,
    (lower, upper): (Option<f64>, Option<f64>),
    stencil: impl Fn(&[f64]) -> f64 + Sync + Send,
) -> DVector<f64> {
    let values: Vec<f64> = lower
        .into_par_iter()
        .chain(u.par_windows(width).map(stencil))
        .chain(upper)
        .collect();
    DVector::from_vec(values)
}

// ── Direction ───────────────────────────────────────────────────────────────

/// Direction of a 1st-order upwind (decentered) stencil.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// `(u[i+1] − u[i]) / dx`; at the last node, wraps around on a periodic
    /// grid and falls back to `Backward` otherwise.
    Forward,
    /// `(u[i] − u[i−1]) / dx`; at the first node, wraps around on a periodic
    /// grid and falls back to `Forward` otherwise.
    Backward,
}

// ── UpwindGradient ────────────────────────────────────────────────────────────

/// 1st-order upwind (decentered) gradient — advection-dominant schemes.
///
/// See the module documentation for why a single type parameterized by
/// [`Direction`] replaces two separate `Forward`/`Backward` structs.
#[derive(Debug, Clone, Copy)]
pub struct UpwindGradient {
    direction: Direction,
}

impl UpwindGradient {
    /// Creates an upwind gradient operator biased in `direction`.
    pub fn new(direction: Direction) -> Self {
        Self { direction }
    }

    /// Stencil math on a raw field and scalar `dx` — see the module
    /// documentation for why this bypasses `Self::MeshType`, and for the
    /// `parallel_threshold` dispatch ([DT-014](https://github.com/biface/oxiflow/issues/14), [#51](https://github.com/biface/oxiflow/issues/51)).
    ///
    /// Two versions exist, split by `#[cfg(feature = "parallel")]` rather
    /// than one version that takes and ignores the threshold: a discarded
    /// parameter still gets computed and passed at every call site for no
    /// effect, which is confusing to read and contradicts the "genuinely
    /// unrepresentable without the feature" posture already taken for the
    /// calculators' own field (see `context::calculators::spatial`).
    #[cfg(feature = "parallel")]
    pub(crate) fn compute_from_dx(
        u: &[f64],
        dx: f64,
        ends: GridEnds,
        direction: Direction,
        parallel_threshold: usize,
    ) -> Result<DVector<f64>, OxiflowError> {
        let n = u.len();
        if n < 2 {
            return Err(OxiflowError::InvalidDomain(format!(
                "UpwindGradient requires at least 2 nodes, got {n}"
            )));
        }

        let (first, last) = ends.one_sided(u, dx);
        let ends = match direction {
            Direction::Forward => (None, Some(last)),
            Direction::Backward => (Some(first), None),
        };
        let stencil = |w: &[f64]| (w[1] - w[0]) / dx;

        if n >= parallel_threshold {
            return Ok(par_map_windows(u, 2, ends, stencil));
        }
        Ok(map_windows(u, 2, ends, stencil))
    }

    /// Sequential-only counterpart of the function above, compiled when the
    /// `parallel` feature is off — no threshold parameter, because there is
    /// nothing to threshold against without Rayon in the dependency tree.
    #[cfg(not(feature = "parallel"))]
    pub(crate) fn compute_from_dx(
        u: &[f64],
        dx: f64,
        ends: GridEnds,
        direction: Direction,
    ) -> Result<DVector<f64>, OxiflowError> {
        let n = u.len();
        if n < 2 {
            return Err(OxiflowError::InvalidDomain(format!(
                "UpwindGradient requires at least 2 nodes, got {n}"
            )));
        }

        let (first, last) = ends.one_sided(u, dx);
        let ends = match direction {
            Direction::Forward => (None, Some(last)),
            Direction::Backward => (Some(first), None),
        };
        let stencil = |w: &[f64]| (w[1] - w[0]) / dx;
        Ok(map_windows(u, 2, ends, stencil))
    }
}

impl DiscreteOperator for UpwindGradient {
    type MeshType = UniformGrid1D;

    fn apply(
        &self,
        field: &ContextValue,
        mesh: &Self::MeshType,
    ) -> Result<ContextValue, OxiflowError> {
        let u = field.as_scalar_field()?.as_slice();
        let dx = mesh.characteristic_length();
        #[cfg(feature = "parallel")]
        let grad = Self::compute_from_dx(
            u,
            dx,
            GridEnds::of(mesh),
            self.direction,
            default_parallel_threshold(),
        )?;
        #[cfg(not(feature = "parallel"))]
        let grad = Self::compute_from_dx(u, dx, GridEnds::of(mesh), self.direction)?;
        Ok(ContextValue::ScalarField(grad))
    }
}

// ── CenteredGradient ──────────────────────────────────────────────────────────

/// 2nd-order centered gradient — diffusion-dominant schemes.
///
/// On a periodic grid, the stencil wraps around. Otherwise, boundary nodes
/// fall back to a 1st-order one-sided stencil (same posture
/// as `FDScheme::Central` prior to this refactor).
#[derive(Debug, Clone, Copy, Default)]
pub struct CenteredGradient;

impl CenteredGradient {
    /// Creates a centered gradient operator.
    pub fn new() -> Self {
        Self
    }

    /// Stencil math on a raw field and scalar `dx` — see the module
    /// documentation for why this bypasses `Self::MeshType`, and for why
    /// `parallel_threshold` ([DT-014](https://github.com/biface/oxiflow/issues/14), [#51](https://github.com/biface/oxiflow/issues/51)) is split across two cfg-gated
    /// versions rather than a single one that sometimes ignores it.
    #[cfg(feature = "parallel")]
    pub(crate) fn compute_from_dx(
        u: &[f64],
        dx: f64,
        ends: GridEnds,
        parallel_threshold: usize,
    ) -> Result<DVector<f64>, OxiflowError> {
        let n = u.len();
        if n < 2 {
            return Err(OxiflowError::InvalidDomain(format!(
                "CenteredGradient requires at least 2 nodes, got {n}"
            )));
        }

        let ends = ends.centered(u, dx);
        let ends = (Some(ends.0), Some(ends.1));
        let stencil = |w: &[f64]| (w[2] - w[0]) / (2.0 * dx);

        if n >= parallel_threshold {
            return Ok(par_map_windows(u, 3, ends, stencil));
        }
        Ok(map_windows(u, 3, ends, stencil))
    }

    /// Sequential-only counterpart, compiled when the `parallel` feature is
    /// off — see [`UpwindGradient::compute_from_dx`]'s equivalent split.
    #[cfg(not(feature = "parallel"))]
    pub(crate) fn compute_from_dx(
        u: &[f64],
        dx: f64,
        ends: GridEnds,
    ) -> Result<DVector<f64>, OxiflowError> {
        let n = u.len();
        if n < 2 {
            return Err(OxiflowError::InvalidDomain(format!(
                "CenteredGradient requires at least 2 nodes, got {n}"
            )));
        }

        let ends = ends.centered(u, dx);
        let ends = (Some(ends.0), Some(ends.1));
        let stencil = |w: &[f64]| (w[2] - w[0]) / (2.0 * dx);
        Ok(map_windows(u, 3, ends, stencil))
    }
}

impl DiscreteOperator for CenteredGradient {
    type MeshType = UniformGrid1D;

    fn apply(
        &self,
        field: &ContextValue,
        mesh: &Self::MeshType,
    ) -> Result<ContextValue, OxiflowError> {
        let u = field.as_scalar_field()?.as_slice();
        let dx = mesh.characteristic_length();
        #[cfg(feature = "parallel")]
        let grad = Self::compute_from_dx(u, dx, GridEnds::of(mesh), default_parallel_threshold())?;
        #[cfg(not(feature = "parallel"))]
        let grad = Self::compute_from_dx(u, dx, GridEnds::of(mesh))?;
        Ok(ContextValue::ScalarField(grad))
    }
}

// ── CenteredLaplacian ─────────────────────────────────────────────────────────

/// 2nd-order centered Laplacian `∇²u = d²u/dx²`.
///
/// On a periodic grid, the stencil wraps around. Otherwise, boundary nodes
/// use a 1st-order one-sided 3-point stencil (same posture as
/// `FDLaplacianCalculator` prior to this refactor).
#[derive(Debug, Clone, Copy, Default)]
pub struct CenteredLaplacian;

impl CenteredLaplacian {
    /// Creates a centered Laplacian operator.
    pub fn new() -> Self {
        Self
    }

    /// Stencil math on a raw field and scalar `dx` — see the module
    /// documentation for why this bypasses `Self::MeshType`, and for why
    /// `parallel_threshold` ([DT-014](https://github.com/biface/oxiflow/issues/14), [#51](https://github.com/biface/oxiflow/issues/51)) is split across two cfg-gated
    /// versions rather than a single one that sometimes ignores it.
    ///
    /// Only the interior loop is dispatched through Rayon: the two boundary
    /// nodes are O(1) work each and not worth the dispatch overhead at any
    /// threshold this module would ever pick.
    #[cfg(feature = "parallel")]
    pub(crate) fn compute_from_dx(
        u: &[f64],
        dx: f64,
        ends: GridEnds,
        parallel_threshold: usize,
    ) -> Result<DVector<f64>, OxiflowError> {
        let n = u.len();
        if n < 3 {
            return Err(OxiflowError::InvalidDomain(format!(
                "CenteredLaplacian requires at least 3 nodes, got {n}"
            )));
        }

        let dx2 = dx * dx;
        let mut lap = DVector::zeros(n);

        (lap[0], lap[n - 1]) = ends.laplacian(u, dx);

        let interior_stencil = |i: usize| -> f64 { (u[i - 1] - 2.0 * u[i] + u[i + 1]) / dx2 };

        if n >= parallel_threshold {
            // Writes directly into lap's interior slice in parallel -- no
            // temporary Vec, no separate sequential copy pass afterward
            // (sub-issue of #136: collect()-into-a-Vec then copy-into-lap
            // was large enough to erase the entire parallel benefit at
            // every problem size tested on real multi-core hardware, not
            // just a theoretical inefficiency).
            // Zipped with the windows of `u`, not indexed: the speed of the
            // indexed loop depended on how the compiler treated the code
            // around it, and halved when only that code changed.
            lap.as_mut_slice()[1..n - 1]
                .par_iter_mut()
                .zip(u.par_windows(3))
                .for_each(|(slot, w)| *slot = (w[0] - 2.0 * w[1] + w[2]) / dx2);
            return Ok(lap);
        }

        // Interior: standard 3-point central difference.
        for i in 1..n - 1 {
            lap[i] = interior_stencil(i);
        }

        Ok(lap)
    }

    /// Sequential-only counterpart, compiled when the `parallel` feature is
    /// off — see [`UpwindGradient::compute_from_dx`]'s equivalent split.
    #[cfg(not(feature = "parallel"))]
    pub(crate) fn compute_from_dx(
        u: &[f64],
        dx: f64,
        ends: GridEnds,
    ) -> Result<DVector<f64>, OxiflowError> {
        let n = u.len();
        if n < 3 {
            return Err(OxiflowError::InvalidDomain(format!(
                "CenteredLaplacian requires at least 3 nodes, got {n}"
            )));
        }

        let dx2 = dx * dx;
        let mut lap = DVector::zeros(n);

        (lap[0], lap[n - 1]) = ends.laplacian(u, dx);

        for i in 1..n - 1 {
            lap[i] = (u[i - 1] - 2.0 * u[i] + u[i + 1]) / dx2;
        }

        Ok(lap)
    }
}

impl DiscreteOperator for CenteredLaplacian {
    type MeshType = UniformGrid1D;

    fn apply(
        &self,
        field: &ContextValue,
        mesh: &Self::MeshType,
    ) -> Result<ContextValue, OxiflowError> {
        let u = field.as_scalar_field()?.as_slice();
        let dx = mesh.characteristic_length();
        #[cfg(feature = "parallel")]
        let lap = Self::compute_from_dx(u, dx, GridEnds::of(mesh), default_parallel_threshold())?;
        #[cfg(not(feature = "parallel"))]
        let lap = Self::compute_from_dx(u, dx, GridEnds::of(mesh))?;
        Ok(ContextValue::ScalarField(lap))
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const NO_ENDS: GridEnds = GridEnds::Open {
        lower: None,
        upper: None,
    };

    #[test]
    fn stencils_with_imposed_derivatives_are_exact_at_the_ends() {
        // u = 3x² - x + 2 on [0, 2]: outward derivatives 1 and 11, u'' = 6.
        let dx = 0.25;
        let u = DVector::from_iterator(
            9,
            (0..9).map(|i| {
                let x = i as f64 * dx;
                3.0 * x * x - x + 2.0
            }),
        );
        let ends = GridEnds::Open {
            lower: Some(Beyond::Slope(1.0)),
            upper: Some(Beyond::Slope(11.0)),
        };
        #[cfg(feature = "parallel")]
        let (laplacian, central) = (
            CenteredLaplacian::compute_from_dx(u.as_slice(), dx, ends, usize::MAX).unwrap(),
            CenteredGradient::compute_from_dx(u.as_slice(), dx, ends, usize::MAX).unwrap(),
        );
        #[cfg(not(feature = "parallel"))]
        let (laplacian, central) = (
            CenteredLaplacian::compute_from_dx(u.as_slice(), dx, ends).unwrap(),
            CenteredGradient::compute_from_dx(u.as_slice(), dx, ends).unwrap(),
        );
        for i in 0..9 {
            assert!((laplacian[i] - 6.0).abs() < 1e-12, "{i}: {}", laplacian[i]);
            let slope = 6.0 * i as f64 * dx - 1.0;
            assert!((central[i] - slope).abs() < 1e-12, "{i}: {}", central[i]);
        }

        // The decentred differences are exact on a linear field.
        let u = DVector::from_iterator(9, (0..9).map(|i| 1.0 - 2.0 * i as f64 * dx));
        let ends = GridEnds::Open {
            lower: Some(Beyond::Slope(2.0)),
            upper: Some(Beyond::Slope(-2.0)),
        };
        for direction in [Direction::Forward, Direction::Backward] {
            #[cfg(feature = "parallel")]
            let g = UpwindGradient::compute_from_dx(u.as_slice(), dx, ends, direction, usize::MAX)
                .unwrap();
            #[cfg(not(feature = "parallel"))]
            let g = UpwindGradient::compute_from_dx(u.as_slice(), dx, ends, direction).unwrap();
            assert!(
                g.iter().all(|g| (g + 2.0).abs() < 1e-12),
                "{direction:?}: {g}"
            );
        }
    }

    #[test]
    fn a_value_outside_makes_the_ends_ordinary_nodes() {
        // u = 3x² - x on nodes 0.5 to 1.5, known one node further out.
        let (dx, u) = (0.125, |i: f64| {
            let x = 0.5 + 0.125 * i;
            3.0 * x * x - x
        });
        let field = DVector::from_iterator(9, (0..9).map(|i| u(i as f64)));
        let ends = GridEnds::Open {
            lower: Some(Beyond::Value(u(-1.0))),
            upper: Some(Beyond::Value(u(9.0))),
        };
        let at = |i: f64| 0.5 + 0.125 * i;
        let (backward, forward) = ends.one_sided(field.as_slice(), dx);
        assert!((backward - (3.0 * (at(0.0) + at(-1.0)) - 1.0)).abs() < 1e-12);
        assert!((forward - (3.0 * (at(9.0) + at(8.0)) - 1.0)).abs() < 1e-12);
        let (first, last) = ends.centered(field.as_slice(), dx);
        assert!((first - (6.0 * at(0.0) - 1.0)).abs() < 1e-12);
        assert!((last - (6.0 * at(8.0) - 1.0)).abs() < 1e-12);
        let (first, last) = ends.laplacian(field.as_slice(), dx);
        assert!((first - 6.0).abs() < 1e-11 && (last - 6.0).abs() < 1e-11);
    }

    #[test]
    fn gradients_are_those_of_the_formula_node_by_node() {
        let opened = |lower, upper| GridEnds::Open { lower, upper };
        let dx = 0.3;
        for n in [2, 3, 4, 7, 1_000] {
            let field: Vec<f64> = (0..n).map(|i| (0.7 * i as f64).sin()).collect();
            let u = field.as_slice();
            for ends in [
                NO_ENDS,
                GridEnds::Periodic,
                opened(Some(Beyond::Slope(1.5)), Some(Beyond::Value(-0.4))),
                opened(Some(Beyond::Value(0.6)), Some(Beyond::Slope(-2.5))),
            ] {
                let (backward_first, forward_last) = ends.one_sided(u, dx);
                let (first, last) = ends.centered(u, dx);
                let forward = DVector::from_fn(n, |i, _| match i {
                    i if i == n - 1 => forward_last,
                    i => (u[i + 1] - u[i]) / dx,
                });
                let backward = DVector::from_fn(n, |i, _| match i {
                    0 => backward_first,
                    i => (u[i] - u[i - 1]) / dx,
                });
                let central = DVector::from_fn(n, |i, _| match i {
                    0 => first,
                    i if i == n - 1 => last,
                    i => (u[i + 1] - u[i - 1]) / (2.0 * dx),
                });

                #[cfg(feature = "parallel")]
                for threshold in [SEQ, PAR] {
                    let upwind = |direction| {
                        UpwindGradient::compute_from_dx(u, dx, ends, direction, threshold).unwrap()
                    };
                    let centered =
                        CenteredGradient::compute_from_dx(u, dx, ends, threshold).unwrap();
                    assert_eq!(upwind(Direction::Forward), forward, "{n}, {ends:?}");
                    assert_eq!(upwind(Direction::Backward), backward, "{n}, {ends:?}");
                    assert_eq!(centered, central, "{n}, {ends:?}");
                }
                #[cfg(not(feature = "parallel"))]
                {
                    let upwind = |direction| {
                        UpwindGradient::compute_from_dx(u, dx, ends, direction).unwrap()
                    };
                    let centered = CenteredGradient::compute_from_dx(u, dx, ends).unwrap();
                    assert_eq!(upwind(Direction::Forward), forward, "{n}, {ends:?}");
                    assert_eq!(upwind(Direction::Backward), backward, "{n}, {ends:?}");
                    assert_eq!(centered, central, "{n}, {ends:?}");
                }
            }
        }
    }

    /// A threshold no test field ever reaches — forces the sequential path
    /// for tests whose intent is stencil correctness, not dispatch. Only
    /// meaningful with the `parallel` feature, hence the helpers below
    /// rather than passing this at every call site.
    #[cfg(feature = "parallel")]
    const SEQ: usize = usize::MAX;
    /// A threshold every non-empty test field reaches — forces the Rayon
    /// path where the `parallel` feature is enabled.
    #[cfg(feature = "parallel")]
    const PAR: usize = 0;

    // `compute_from_dx`'s arity itself depends on `parallel` (DT-014, #51) —
    // these wrappers absorb that so every correctness test below can call a
    // single, uniform signature regardless of feature. `PAR`/`SEQ`-driven
    // dispatch is exercised separately, only under `parallel`, further down.

    fn upwind_seq(
        u: &DVector<f64>,
        dx: f64,
        direction: Direction,
    ) -> Result<DVector<f64>, OxiflowError> {
        #[cfg(feature = "parallel")]
        {
            UpwindGradient::compute_from_dx(u.as_slice(), dx, NO_ENDS, direction, SEQ)
        }
        #[cfg(not(feature = "parallel"))]
        {
            UpwindGradient::compute_from_dx(u.as_slice(), dx, NO_ENDS, direction)
        }
    }

    fn centered_gradient_seq(u: &DVector<f64>, dx: f64) -> Result<DVector<f64>, OxiflowError> {
        #[cfg(feature = "parallel")]
        {
            CenteredGradient::compute_from_dx(u.as_slice(), dx, NO_ENDS, SEQ)
        }
        #[cfg(not(feature = "parallel"))]
        {
            CenteredGradient::compute_from_dx(u.as_slice(), dx, NO_ENDS)
        }
    }

    fn centered_laplacian_seq(u: &DVector<f64>, dx: f64) -> Result<DVector<f64>, OxiflowError> {
        #[cfg(feature = "parallel")]
        {
            CenteredLaplacian::compute_from_dx(u.as_slice(), dx, NO_ENDS, SEQ)
        }
        #[cfg(not(feature = "parallel"))]
        {
            CenteredLaplacian::compute_from_dx(u.as_slice(), dx, NO_ENDS)
        }
    }

    fn mesh(n: usize) -> UniformGrid1D {
        UniformGrid1D::new(n, 0.0, 1.0).unwrap()
    }

    /// Max absolute error over the given node indices.
    fn max_error(computed: &DVector<f64>, analytical: &DVector<f64>, indices: &[usize]) -> f64 {
        indices
            .iter()
            .map(|&i| (computed[i] - analytical[i]).abs())
            .fold(0.0, f64::max)
    }

    fn interior(n: usize) -> Vec<usize> {
        (1..n - 1).collect()
    }

    fn all_nodes(n: usize) -> Vec<usize> {
        (0..n).collect()
    }

    // ── UpwindGradient — analytical check ─────────────────────────────────────

    #[test]
    fn upwind_forward_on_linear_field_is_exact() {
        // u = x  →  ∂u/∂x = 1 everywhere (forward difference is exact on a
        // linear field, order verification below uses a non-linear field
        // instead, where the 1st-order error term is actually non-zero).
        let m = mesh(5);
        let dx = m.characteristic_length();
        let u = DVector::from_vec((0..5).map(|i| i as f64 * dx).collect());
        let grad = upwind_seq(&u, dx, Direction::Forward).unwrap();
        assert!(grad.iter().all(|&g| (g - 1.0).abs() < 1e-10));
    }

    #[test]
    fn upwind_backward_fallback_at_left_boundary() {
        let m = mesh(5);
        let dx = m.characteristic_length();
        let u = DVector::from_vec((0..5).map(|i| i as f64 * dx).collect());
        let grad = upwind_seq(&u, dx, Direction::Backward).unwrap();
        assert!((grad[0] - 1.0).abs() < 1e-10);
    }

    // ── UpwindGradient — order verification (grid refinement) ────────────────

    #[test]
    fn upwind_forward_is_first_order() {
        // u = x²  →  ∂u/∂x = 2x. Forward difference: O(dx) everywhere.
        let errors: Vec<f64> = [21usize, 41]
            .iter()
            .map(|&n| {
                let m = mesh(n);
                let dx = m.characteristic_length();
                let u = DVector::from_vec((0..n).map(|i| (i as f64 * dx).powi(2)).collect());
                let analytical = DVector::from_vec((0..n).map(|i| 2.0 * i as f64 * dx).collect());
                let grad = upwind_seq(&u, dx, Direction::Forward).unwrap();
                max_error(&grad, &analytical, &all_nodes(n))
            })
            .collect();

        let ratio = errors[0] / errors[1];
        // h → h/2 should roughly halve the error for a 1st-order scheme.
        assert!(
            (1.5..=2.5).contains(&ratio),
            "expected ratio ≈ 2, got {ratio}"
        );
    }

    // ── CenteredGradient — analytical check ───────────────────────────────────

    #[test]
    fn centered_gradient_of_linear_field_is_exact() {
        let m = mesh(5);
        let dx = m.characteristic_length();
        let u = DVector::from_vec((0..5).map(|i| i as f64 * dx).collect());
        let grad = centered_gradient_seq(&u, dx).unwrap();
        assert!(grad.iter().all(|&g| (g - 1.0).abs() < 1e-10));
    }

    // ── CenteredGradient — order verification (grid refinement) ──────────────

    #[test]
    fn centered_gradient_is_second_order_at_interior_nodes() {
        // u = sin(x)  →  ∂u/∂x = cos(x). Centered difference: O(dx²) at
        // interior nodes (boundary nodes stay 1st order, excluded here).
        let errors: Vec<f64> = [21usize, 41]
            .iter()
            .map(|&n| {
                let m = mesh(n);
                let dx = m.characteristic_length();
                let u = DVector::from_vec((0..n).map(|i| (i as f64 * dx).sin()).collect());
                let analytical = DVector::from_vec((0..n).map(|i| (i as f64 * dx).cos()).collect());
                let grad = centered_gradient_seq(&u, dx).unwrap();
                max_error(&grad, &analytical, &interior(n))
            })
            .collect();

        let ratio = errors[0] / errors[1];
        // h → h/2 should roughly quarter the error for a 2nd-order scheme.
        assert!(
            (3.0..=5.0).contains(&ratio),
            "expected ratio ≈ 4, got {ratio}"
        );
    }

    // ── CenteredLaplacian — analytical check ──────────────────────────────────

    #[test]
    fn centered_laplacian_of_quadratic_field_is_exact_at_interior() {
        // u = x²  →  ∇²u = 2 everywhere (exact for the 3-point stencil).
        let m = mesh(7);
        let dx = m.characteristic_length();
        let n = 7;
        let u = DVector::from_vec((0..n).map(|i| (i as f64 * dx).powi(2)).collect());
        let lap = centered_laplacian_seq(&u, dx).unwrap();
        for &i in &interior(n) {
            assert!((lap[i] - 2.0).abs() < 1e-8, "node {i}: got {}", lap[i]);
        }
    }

    // ── CenteredLaplacian — order verification (grid refinement) ─────────────

    #[test]
    fn centered_laplacian_is_second_order_at_interior_nodes() {
        // u = sin(x)  →  ∇²u = -sin(x). 3-point centered: O(dx²) at interior
        // nodes (boundary stencil stays 1st order, excluded here).
        let errors: Vec<f64> = [21usize, 41]
            .iter()
            .map(|&n| {
                let m = mesh(n);
                let dx = m.characteristic_length();
                let u = DVector::from_vec((0..n).map(|i| (i as f64 * dx).sin()).collect());
                let analytical =
                    DVector::from_vec((0..n).map(|i| -(i as f64 * dx).sin()).collect());
                let lap = centered_laplacian_seq(&u, dx).unwrap();
                max_error(&lap, &analytical, &interior(n))
            })
            .collect();

        let ratio = errors[0] / errors[1];
        assert!(
            (3.0..=5.0).contains(&ratio),
            "expected ratio ≈ 4, got {ratio}"
        );
    }

    // ── InvalidDomain on out-of-bounds field size ─────────────────────────────

    #[test]
    fn upwind_gradient_rejects_single_node_field() {
        let err = upwind_seq(&DVector::from_vec(vec![1.0]), 0.1, Direction::Forward).unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(_)));
    }

    #[test]
    fn centered_gradient_rejects_single_node_field() {
        let err = centered_gradient_seq(&DVector::from_vec(vec![1.0]), 0.1).unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(_)));
    }

    #[test]
    fn centered_laplacian_rejects_two_node_field() {
        let err = centered_laplacian_seq(&DVector::from_vec(vec![0.0, 1.0]), 0.1).unwrap_err();
        assert!(matches!(err, OxiflowError::InvalidDomain(_)));
    }

    // ── Parallel/sequential equivalence (DT-014, #51) ─────────────────────────
    //
    // `PAR` (threshold 0) forces the Rayon path on any non-empty field —
    // gated behind `feature = "parallel"` since the branch does not exist
    // otherwise. Each test compares against the same field run through
    // `SEQ`, which always takes the plain loop regardless of feature.

    #[cfg(feature = "parallel")]
    #[test]
    fn upwind_gradient_parallel_matches_sequential() {
        let m = mesh(64);
        let dx = m.characteristic_length();
        let u = DVector::from_vec((0..64).map(|i| (i as f64 * dx).sin()).collect());
        let seq =
            UpwindGradient::compute_from_dx(u.as_slice(), dx, NO_ENDS, Direction::Forward, SEQ)
                .unwrap();
        let par =
            UpwindGradient::compute_from_dx(u.as_slice(), dx, NO_ENDS, Direction::Forward, PAR)
                .unwrap();
        assert_eq!(seq, par);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn centered_gradient_parallel_matches_sequential() {
        let m = mesh(64);
        let dx = m.characteristic_length();
        let u = DVector::from_vec((0..64).map(|i| (i as f64 * dx).sin()).collect());
        let seq = CenteredGradient::compute_from_dx(u.as_slice(), dx, NO_ENDS, SEQ).unwrap();
        let par = CenteredGradient::compute_from_dx(u.as_slice(), dx, NO_ENDS, PAR).unwrap();
        assert_eq!(seq, par);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn centered_laplacian_parallel_matches_sequential() {
        let m = mesh(64);
        let dx = m.characteristic_length();
        let u = DVector::from_vec((0..64).map(|i| (i as f64 * dx).sin()).collect());
        let seq = CenteredLaplacian::compute_from_dx(u.as_slice(), dx, NO_ENDS, SEQ).unwrap();
        let par = CenteredLaplacian::compute_from_dx(u.as_slice(), dx, NO_ENDS, PAR).unwrap();
        assert_eq!(seq, par);
    }

    // ── DiscreteOperator::apply — end-to-end via a concrete mesh ──────────────

    #[test]
    fn upwind_gradient_apply_via_discrete_operator() {
        let m = mesh(5);
        let dx = m.characteristic_length();
        let u =
            ContextValue::ScalarField(DVector::from_vec((0..5).map(|i| i as f64 * dx).collect()));
        let op = UpwindGradient::new(Direction::Forward);
        let result = op.apply(&u, &m).unwrap();
        assert!(result
            .as_scalar_field()
            .unwrap()
            .iter()
            .all(|&g| (g - 1.0).abs() < 1e-10));
    }
}
