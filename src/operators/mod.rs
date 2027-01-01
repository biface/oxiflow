//! # Module `operators`
//!
//! Spatial discretization operators — INV-2 invariant.
//!
//! ## Core principle (INV-2)
//!
//! Spatial discretization is decoupled from the rest of the engine through two
//! sibling traits — never a single generic-over-everything trait, and never a
//! scheme called directly from a consumer:
//!
//! - [`DiscreteOperator`] — raw differential quantities (`∂u/∂x`, `∂²u/∂x²`) that
//!   never need physical parameters or context access; `dx` comes from the mesh
//!   alone. Consumed transparently through [`crate::context::ContextCalculator`]
//!   (e.g. `FDGradientCalculator`) — a model declares a required context
//!   variable and never knows which scheme produced it ([DA-012](https://github.com/biface/oxiflow/issues/12)).
//! - [`FluxDivergenceOperator`] — the complete `∇·F(u, ∇u)` term, which does need
//!   physical parameters (advection velocity, diffusion coefficient) that may be
//!   space/time-varying. Carries `ctx: &ComputeContext` and `RequiresContext`
//!   directly on `apply()`. Consumed by `DiscretizedModel<Op>` ([DA-038](https://github.com/biface/oxiflow/issues/92), [DA-039](https://github.com/biface/oxiflow/issues/95)).
//!
//! `FluxDivergenceOperator` is a **sibling** trait, not a sub-trait of
//! `DiscreteOperator`: their `apply()` signatures diverge (with/without `ctx`),
//! so a sub-trait relationship could not cleanly reuse the parent method.
//! Forcing `ctx`/`RequiresContext` onto `DiscreteOperator` for every scheme was
//! considered and rejected ([DA-012](https://github.com/biface/oxiflow/issues/12), amendment 2) — it would have imposed that
//! capability on FD, which never needs it.
//!
//! **Selection criterion for future schemes** (FEM from v0.12.0 (J12), spectral methods at v0.19.0 (J19)):
//! does the scheme need per-call access to physical context, or does it reduce
//! to a local differentiation from mesh data alone? The former implements
//! `FluxDivergenceOperator`; the latter implements `DiscreteOperator`.
//!
//! ## Planned implementations
//!
//! | Type | Scheme | Trait | Milestone |
//! |---|---|---|---|
//! | [`fd::UpwindGradient`], [`fd::CenteredGradient`], [`fd::CenteredLaplacian`] | FD | `DiscreteOperator` | v0.5.0 ([#47](https://github.com/biface/oxiflow/issues/47)) ✅ |
//! | [`fv::FVCenteredFlux`], [`fv::FVUpwindFlux`] | FV | `FluxDivergenceOperator` | v0.5.0 ([#48](https://github.com/biface/oxiflow/issues/48)) ✅ |
//! | [`weno::WENO3`], [`weno::WENO5`] | WENO | `FluxDivergenceOperator` | v0.5.0 ([#49](https://github.com/biface/oxiflow/issues/49)) ✅ |
//! | [`limiters::LimitedFlux`] (`MinMod`/`VanLeer`/`Superbee`) | MUSCL | `FluxDivergenceOperator` | v0.5.0 ([#99](https://github.com/biface/oxiflow/issues/99)) ✅ |
//! | [`adaptive::AdaptiveFlux`] (WENO3/limiter blend, Péclet-gated) | — | `FluxDivergenceOperator` | v0.5.0 ([#99](https://github.com/biface/oxiflow/issues/99)) ✅ |
//! | `FiniteElement` | FEM P1/P2 | TBD | J12 — v0.12.0 |
//!
//! ## Rayon dispatch of the flux schemes (`parallel` feature)
//!
//! Each flux scheme holds its own dispatch threshold, in nodes, set with
//! `with_parallel_threshold` or `set_parallel_threshold`
//! ([DA-048](https://github.com/biface/oxiflow/issues/140)). Two domains can so dispatch the same scheme differently.
//! Until it is set, a scheme uses the default of its cost family
//! ([#284](https://github.com/biface/oxiflow/issues/284)):
//!
//! | Schemes | Cost of a cell | Default, in cells |
//! |---|---|---|
//! | [`fv`] | 2 ns | 100 000 |
//! | [`limiters`], [`weno`], [`adaptive`] | 9 to 24 ns | 20 000 |
//!
//! Measured on the design machine in a run where its parallel code was about
//! twice as slow as usual, the second family crosses between 6 000 and 20 000
//! cells, and the first between 200 000 and 270 000. The crossovers are lower
//! on a host in its usual state: 20 000 is safe in both, and 100 000 is a
//! compromise. `flux_schemes_dispatch`, in the benchmarks, measures them on the
//! machine at hand; `solver::parallel` explains how to size a threshold.

/// Default Rayon dispatch threshold of the schemes that reconstruct the field
/// at each face (`limiters`, `weno`, `adaptive`), in cells — an indicative
/// value, see the module documentation.
#[cfg(feature = "parallel")]
fn default_reconstruction_threshold() -> usize {
    20_000
}

/// Gives a flux scheme the three methods of its `parallel_threshold` field,
/// with the function that gives its default.
#[cfg(feature = "parallel")]
macro_rules! tunable_dispatch {
    ($scheme:ty, $default:path) => {
        impl $scheme {
            /// Overrides the Rayon dispatch threshold, in nodes, at
            /// construction time. Only exists when the crate is built with the
            /// `parallel` feature.
            ///
            /// # Panics
            ///
            /// Panics when `threshold == 0`.
            pub fn with_parallel_threshold(self, threshold: usize) -> Self {
                self.set_parallel_threshold(threshold);
                self
            }

            /// Changes the Rayon dispatch threshold, in nodes, of this
            /// instance; a clone made earlier keeps its own. Only exists when
            /// the crate is built with the `parallel` feature.
            ///
            /// # Panics
            ///
            /// Panics when `threshold == 0`.
            pub fn set_parallel_threshold(&self, threshold: usize) {
                self.parallel_threshold.set(threshold);
            }

            /// The effective Rayon dispatch threshold, in nodes: the value set,
            /// or the default of its cost family, given in
            /// [`operators`](crate::operators). A field of that many nodes or more
            /// is dispatched. Only exists when the crate is built with the
            /// `parallel` feature.
            pub fn parallel_threshold(&self) -> usize {
                self.parallel_threshold.get($default())
            }
        }
    };
}

pub mod adaptive;
pub mod fd;
pub mod fv;
mod ghost;
pub mod limiters;
pub mod spec;
pub mod weno;

pub use spec::{FluxBoundarySpec, FluxSchemeSpec};

pub(crate) use ghost::GhostEdges;

use std::ops::Range;

use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::mesh::Mesh;
use crate::model::traits::RequiresContext;
use ghost::close_outflows;
use nalgebra::DVector;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Raw spatial differential operator (FD family) — INV-2.
///
/// Computes a single differential quantity (`∂u/∂x`, `∂²u/∂x²`, ...) from a
/// field and a mesh, with no dependency on physical parameters or runtime
/// context: `dx` comes entirely from `mesh`. Consumed transparently through
/// [`crate::context::ContextCalculator`] ([DA-012](https://github.com/biface/oxiflow/issues/12)) — never called directly by a
/// temporal integrator.
///
/// Uses an associated type `MeshType`, not a generic parameter, per [DA-012](https://github.com/biface/oxiflow/issues/12)
/// amendment 1: each scheme implementation targets exactly one mesh family, so
/// a generic `DiscreteOperator<M: Mesh>` would add flexibility no consumer
/// needs, at the cost of object-safety (INV-4).
///
/// Distinct from [`FluxDivergenceOperator`] ([DA-039](https://github.com/biface/oxiflow/issues/95)), which computes the
/// complete `∇·F(u, ∇u)` term and does need context access — see the module
/// documentation above for the selection criterion between the two.
pub trait DiscreteOperator: Send + Sync {
    /// The mesh family this scheme is implemented for.
    type MeshType: Mesh;

    /// Applies the scheme to `field` on `mesh`, returning the differential
    /// quantity the scheme computes.
    fn apply(
        &self,
        field: &ContextValue,
        mesh: &Self::MeshType,
    ) -> Result<ContextValue, OxiflowError>;
}

/// Complete flux-divergence spatial operator (FV/WENO family) — [DA-039](https://github.com/biface/oxiflow/issues/95).
///
/// Computes the full `∇·F(u, ∇u)` term of the canonical PDE form, which —
/// unlike [`DiscreteOperator`] — requires knowledge of the physics of `F`
/// (advection velocity, diffusion coefficient, ...), potentially varying in
/// space or time. Carries [`RequiresContext`] and receives `ctx` directly on
/// `apply()`.
///
/// A **sibling** trait to `DiscreteOperator`, not a sub-trait: the two
/// `apply()` signatures diverge (with/without `ctx`), so a sub-trait
/// relationship could not reuse the parent method cleanly ([DA-039](https://github.com/biface/oxiflow/issues/95), option B
/// rejected). Adding `ctx`/`RequiresContext` to `DiscreteOperator` itself was
/// also rejected ([DA-012](https://github.com/biface/oxiflow/issues/12), amendment 2; [DA-039](https://github.com/biface/oxiflow/issues/95), option A) — it would force
/// that capability onto FD schemes, which never need it.
///
/// Two consumption modes fall out of `RequiresContext` for free, with no new
/// mechanism: a scheme with only constant physical parameters returns
/// `required_variables() -> vec![]` and reads its own fields directly in
/// `apply()`; a scheme with space/time-varying parameters declares them as
/// [`crate::context::ContextVariable`]s in `required_variables()` and reads
/// them from `ctx`, resolved and ordered beforehand by `chain.rs` ([DD-009](https://github.com/biface/oxiflow/issues/9))
/// exactly as for any `PhysicalModel`/`BoundaryCondition`.
///
/// Consumed by `DiscretizedModel<Op>` ([DA-038](https://github.com/biface/oxiflow/issues/92)), which binds `Op:
/// FluxDivergenceOperator` — an FD scheme cannot be plugged in there; that
/// becomes a compile error, not a silent runtime bug.
pub trait FluxDivergenceOperator: RequiresContext + Send + Sync {
    /// The mesh family this scheme is implemented for.
    type MeshType: Mesh;

    /// Applies the scheme to `field` on `mesh`, resolving any physical
    /// parameter declared in [`RequiresContext::required_variables`] from
    /// `ctx`, and returns `∇·F(u, ∇u)`.
    fn apply(
        &self,
        field: &ContextValue,
        mesh: &Self::MeshType,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError>;

    /// Half-width of the stencil this scheme reads on each side of a cell —
    /// a property of the numerical scheme itself (HOW), never of the
    /// physical model it backs ([DA-043](https://github.com/biface/oxiflow/issues/103), amendment 1). No default: every
    /// implementation must state its own value explicitly, the same
    /// posture as [`crate::model::traits::RequiresContext::required_variables`].
    ///
    /// Read directly by the caller on the concrete `Op` — before it is ever
    /// boxed into a `Box<dyn PhysicalModel>` — and handed explicitly to a
    /// solver's own configuration (e.g.
    /// `BackwardEulerSolver::with_jacobian_bandwidth(scheme.stencil_radius())`,
    /// v0.6.0/[#50](https://github.com/biface/oxiflow/issues/50)). Never read back from a `PhysicalModel`: bandwidth is a
    /// solver-side assertion (HOW), not a model declaration (WHAT) — see
    /// [DA-043](https://github.com/biface/oxiflow/issues/103), amendment 1, for the rejected alternative
    /// (`PhysicalModel::jacobian_bandwidth`) and why it was rejected.
    fn stencil_radius(&self) -> usize;

    /// Maximum absolute wave speed of the scheme on `field`: the largest
    /// speed at which `F` carries information, i.e. the largest absolute
    /// eigenvalue of `∂F/∂u` over the field ([DA-073](https://github.com/biface/oxiflow/issues/229)).
    ///
    /// This is physics, not a time-integration setting (INV-8): the scheme
    /// states how fast its flux transports the field, and the explicit
    /// integrators derive their advective step limit from it. A scheme with
    /// a constant advection velocity returns its absolute value; `field`
    /// and `ctx` are given so that a speed depending on the state (shallow
    /// water, `|u| + √(g·h)`) or on a variable declared in
    /// [`RequiresContext::required_variables`] can be computed the same
    /// way.
    ///
    /// No default, the same posture as [`Self::stencil_radius`]: every
    /// implementation states its speed, `0.0` for a flux that transports
    /// nothing. The value must be finite and non-negative. It reaches the
    /// solver through
    /// [`PhysicalModel::max_wave_speed`](crate::model::traits::PhysicalModel::max_wave_speed),
    /// which [`DiscretizedModel`](crate::model::DiscretizedModel) forwards
    /// to its scheme.
    ///
    /// # Errors
    ///
    /// Whatever reading `field` or `ctx` raises, e.g.
    /// `OxiflowError::TypeMismatch` for a field of the wrong variant.
    fn max_wave_speed(
        &self,
        field: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<f64, OxiflowError>;
}

// ── FluxBoundary ──────────────────────────────────────────────────────────────

/// Boundary treatment shared by cell/face-based [`FluxDivergenceOperator`]
/// families (`operators::fv`, `operators::weno`) — both face the same
/// question: a finite `n`-node mesh only delimits `n−1` interior cells (FV)
/// or lacks enough neighbors for a wide stencil at the edges (WENO) unless
/// the domain wraps around.
///
/// The treatments are: periodic wrap
/// ([`FluxBoundary::Periodic`], exact conservation by telescoping),
/// FD-style one-sided truncation at the boundary
/// ([`FluxBoundary::Truncation`], breaks FV's conservation property), and
/// ghost cells supplied by the [`crate::boundary::BoundaryCondition`]s of
/// the domain ([`FluxBoundary::GhostCell`], [DD-042](https://github.com/biface/oxiflow/issues/100)).
/// Rather than picking one silently, `FluxBoundary` makes the choice an
/// explicit constructor parameter on every operator that needs it.
/// `#[non_exhaustive]` ([DQ-022](https://github.com/biface/oxiflow/issues/59)) signals this is an extension point, not a
/// closed set.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum FluxBoundary {
    /// The domain wraps around: the last cell/node's right neighbor is the
    /// first cell/node. Gives an exact discrete conservation property for
    /// FV — the sum of per-cell flux divergences telescopes to zero, since
    /// every internal face flux is counted once as a `+` contribution (its
    /// left cell) and once as a `−` contribution (its right cell).
    ///
    /// The one treatment a periodic grid accepts
    /// ([`UniformGrid1D::periodic`](crate::mesh::UniformGrid1D::periodic)).
    /// On a grid with two ends, it joins them, which is refused if the model
    /// defines its fields, since each end then has a condition of its own:
    /// the ring is then one spacing longer than the grid.
    Periodic,

    /// One-sided (decentered) fallback at the two boundary cells — no wrap,
    /// no invented value outside the domain.
    ///
    /// Each boundary cell is assigned the same stencil formula already
    /// computed for the nearest cell that has a full interior stencil,
    /// rather than reconstructing a face flux across the domain edge — the
    /// same posture `operators::fd`'s `CenteredLaplacian`/`UpwindGradient`
    /// already take at their own boundary nodes ([DA-012](https://github.com/biface/oxiflow/issues/12)): reuse an
    /// available one-sided formula instead of inventing an exterior point.
    /// Breaks FV's exact conservation property (`Periodic`'s telescoping
    /// sum no longer holds, since the outermost face fluxes are each
    /// counted only once, not twice) — a documented compromise ([DD-042](https://github.com/biface/oxiflow/issues/100)),
    /// not an oversight.
    ///
    /// Requires enough cells for at least one cell with a full stencil to
    /// exist: 3 for `operators::fv` (2-point stencil, one interior cell to
    /// borrow from), 3 for `WENO3` (needs 1 cell of margin each side), 5
    /// for `WENO5` (needs 2 cells of margin each side) — checked explicitly
    /// by each operator, not silently producing a degenerate result.
    Truncation,

    /// Ghost cells ([DD-042](https://github.com/biface/oxiflow/issues/100)):
    /// the missing neighbors of the boundary cells follow from the two
    /// conditions given here, for the lower and the upper end of the grid —
    /// the one variant that references actual boundary physics, unlike
    /// `Periodic`/`Truncation`, which are purely numerical conventions.
    ///
    /// The scheme computes them from the
    /// [`data`](crate::boundary::BoundaryCondition::data) of each condition,
    /// by the method of images
    /// ([`BoundaryData::mirror`](crate::boundary::BoundaryData::mirror)); a
    /// condition may impose its own value instead, through
    /// [`ghost_value`](crate::boundary::BoundaryCondition::ghost_value).
    /// One that gives neither is refused with
    /// [`OxiflowError::PreconditionFailed`]: nothing is approximated in
    /// silence.
    GhostCell(
        std::sync::Arc<dyn crate::boundary::BoundaryCondition>,
        std::sync::Arc<dyn crate::boundary::BoundaryCondition>,
    ),

    /// Ghost cells, as for `GhostCell`, from the boundary conditions of the
    /// domain ([DA-075](https://github.com/biface/oxiflow/issues/234)): they
    /// are declared once, on the
    /// [`Domain`](crate::solver::Domain::with_boundary_conditions), and the
    /// scheme reads them in the context.
    ///
    /// Each end of the grid needs a condition; one without is refused. A
    /// condition that holds the end node, as
    /// [`Dirichlet`](crate::boundary::Dirichlet), places the boundary on that
    /// node, and the ghost cells mirror the interior through it. The boundary
    /// is the outer face of the end cell otherwise. An
    /// [`Outflow`](crate::boundary::Outflow) condition closes its end as
    /// `Truncation` does.
    Conditions,
}

// ── Shared wide-stencil divergence helpers ──────────────────────────────────
//
// Originally introduced in `operators::weno` (#49) for its multi-point
// stencils, relocated here `pub(crate)` once `operators::limiters` (#99)
// turned out to need the exact same boundary-handling logic for its
// 3-point MUSCL stencil — a second concrete consumer, not a speculative
// generalization (same posture as DD-042's own "no anticipation without a
// second concrete need").

/// Periodic index `i + k` wrapped into `[0, n)`, `k` possibly negative.
pub(crate) fn wrap(i: usize, k: isize, n: usize) -> usize {
    (i as isize + k).rem_euclid(n as isize) as usize
}

/// The divergence of a flux on `n` cells, `(F(k + 1) − F(k)) / dx` in the cell
/// `k`, for the cells of `cells`; the cells before and after take the value of
/// the nearest one.
///
/// `face(k)` is the flux through the face between the cells `k − 1` and `k`,
/// asked for `k` from `cells.start` to `cells.end` included. It is the most
/// expensive part of a scheme and serves two cells, so it is kept from one
/// cell to the next instead of being computed for each of them.
///
/// From `parallel_threshold` cells on, the cells go through Rayon. Each task
/// carries the last face it computed; only the first face of a task is
/// computed twice. The values are those of the sequential loop, bit for bit.
#[cfg(feature = "parallel")]
pub(crate) fn divergence_of_faces(
    n: usize,
    cells: Range<usize>,
    dx: f64,
    parallel_threshold: usize,
    face: impl Fn(usize) -> f64 + Sync,
) -> DVector<f64> {
    if n < parallel_threshold {
        return sequential_divergence_of_faces(n, cells, dx, face);
    }
    let mut div: Vec<f64> = (0..n)
        .into_par_iter()
        .map_init(
            || None,
            |last: &mut Option<(usize, f64)>, k| {
                if !cells.contains(&k) {
                    return 0.0;
                }
                let left = match *last {
                    Some((index, flux)) if index == k => flux,
                    _ => face(k),
                };
                let right = face(k + 1);
                *last = Some((k + 1, right));
                (right - left) / dx
            },
        )
        .collect();
    close_outflows(&mut div, &cells);
    DVector::from_vec(div)
}

/// The function above without the `parallel` feature: no threshold.
#[cfg(not(feature = "parallel"))]
pub(crate) fn divergence_of_faces(
    n: usize,
    cells: Range<usize>,
    dx: f64,
    face: impl Fn(usize) -> f64,
) -> DVector<f64> {
    sequential_divergence_of_faces(n, cells, dx, face)
}

/// The sequential loop of [`divergence_of_faces`].
fn sequential_divergence_of_faces(
    n: usize,
    cells: Range<usize>,
    dx: f64,
    face: impl Fn(usize) -> f64,
) -> DVector<f64> {
    let mut div = Vec::with_capacity(n);
    div.resize(cells.start, 0.0);
    let mut left = face(cells.start);
    div.extend(cells.clone().map(|k| {
        let right = face(k + 1);
        let value = (right - left) / dx;
        left = right;
        value
    }));
    div.resize(n, 0.0);
    close_outflows(&mut div, &cells);
    DVector::from_vec(div)
}

/// The cells on each side of the face `k` of a ring of `n` cells, `k` from 0
/// to `n` included: the faces 0 and `n` are the same one.
pub(crate) fn ring_neighbours(k: usize, n: usize) -> (usize, usize) {
    (
        if k == 0 { n - 1 } else { k - 1 },
        if k == n { 0 } else { k },
    )
}

/// Computes the divergence of a wide-stencil face flux for a periodic
/// domain — analogous to `operators::fv`'s two-point `periodic_divergence`,
/// generalized to a `face_flux` that reads an arbitrary window of `u`
/// rather than just the two immediately adjacent values.
///
/// `face_flux(u, n, i)` evaluates the flux at the face between node `i` and
/// node `(i+1) % n`.
///
/// Two versions exist, split by `#[cfg(feature = "parallel")]` rather than
/// one that sometimes ignores the threshold — see `operators::fv`'s
/// `periodic_divergence` for the same split. The loop and its dispatch are
/// those of [`divergence_of_faces`].
#[cfg(feature = "parallel")]
pub(crate) fn periodic_wide_divergence(
    u: &DVector<f64>,
    dx: f64,
    min_nodes: usize,
    context: &'static str,
    parallel_threshold: usize,
    face_flux: impl Fn(&DVector<f64>, usize, usize) -> f64 + Sync,
) -> Result<DVector<f64>, OxiflowError> {
    let n = u.len();
    if n < min_nodes {
        return Err(OxiflowError::InvalidDomain(format!(
            "{context} requires at least {min_nodes} nodes, got {n}"
        )));
    }

    Ok(divergence_of_faces(n, 0..n, dx, parallel_threshold, |k| {
        face_flux(u, n, ring_neighbours(k, n).0)
    }))
}

/// Sequential-only counterpart of [`periodic_wide_divergence`], compiled
/// when the `parallel` feature is off.
#[cfg(not(feature = "parallel"))]
pub(crate) fn periodic_wide_divergence(
    u: &DVector<f64>,
    dx: f64,
    min_nodes: usize,
    context: &'static str,
    face_flux: impl Fn(&DVector<f64>, usize, usize) -> f64,
) -> Result<DVector<f64>, OxiflowError> {
    let n = u.len();
    if n < min_nodes {
        return Err(OxiflowError::InvalidDomain(format!(
            "{context} requires at least {min_nodes} nodes, got {n}"
        )));
    }

    Ok(divergence_of_faces(n, 0..n, dx, |k| {
        face_flux(u, n, ring_neighbours(k, n).0)
    }))
}

/// Computes the one-sided (decentered) divergence for a non-periodic domain
/// — [`FluxBoundary::Truncation`], wide-stencil generalization of
/// `operators::fv`'s `truncated_divergence`.
///
/// `face_flux(u, n, k)` reads offsets in `[-margin_left, margin_right]`
/// relative to `k` (asymmetric for upwind-biased stencils — e.g. WENO3's
/// left-biased reconstruction reads `{k−1, k, k+1}`, its right-biased one
/// reads `{k, k+1, k+2}`; the caller computes `margin_left`/`margin_right`
/// from the reconstruction actually selected, not a fixed value, so the
/// boundary zone is no wider than the stencil in use actually requires). A
/// cell `i`'s divergence reads `face_flux(i)` (right face) and
/// `face_flux(i−1)` (left face); the safe (non-wrapping) range for both is
/// `[margin_left+1, n−1−margin_right]`. Cells outside that range — lacking a
/// full stencil on at least one side — are assigned the same value already
/// computed for the nearest safe cell, the same posture as
/// `operators::fv::truncated_divergence` and `operators::fd`'s boundary
/// stencils. The two boundary zones are generally of different sizes
/// (`margin_left+1` cells on the left, `margin_right` cells on the right) —
/// an inherent consequence of `face(i)` and `face(i−1)` both needing to be
/// safe for cell `i`, not an asymmetry bug.
///
/// The loop and its dispatch are those of [`divergence_of_faces`].
#[cfg(feature = "parallel")]
pub(crate) fn truncated_wide_divergence(
    u: &DVector<f64>,
    dx: f64,
    margin_left: usize,
    margin_right: usize,
    context: &'static str,
    parallel_threshold: usize,
    face_flux: impl Fn(&DVector<f64>, usize, usize) -> f64 + Sync,
) -> Result<DVector<f64>, OxiflowError> {
    let n = u.len();
    let min_nodes = margin_left + margin_right + 2;
    if n < min_nodes {
        return Err(OxiflowError::InvalidDomain(format!(
            "{context} with FluxBoundary::Truncation requires at least {min_nodes} nodes \
             for this upwind direction (margin_left={margin_left}, margin_right={margin_right}), \
             got {n}"
        )));
    }

    let cells = margin_left + 1..n - margin_right;
    Ok(divergence_of_faces(n, cells, dx, parallel_threshold, |k| {
        face_flux(u, n, k - 1)
    }))
}

/// Sequential-only counterpart of [`truncated_wide_divergence`], compiled
/// when the `parallel` feature is off.
#[cfg(not(feature = "parallel"))]
pub(crate) fn truncated_wide_divergence(
    u: &DVector<f64>,
    dx: f64,
    margin_left: usize,
    margin_right: usize,
    context: &'static str,
    face_flux: impl Fn(&DVector<f64>, usize, usize) -> f64,
) -> Result<DVector<f64>, OxiflowError> {
    let n = u.len();
    let min_nodes = margin_left + margin_right + 2;
    if n < min_nodes {
        return Err(OxiflowError::InvalidDomain(format!(
            "{context} with FluxBoundary::Truncation requires at least {min_nodes} nodes \
             for this upwind direction (margin_left={margin_left}, margin_right={margin_right}), \
             got {n}"
        )));
    }

    let cells = margin_left + 1..n - margin_right;
    Ok(divergence_of_faces(n, cells, dx, |k| {
        face_flux(u, n, k - 1)
    }))
}

/// Builds a ghost-padded copy of `u` for [`FluxBoundary::GhostCell`] —
/// `margin_left` ghost values prepended, `u` in the middle, `margin_right`
/// ghost values appended, so that every real cell's stencil (however wide)
/// finds all its neighbors in-bounds with plain indexing — no wraparound.
///
/// See [`GhostEdge::value`](ghost::GhostEdge::value) for how each ghost value
/// follows from the condition at that end.
pub(crate) fn ghost_padded_field(
    u: &DVector<f64>,
    margins: (usize, usize),
    edges: &GhostEdges<'_>,
    context: &'static str,
    ctx: &ComputeContext,
) -> Result<Vec<f64>, OxiflowError> {
    let (margin_left, margin_right) = margins;
    let u = u.as_slice();
    let mut extended = Vec::with_capacity(u.len() + margin_left + margin_right);

    // Left ghosts, deepest first, so the array reads left-to-right in
    // increasing physical position once `u` follows.
    for depth in (1..=margin_left).rev() {
        extended.push(edges.lower.value(u, depth, context, ctx)?);
    }
    extended.extend_from_slice(u);
    for depth in 1..=margin_right {
        extended.push(edges.upper.value(u, depth, context, ctx)?);
    }
    Ok(extended)
}

/// Computes the divergence for [`FluxBoundary::GhostCell`] by delegating to
/// `face_flux` over a [`ghost_padded_field`] — every real cell's stencil,
/// including the two boundary ones, reads only in-bounds data, so no
/// separate boundary-cell code path is needed here (unlike
/// [`truncated_wide_divergence`]): the padding does the work.
///
/// Two versions exist, split by `#[cfg(feature = "parallel")]` rather than
/// one that sometimes ignores the threshold — see `operators::fv`'s
/// `ghost_cell_divergence` for the same split. The loop and its dispatch are
/// those of [`divergence_of_faces`]; [`ghost_padded_field`] runs first, in
/// sequence.
#[cfg(feature = "parallel")]
pub(crate) fn ghost_cell_wide_divergence(
    u: &DVector<f64>,
    dx: f64,
    margins: (usize, usize),
    edges: &GhostEdges<'_>,
    diag: (&'static str, &ComputeContext),
    parallel_threshold: usize,
    face_flux: impl Fn(&DVector<f64>, usize, usize) -> f64 + Sync,
) -> Result<DVector<f64>, OxiflowError> {
    let (context, ctx) = diag;
    let n = u.len();
    let margin_left = margins.0;
    let computed = edges.computed_cells(n, margins, context)?;
    let extended = ghost_padded_field(u, margins, edges, context, ctx)?;
    let extended = DVector::from_vec(extended);
    let m = extended.len();

    Ok(divergence_of_faces(
        n,
        computed,
        dx,
        parallel_threshold,
        |k| face_flux(&extended, m, k + margin_left - 1),
    ))
}

/// Sequential-only counterpart of [`ghost_cell_wide_divergence`], compiled
/// when the `parallel` feature is off.
#[cfg(not(feature = "parallel"))]
pub(crate) fn ghost_cell_wide_divergence(
    u: &DVector<f64>,
    dx: f64,
    margins: (usize, usize),
    edges: &GhostEdges<'_>,
    diag: (&'static str, &ComputeContext),
    face_flux: impl Fn(&DVector<f64>, usize, usize) -> f64,
) -> Result<DVector<f64>, OxiflowError> {
    let (context, ctx) = diag;
    let n = u.len();
    let margin_left = margins.0;
    let computed = edges.computed_cells(n, margins, context)?;
    let extended = ghost_padded_field(u, margins, edges, context, ctx)?;
    let extended = DVector::from_vec(extended);
    let m = extended.len();

    Ok(divergence_of_faces(n, computed, dx, |k| {
        face_flux(&extended, m, k + margin_left - 1)
    }))
}

// ── Tests ─────────────────────────────────────────────────────────────────────
//
// The dispatch mechanism is identical regardless of which consumer's
// face_flux is passed (WENO3/WENO5/LimitedFlux all delegate to these same
// three functions) — tested once here at the shared-helper level, mirroring
// operators::fd's own SEQ/PAR-driven correctness tests, rather than
// duplicated per consumer.

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;

    /// A threshold no test field ever reaches — forces the sequential path.
    const SEQ: usize = usize::MAX;
    /// A threshold every non-empty test field reaches — forces the Rayon
    /// path.
    const PAR: usize = 0;

    /// A representative wide-stencil face flux: reads a 3-point window
    /// `{i-1, i, i+1}` (mirroring WENO3's footprint) with fixed weights —
    /// enough to exercise the dispatch mechanism without needing real WENO
    /// or limiter math, which lives in `operators::weno`/`operators::limiters`.
    fn sample_face_flux(u: &DVector<f64>, n: usize, i: usize) -> f64 {
        0.3 * u[wrap(i, -1, n)] + 0.5 * u[i] + 0.2 * u[wrap(i, 1, n)]
    }

    #[derive(Debug)]
    struct FixedGhost(f64);

    impl RequiresContext for FixedGhost {
        fn required_variables(&self) -> Vec<crate::context::variable::ContextVariable> {
            vec![]
        }
    }

    impl crate::boundary::BoundaryCondition for FixedGhost {
        fn boundary_type(&self) -> crate::boundary::BoundaryType {
            crate::boundary::BoundaryType::Dirichlet
        }
        fn apply(
            &self,
            _values: &mut [f64],
            _ctx: &ComputeContext,
            _site: &crate::boundary::BoundarySite,
        ) -> Result<(), OxiflowError> {
            Ok(())
        }
        fn ghost_value(
            &self,
            _depth: usize,
            _interior_at_depth: f64,
            _node: &crate::mesh::BoundaryNode,
            _ctx: &ComputeContext,
        ) -> Option<f64> {
            Some(self.0)
        }
    }

    #[test]
    fn a_face_serves_the_two_cells_it_separates() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (n, dx) = (5_000, 0.3);
        let flux = |k: usize| (0.7 * k as f64).sin();
        for cells in [0..n, 1..n - 1, 3..n - 2, 7..8] {
            let nearest = |i: usize| i.clamp(cells.start, cells.end - 1);
            let expected = DVector::from_fn(n, |i, _| {
                let k = nearest(i);
                (flux(k + 1) - flux(k)) / dx
            });
            for threshold in [SEQ, PAR] {
                let calls = AtomicUsize::new(0);
                let div = divergence_of_faces(n, cells.clone(), dx, threshold, |k| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    flux(k)
                });
                assert_eq!(div, expected, "{cells:?}, threshold {threshold}");
                let (calls, once) = (calls.into_inner(), cells.len() + 1);
                if threshold == SEQ {
                    assert_eq!(calls, once, "{cells:?}");
                } else {
                    // One more at the start of each task, less than twice.
                    assert!(
                        (once..=2 * cells.len()).contains(&calls),
                        "{cells:?}: {calls}"
                    );
                }
            }
        }
    }

    #[test]
    fn periodic_wide_divergence_parallel_matches_sequential() {
        let u = DVector::from_vec((0..64).map(|i| (i as f64 * 0.1).sin()).collect());
        let seq = periodic_wide_divergence(&u, 0.1, 3, "test", SEQ, sample_face_flux).unwrap();
        let par = periodic_wide_divergence(&u, 0.1, 3, "test", PAR, sample_face_flux).unwrap();
        assert_eq!(seq, par);
    }

    #[test]
    fn truncated_wide_divergence_parallel_matches_sequential() {
        let u = DVector::from_vec((0..64).map(|i| (i as f64 * 0.1).sin()).collect());
        let seq = truncated_wide_divergence(&u, 0.1, 1, 1, "test", SEQ, sample_face_flux).unwrap();
        let par = truncated_wide_divergence(&u, 0.1, 1, 1, "test", PAR, sample_face_flux).unwrap();
        assert_eq!(seq, par);
    }

    #[test]
    fn ghost_cell_wide_divergence_parallel_matches_sequential() {
        let u = DVector::from_vec((0..64).map(|i| (i as f64 * 0.1).sin()).collect());
        let left_bc = FixedGhost(0.0);
        let right_bc = FixedGhost(0.0);
        let ctx = ComputeContext::new(0.0, 0.1);
        let grid = crate::mesh::UniformGrid1D::new(u.len(), 0.0, 1.0).unwrap();
        let edges = GhostEdges::new(&grid, (&left_bc, false, 1.0), (&right_bc, false, 1.0));
        let seq = ghost_cell_wide_divergence(
            &u,
            0.1,
            (1, 1),
            &edges,
            ("test", &ctx),
            SEQ,
            sample_face_flux,
        )
        .unwrap();
        let par = ghost_cell_wide_divergence(
            &u,
            0.1,
            (1, 1),
            &edges,
            ("test", &ctx),
            PAR,
            sample_face_flux,
        )
        .unwrap();
        assert_eq!(seq, par);
    }
}
