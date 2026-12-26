//! Lahar multi-field model, flux part: `ShallowLayerFlux`, the
//! `FluxDivergenceOperator` of the `(m, p, s)` system (Rusanov flux,
//! MinMod-limited MUSCL reconstruction).
//!
//! The operator closes its two ends with the boundary conditions of the
//! domain, which it reads in the context: see `ShallowLayerFlux::outer_face`.
//!
//! Single definition shared by `examples/lahar_multifield.rs`,
//! `examples/lahar_multifield_plot.rs`, `examples/lahar_lake_wave.rs`,
//! `tests/lahar_multifield_analytical.rs`, `benches/lahar_multifield.rs` and
//! `benches/orchestrator_phase1.rs`, each of which includes this file as a
//! module with `#[path]`. The model ([DQ-032](https://github.com/biface/oxiflow/issues/85), Woodhouse, Hogg & Phillips) is
//! documented in `examples/lahar_multifield.rs`.
//!
//! Requires `rsc/models/lahar_physics.rs` as a sibling module named
//! `lahar_physics`.

use super::lahar_physics::{layer_state, LaharPhysics, Layer, TRANSPORTED};
use oxiflow::{
    boundary::BoundaryData,
    context::{
        compute::ComputeContext, error::OxiflowError, value::ContextValue,
        variable::ContextVariable,
    },
    mesh::{BoundaryRegion, FaceSide, Mesh, UniformGrid1D},
    model::RequiresContext,
    operators::{limiters::Limiter, FluxDivergenceOperator},
};

// ── Flux operator ─────────────────────────────────────────────────────────────

/// `FluxDivergenceOperator` for the coupled `(m, p, s)` shallow-layer
/// system -- Rusanov numerical flux, MinMod-limited MUSCL reconstruction.
/// `b`'s own flux-divergence contribution is always zero (no spatial flux
/// term for bed elevation in the governing equations).
pub(crate) struct ShallowLayerFlux {
    pub(crate) physics: LaharPhysics,
    pub(crate) limiter: Limiter,
    /// Rayon dispatch threshold for the divergence loop (two
    /// [`ShallowLayerFlux::rusanov_face`] evaluations per node --
    /// primitives + physical flux each side) -- default measured for
    /// v0.10.0, see [`default_flux_parallel_threshold`]. Per-
    /// instance, not global ([DA-048](https://github.com/biface/oxiflow/issues/140) P1/P2/P3): this site's own coupling
    /// granularity (one node's flux touches only its immediate face
    /// neighbours) has nothing to do with `LaharSource`'s per-node cost
    /// profile, so each gets its own threshold rather than sharing one.
    #[cfg(feature = "parallel")]
    pub(crate) parallel_threshold: usize,
}

/// Measured: `benches/lahar_multifield.rs`'s `flux_dispatch_diagnostic`,
/// which times this operator's `apply` on a uniform synthetic flow, on the
/// design machine (12 logical cores) for v0.10.0 ([#214](https://github.com/biface/oxiflow/issues/214)), and measured
/// again once `apply` no longer checked the advective stability condition
/// itself ([#228](https://github.com/biface/oxiflow/issues/228)): parallel is 1.05x slower than sequential at
/// 10,000 nodes and 0.69x its time at 100,000, so the default sits at
/// 100,000. Each node reads and writes more memory than it computes, which
/// puts the crossover well beyond `LaharSource`'s.
#[cfg(feature = "parallel")]
pub(crate) fn default_flux_parallel_threshold() -> usize {
    100_000
}

impl ShallowLayerFlux {
    fn physical_flux(&self, m: f64, p: f64, s: f64, h: f64, u: f64, psi: f64) -> [f64; 3] {
        self.physics.physical_flux(m, p, s, h, u, psi)
    }

    /// `r = (b-a)/(c-b)`, epsilon-guarded -- reproduces
    /// `operators::limiters::ratio` (private there, so restated here
    /// rather than relying on visibility this example doesn't have).
    fn ratio(numer: f64, denom: f64) -> f64 {
        const EPS: f64 = 1.0e-12;
        if denom.abs() < EPS {
            0.0
        } else {
            numer / denom
        }
    }

    /// One MinMod-limited slope per cell, extrapolated to both edges --
    /// see `examples/lahar_multifield.rs`'s module doc for why this is
    /// simpler than `LimitedFlux`'s
    /// own velocity-direction-dependent window. Domain-edge cells (`i==0`
    /// or `i==n-1`) fall back to first order (no neighbour on one side).
    fn reconstruct(&self, col: &[f64], i: usize, n: usize) -> (f64, f64) {
        if i == 0 || i == n - 1 {
            return (col[i], col[i]);
        }
        let (a, b, c) = (col[i - 1], col[i], col[i + 1]);
        let r = Self::ratio(b - a, c - b);
        let slope = self.limiter.phi(r) * (c - b);
        (b - 0.5 * slope, b + 0.5 * slope)
    }

    fn rusanov_face(&self, left: [f64; 3], right: [f64; 3]) -> Result<[f64; 3], OxiflowError> {
        let (hl, ul, psil) = self.physics.primitives(left[0], left[1], left[2])?;
        let (hr, ur, psir) = self.physics.primitives(right[0], right[1], right[2])?;
        let fl = self.physical_flux(left[0], left[1], left[2], hl, ul, psil);
        let fr = self.physical_flux(right[0], right[1], right[2], hr, ur, psir);
        let s_max = self
            .physics
            .wave_speed(hl, ul)
            .max(self.physics.wave_speed(hr, ur));
        let mut face = [0.0; 3];
        for (k, entry) in face.iter_mut().enumerate() {
            *entry = 0.5 * (fl[k] + fr[k]) - 0.5 * s_max * (right[k] - left[k]);
        }
        Ok(face)
    }
}

impl RequiresContext for ShallowLayerFlux {
    fn required_variables(&self) -> Vec<ContextVariable> {
        // Constant rho_f/rho_s -- nothing to resolve from ComputeContext,
        // the "simple case" of DA-039 (same posture as FV/WENO).
        vec![]
    }
}

impl ShallowLayerFlux {
    /// Largest cell wave speed `|u| + √(g·h)` of `state`: the shallow-water
    /// eigenvalues, on the raw, unreconstructed cell values, a cheap upper
    /// bound. A NaN speed is kept, so that a non-finite state is not hidden
    /// behind a finite neighbour: the explicit integrators refuse it.
    fn max_cell_wave_speed(&self, layer: &Layer<'_>) -> Result<f64, OxiflowError> {
        let mut max_speed = 0.0_f64;
        for i in 0..layer.len() {
            let (h, u, _) = self
                .physics
                .primitives(layer.m[i], layer.p[i], layer.s[i])?;
            let speed = self.physics.wave_speed(h, u);
            if speed.is_nan() || speed > max_speed {
                max_speed = speed;
            }
        }
        Ok(max_speed)
    }

    /// Flux through the outer face of the end cell on `side`, whose values
    /// are `cell`, from what the domain declares there:
    ///
    /// - conditions that state data on `m`, `p` and `s`: the Rusanov flux
    ///   between the cell and a ghost cell, whose values are the mirror of
    ///   those of the cell through the condition of each field;
    /// - `Outflow` on the three fields: `None`, the end cell takes the
    ///   divergence of its neighbour, rather than an invented exterior value;
    /// - no condition, where an interface covers the end: zero, a coupling
    ///   operator supplies the whole exchange. The solver refuses an end with
    ///   neither.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` without the conditions of a domain
    /// in `ctx`, if only some of the fields have a condition or an outflow
    /// there, or if a condition gives no ghost value.
    fn outer_face(
        &self,
        cell: [f64; 3],
        side: FaceSide,
        dx: f64,
        ctx: &ComputeContext,
    ) -> Result<Option<[f64; 3]>, OxiflowError> {
        let region = BoundaryRegion::Face { axis: 0, side };
        let refuse = |message: &str| {
            Err(OxiflowError::PreconditionFailed {
                context: "ShallowLayerFlux",
                message: format!("on {region}, {message}"),
            })
        };
        let conditions = ctx.boundary_conditions()?;
        let mut stated = Vec::with_capacity(3);
        for name in TRANSPORTED {
            if let Some(sited) = conditions.on_component(&region, Some(name), 0) {
                stated.push(sited.data(ctx)?);
            }
        }
        if stated.is_empty() {
            return Ok(Some([0.0; 3]));
        }
        if stated.len() < 3 {
            return refuse("some of the transported fields have no condition");
        }
        if stated
            .iter()
            .all(|data| *data == Some(BoundaryData::Outflow))
        {
            return Ok(None);
        }
        let mut ghost = [0.0; 3];
        for ((ghost, inner), data) in ghost.iter_mut().zip(cell).zip(stated) {
            // The ghost cell is one spacing away, the face halfway.
            let Some(value) = data.and_then(|data| data.mirror(inner, dx)) else {
                return refuse("a condition gives no value outside the domain");
            };
            *ghost = value;
        }
        let (left, right) = if side == FaceSide::Lower {
            (ghost, cell)
        } else {
            (cell, ghost)
        };
        self.rusanov_face(left, right).map(Some)
    }
}

impl FluxDivergenceOperator for ShallowLayerFlux {
    type MeshType = UniformGrid1D;

    fn apply(
        &self,
        field: &ContextValue,
        mesh: &Self::MeshType,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let layer = Layer::of(field)?;
        let n = layer.len();
        if n < 3 {
            return Err(OxiflowError::InvalidDomain(format!(
                "ShallowLayerFlux requires at least 3 nodes, got {n}"
            )));
        }
        // No stability check here: the explicit integrators bound their
        // step from `max_wave_speed` (DA-073).
        let dx = mesh.characteristic_length();

        // Reconstructed left/right edge value per cell, per component.
        let mut left_edge = vec![[0.0_f64; 3]; n];
        let mut right_edge = vec![[0.0_f64; 3]; n];
        for (k, col) in [layer.m, layer.p, layer.s].into_iter().enumerate() {
            for i in 0..n {
                let (l, r) = self.reconstruct(col, i, n);
                left_edge[i][k] = l;
                right_edge[i][k] = r;
            }
        }

        // Real per-node cost here: two `rusanov_face` calls (each a
        // `primitives` solve + `physical_flux` evaluation per side) --
        // independent across `i`, reading only the already-computed
        // `left_edge`/`right_edge` immutably. Parallel results collected
        // into a `Vec` first, then copied sequentially into the fields,
        // each stored on its own.
        let compute_divergence = |i: usize| -> Result<[f64; 3], OxiflowError> {
            let right_face = self.rusanov_face(right_edge[i], left_edge[i + 1])?;
            let left_face = self.rusanov_face(right_edge[i - 1], left_edge[i])?;
            let mut d = [0.0; 3];
            for k in 0..3 {
                d[k] = (right_face[k] - left_face[k]) / dx;
            }
            Ok(d)
        };

        #[cfg(feature = "parallel")]
        let interior: Vec<[f64; 3]> = if (n - 2) >= self.parallel_threshold {
            use rayon::prelude::*;
            (1..n - 1)
                .into_par_iter()
                .map(compute_divergence)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (1..n - 1)
                .map(compute_divergence)
                .collect::<Result<Vec<_>, _>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let interior: Vec<[f64; 3]> = (1..n - 1)
            .map(compute_divergence)
            .collect::<Result<Vec<_>, _>>()?;

        // The end cells, updated by their inner face and by their outer one,
        // see `outer_face`. They are reconstructed at first order, so their
        // edge values are the cell values.
        let from_faces = |left: [f64; 3], right: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|k| (right[k] - left[k]) / dx)
        };
        let first = match self.outer_face(left_edge[0], FaceSide::Lower, dx, ctx)? {
            Some(outer) => from_faces(outer, self.rusanov_face(right_edge[0], left_edge[1])?),
            None => interior[0],
        };
        let last = match self.outer_face(right_edge[n - 1], FaceSide::Upper, dx, ctx)? {
            Some(outer) => from_faces(
                self.rusanov_face(right_edge[n - 2], left_edge[n - 1])?,
                outer,
            ),
            None => interior[n - 3],
        };

        let [mut m, mut p, mut s] = std::array::from_fn(|_| Vec::with_capacity(n));
        for [dm, dp, ds] in std::iter::once(first).chain(interior).chain([last]) {
            m.push(dm);
            p.push(dp);
            s.push(ds);
        }
        // Nothing transports the bed.
        Ok(layer_state([m, p, s, vec![0.0; n]]))
    }

    fn stencil_radius(&self) -> usize {
        1
    }

    fn max_wave_speed(
        &self,
        field: &ContextValue,
        _ctx: &ComputeContext,
    ) -> Result<f64, OxiflowError> {
        self.max_cell_wave_speed(&Layer::of(field)?)
    }
}
