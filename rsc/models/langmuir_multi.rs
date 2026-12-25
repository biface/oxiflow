//! Multi-compound Langmuir model (competitive adsorption in liquid
//! chromatography), ported from chrom-rs's `LangmuirMulti`, with its
//! `ascorbic_erythorbic` reference parameters.
//!
//! Single definition shared by `examples/langmuir_multi.rs`,
//! `examples/langmuir_multi_plot.rs`, `examples/competitive_frontal_analysis.rs`,
//! `tests/langmuir_multi_reference.rs`, `benches/langmuir_multi.rs` and
//! `benches/orchestrator_phase1.rs`, each of which includes this file as a
//! module with `#[path]`. The model
//! equations and the validation levels are documented in
//! `examples/langmuir_multi.rs`.
//!
//! The column is shared with it: its length, its grid for a given node
//! count, the backward-gradient calculators the model reads, and the domain
//! that feeds it at its inlet (`column_domain`).
//! So is the reference scenario of `examples/langmuir_multi.rs` (100 nodes,
//! 4000 steps over 800 s), which the test and the benchmark run as well.
//! `competitive_frontal_analysis` keeps its own node count, time span and
//! integrator.
//!
//! With the `parallel` feature, `gradient_calculators` takes an
//! `internal_threshold: Option<usize>`: `None` keeps the calculators'
//! default dispatch threshold, `Some(t)` sets it to `t`.

use std::sync::Arc;

use nalgebra::{DMatrix, DVector};
use oxiflow::{
    boundary::{InjectionInlet, Outflow, TemporalInjection},
    context::{
        calculators::{FDGradientCalculator, FDScheme},
        compute::ComputeContext,
        error::OxiflowError,
        value::ContextValue,
        variable::ContextVariable,
        ContextCalculator, Operand, PhysicalQuantity,
    },
    mesh::{Mesh, UniformGrid1D},
    model::{
        traits::{PhysicalModel, RequiresContext},
        FieldDefinition, FieldRank,
    },
    solver::{
        config::{StepControl, TimeConfiguration},
        scenario::{Domain, DomainId},
    },
};

// ── Column and reference scenario ─────────────────────────────────────────

/// Length of the `ascorbic_erythorbic` column (m).
pub(crate) const COLUMN_LENGTH: f64 = 0.25;

/// Nodes of the reference scenario, both ends included.
// Not used by `competitive_frontal_analysis`, which has its own scenario.
#[allow(dead_code)]
pub(crate) const N_POINTS: usize = 100;
/// Time span of the reference scenario (s).
// Not used by `competitive_frontal_analysis`, which has its own scenario.
#[allow(dead_code)]
pub(crate) const TOTAL_TIME: f64 = 800.0;
/// Fixed steps of the reference scenario.
// Not used by `competitive_frontal_analysis`, which has its own scenario.
#[allow(dead_code)]
pub(crate) const N_STEPS: usize = 4000;

/// The reference time configuration: `N_STEPS` fixed steps up to
/// `TOTAL_TIME`.
// Not used by `competitive_frontal_analysis`, which has its own scenario.
#[allow(dead_code)]
pub(crate) fn reference_time() -> TimeConfiguration {
    TimeConfiguration::new(
        TOTAL_TIME,
        StepControl::Fixed {
            dt: TOTAL_TIME / N_STEPS as f64,
        },
    )
}

/// The column grid of `n_points` nodes over `[0, COLUMN_LENGTH]`.
pub(crate) fn column_grid(n_points: usize) -> Result<UniformGrid1D, OxiflowError> {
    UniformGrid1D::new(n_points, 0.0, COLUMN_LENGTH)
}

/// Feed of the `ascorbic_erythorbic` reference case: a rectangular
/// injection of 0.001 mol/L over `[0, 0.4]` s.
// Not used by `competitive_frontal_analysis`, which has its own feed.
#[allow(dead_code)]
pub(crate) fn reference_feed() -> TemporalInjection {
    TemporalInjection::Rectangle {
        start: 0.0,
        end: 0.4,
        concentration: 0.001,
    }
}

/// The column of `n_points` nodes: the fluid enters at `x_min` with every
/// species at the concentration `feed`, and leaves freely at `x_max`.
///
/// The inlet is an `InjectionInlet`, not a `Dirichlet`: `feed` is the
/// concentration one spacing upstream of node 0, which stays an unknown.
/// Each node then carries a cell of width `dz`, over which the scheme
/// conserves the solute.
pub(crate) fn column_domain(
    id: impl Into<DomainId>,
    model: LangmuirMulti,
    n_points: usize,
    feed: TemporalInjection,
) -> Result<Domain, OxiflowError> {
    let mesh = column_grid(n_points)?;
    let inlet = InjectionInlet::new(feed).on(mesh.region("x_min")?);
    let outlet = Outflow::new(mesh.region("x_max")?);
    Ok(Domain::new(id, Box::new(model), Box::new(mesh))
        .with_boundary_conditions(vec![Box::new(inlet), Box::new(outlet)]))
}

/// One backward-difference gradient calculator per species, on the column
/// grid of `n_points` nodes: the derivative of each component that
/// `LangmuirMulti` requires.
pub(crate) fn gradient_calculators(
    n_points: usize,
    n_species: usize,
    #[cfg(feature = "parallel")] internal_threshold: Option<usize>,
) -> Result<Vec<Box<dyn ContextCalculator>>, OxiflowError> {
    (0..n_species)
        .map(|species| {
            let mesh: Arc<dyn Mesh> = Arc::new(column_grid(n_points)?);
            let calculator = FDGradientCalculator::new(mesh, 0, Some(species), FDScheme::Backward);
            #[cfg(feature = "parallel")]
            let calculator = match internal_threshold {
                Some(threshold) => calculator.with_parallel_threshold(threshold),
                None => calculator,
            };
            Ok(Box::new(calculator) as Box<dyn ContextCalculator>)
        })
        .collect()
}

// ── Model ─────────────────────────────────────────────────────────────────

/// One adsorbing species' physical parameters.
pub(crate) struct SpeciesParams {
    pub(crate) lambda: f64,
    pub(crate) langmuir_k: f64,
    pub(crate) port_number: f64,
}

/// `dC/dt = -(I + Fe*M)^-1 * ue * dC/dz`, per spatial node. The model
/// knows neither its feed nor its grid: both reach it through the
/// gradients.
pub(crate) struct LangmuirMulti {
    pub(crate) species: Vec<SpeciesParams>,
    pub(crate) porosity: f64,
    pub(crate) velocity: f64,
    /// Rayon dispatch threshold for the per-node loop (jacobian assembly
    /// plus an n_species x n_species LU solve, plus a fresh heap
    /// allocation for the jacobian on every row) -- the real cost site
    /// for this model, unlike [#136](https://github.com/biface/oxiflow/issues/136)/[#137](https://github.com/biface/oxiflow/issues/137) where a single calculator call
    /// dominated. Measured: `benches/langmuir_multi.rs`'s
    /// `row_dispatch_diagnostic` puts the real crossover between n=100
    /// and n=1,000 -- see [`default_parallel_threshold`]'s own docs for
    /// the numbers.
    #[cfg(feature = "parallel")]
    pub(crate) parallel_threshold: usize,
}

/// Measured: `benches/langmuir_multi.rs`'s `row_dispatch_diagnostic`,
/// which times this model's `compute_physics`, shows the crossover between
/// n=100 (1.42x slower) and n=1,000 (0.65x the sequential time) on the
/// design machine (12 logical cores), in the reference run for v0.10.0
/// ([#214](https://github.com/biface/oxiflow/issues/214)); the win grows past it (0.35x by n=10,000). One call of 1,000
/// rows lasts about 135 µs sequentially, the order from which loops limited
/// by arithmetic pay. The default holds under `MultiDomainOrchestrator`
/// too: with the orchestrator sequential, explicit Euler steps on 1,000 and
/// 4,000-node columns ran in 0.51x to 0.73x the time with this loop at its
/// default than forced sequential. Abaques:
/// <https://github.com/biface/oxiflow/wiki/Dispatch-abaques>.
#[cfg(feature = "parallel")]
pub(crate) fn default_parallel_threshold() -> usize {
    1_000
}

impl LangmuirMulti {
    pub(crate) fn n_species(&self) -> usize {
        self.species.len()
    }

    fn fe(&self) -> f64 {
        (1.0 - self.porosity) / self.porosity
    }

    fn ue(&self) -> f64 {
        self.velocity / self.porosity
    }

    fn n_bar(&self, i: usize) -> f64 {
        (1.0 - self.porosity) * self.species[i].port_number
    }

    /// Jacobian `M = dC_bar/dC` at local concentration row `c` -- exact
    /// port of chrom-rs's `LangmuirMulti::jacobian`.
    fn jacobian(&self, c: &[f64]) -> DMatrix<f64> {
        let n = self.n_species();
        let sum_kc: f64 = self
            .species
            .iter()
            .zip(c)
            .map(|(sp, &ci)| sp.langmuir_k * ci)
            .sum();
        let denom = 1.0 + sum_kc;
        let denom2 = denom * denom;

        let mut m = DMatrix::zeros(n, n);
        for i in 0..n {
            let ki = self.species[i].langmuir_k;
            let ni = self.n_bar(i);
            for j in 0..n {
                m[(i, j)] = if i == j {
                    self.species[i].lambda + ni * ki * (denom - ki * c[i]) / denom2
                } else {
                    let kj = self.species[j].langmuir_k;
                    -ni * ki * kj * c[i] / denom2
                };
            }
        }
        m
    }

    /// Analytical dilute-limit retention time -- see the module docs of
    /// `examples/langmuir_multi.rs`.
    // Used by the examples and the reference test, not by the benchmark,
    // which only times the solver: unused in that one target.
    #[allow(dead_code)]
    pub(crate) fn retention_time(&self, i: usize, column_length: f64) -> f64 {
        let t0 = column_length / self.ue();
        let ka0 = self.species[i].lambda + self.n_bar(i) * self.species[i].langmuir_k;
        t0 * (1.0 + self.fe() * ka0)
    }
}

impl RequiresContext for LangmuirMulti {
    fn required_variables(&self) -> Vec<ContextVariable> {
        (0..self.n_species())
            .map(|i| ContextVariable::partial_of(Operand::component(i), 0))
            .collect()
    }
}

impl PhysicalModel for LangmuirMulti {
    /// The mobile-phase concentrations (mol/L), one component per species.
    fn fields(&self) -> Vec<FieldDefinition> {
        vec![FieldDefinition::new(
            "mobile_phase",
            PhysicalQuantity::concentration(),
            FieldRank::Components(self.n_species()),
        )]
    }

    fn compute_physics(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let c = state.as_vector_field()?;
        let n_points = c.nrows();
        let n_species = self.n_species();

        // One gradient per species, the feed included at the inlet node.
        let mut gradients: Vec<&DVector<f64>> = Vec::with_capacity(n_species);
        for i in 0..n_species {
            let var = ContextVariable::partial_of(Operand::component(i), 0);
            gradients.push(ctx.external(var)?.as_scalar_field()?);
        }

        let fe = self.fe();
        let ue = self.ue();
        let identity = DMatrix::<f64>::identity(n_species, n_species);

        // Per-row computation, independent across rows -- reads only
        // c/gradients/species (all shared, immutable), writes nothing
        // shared. Real cost site for this model (jacobian assembly + an
        // n_species x n_species LU solve per row), unlike diffusion_1d/
        // viscous_burgers where a single calculator call dominated.
        let compute_row = |row: usize| -> Vec<f64> {
            let c_row: Vec<f64> = (0..n_species).map(|j| c[(row, j)]).collect();
            let m = self.jacobian(&c_row);
            let lhs: DMatrix<f64> = &identity + m.scale(fe);

            let rhs = DVector::from_fn(n_species, |j, _| ue * gradients[j][row]);

            // Falls back to the identity propagation (dC/dt = -ue*dC/dz,
            // pure advection) if (I + Fe*M) is singular -- same posture
            // chrom-rs documents for its own inverse_propagation: "the
            // caller falls back to the identity matrix" on a singular
            // system, a physically pathological case this reference
            // scenario never actually reaches.
            let x = lhs.clone().lu().solve(&rhs).unwrap_or_else(|| rhs.clone());
            x.iter().map(|&xj| -xj).collect()
        };

        #[cfg(feature = "parallel")]
        let rows: Vec<Vec<f64>> = if n_points >= self.parallel_threshold {
            use rayon::prelude::*;
            (0..n_points).into_par_iter().map(compute_row).collect()
        } else {
            (0..n_points).map(compute_row).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<Vec<f64>> = (0..n_points).map(compute_row).collect();

        // Sequential assembly into the column-major DMatrix VectorField
        // needs: unlike #144's sites, this pass is proportionally
        // negligible here -- per-row cost (jacobian assembly + an LU
        // solve) is far heavier than a plain copy, so this is not the
        // same "double pass erases the parallel benefit" defect fixed
        // there, just an unavoidable consequence of DMatrix's column-major
        // storage not lining up with row-wise parallel results.
        let mut dc_dt = DMatrix::zeros(n_points, n_species);
        for (row, row_result) in rows.into_iter().enumerate() {
            for (j, val) in row_result.into_iter().enumerate() {
                dc_dt[(row, j)] = val;
            }
        }

        Ok(ContextValue::VectorField(dc_dt))
    }

    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        // The column starts empty at t=0 -- concentration enters only
        // through the inlet condition as time advances.
        ContextValue::VectorField(DMatrix::zeros(mesh.n_dof(), self.n_species()))
    }

    fn name(&self) -> &str {
        "langmuir_multi"
    }
}

/// The `ascorbic_erythorbic` column and isotherm, two species, shared by
/// every consumer.
pub(crate) fn make_model() -> LangmuirMulti {
    LangmuirMulti {
        species: vec![
            SpeciesParams {
                lambda: 1.0,
                langmuir_k: 1.1,
                port_number: 2.0,
            },
            SpeciesParams {
                lambda: 1.0,
                langmuir_k: 1.7,
                port_number: 2.0,
            },
        ],
        porosity: 0.4,
        velocity: 0.001,
        #[cfg(feature = "parallel")]
        parallel_threshold: default_parallel_threshold(),
    }
}
