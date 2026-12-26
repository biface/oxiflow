//! # Module `solver`
//!
//! Numerical solving orchestration — WHAT/HOW separation (issue [#32](https://github.com/biface/oxiflow/issues/32)).
//!
//! ## Responsibilities
//!
//! | Type | Role |
//! |---|---|
//! | [`scenario::Scenario`] | Declares the problem (WHAT) |
//! | [`config::SolverConfiguration`] | Configures solving (HOW) |
//! | [`Solver`] | Orchestrates execution |
//!
//! ## Contractual execution order
//!
//! `Solver::solve()` implementations must follow this order at each derivative
//! evaluation ([DD-070](https://github.com/biface/oxiflow/issues/200)):
//!
//! 1. **Calculators required by the boundary conditions** — populate
//!    `ComputeContext` with the variables the conditions require (with their
//!    dependencies), in chain order
//! 2. **Boundary conditions** — apply to state using `ctx` (J2)
//! 3. **Calculators the model reads** — complete `ComputeContext` from the
//!    constrained state, in chain order
//! 4. **`compute_physics`** — compute `du/dt` from state + context, then set
//!    it to zero at the nodes the conditions declare
//! 5. **Integrate** — advance state by `dt`
//!
//! A calculator that neither the conditions nor the model declare to read,
//! directly or through another one, does not run.
//!
//! The boundary conditions are also applied to the initial state and to the
//! state at the end of each step, before it is checked and saved.
//!
//! This order is a contract, not a convention. Deviating from it produces
//! silently incorrect results.

pub mod chain;
pub mod config;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod initialisation;
pub mod linear;
pub mod methods;
pub mod orchestrator;
#[cfg(feature = "parallel")]
pub mod parallel;
pub mod prepared;
pub mod scenario;
pub mod snapshot;
#[cfg(feature = "sparse")]
pub mod sparse;
#[cfg(feature = "sparse")]
pub mod spec;
#[cfg(feature = "vtk")]
mod vtk;

pub use config::{IntegratorKind, SolverConfiguration, StepControl, TimeConfiguration};
pub use prepared::PreparedDomain;
pub use scenario::{Domain, DomainId, DomainSpec, Scenario};
pub use snapshot::SimulationSnapshot;
#[cfg(feature = "sparse")]
pub use spec::IntegratorSpec;

use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;

// ── SimulationResult ──────────────────────────────────────────────────────────

/// Result of a completed simulation.
///
/// `states` and `times` have the same length. The save frequency is controlled
/// by `SolverConfiguration::time.save_every`.
///
/// # Examples
///
/// ```rust
/// use oxiflow::mesh::UniformGrid1D;
/// use oxiflow::solver::methods::ForwardEulerSolver;
/// use oxiflow::solver::{IntegratorKind, Scenario, SimulationResult, Solver,
///                       SolverConfiguration, StepControl, TimeConfiguration};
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
/// // `SimulationResult` is `#[non_exhaustive]`: it is obtained from a solver,
/// // not built by hand.
/// let scenario = Scenario::single(Box::new(Decay), Box::new(UniformGrid1D::new(10, 0.0, 1.0)?));
/// let config = SolverConfiguration::new(
///     TimeConfiguration::new(1.0, StepControl::Fixed { dt: 0.1 }),
///     IntegratorKind::Euler,
/// );
/// let result: SimulationResult = ForwardEulerSolver.solve(&scenario, &config)?;
/// assert_eq!(result.states.len(), result.times.len());
/// assert_eq!(result.times[0], 0.0);
/// # Ok::<(), OxiflowError>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimulationResult {
    /// Saved field states at each recorded time.
    pub states: Vec<ContextValue>,
    /// Simulation times corresponding to each saved state.
    pub times: Vec<f64>,
    /// Total number of time steps taken (may be larger than `states.len()`
    /// if `save_every > 1`).
    pub n_steps: usize,
    /// Solver metadata: timing, rejected steps, convergence info.
    ///
    /// Keys follow the convention `"solver.<key>"` (e.g. `"solver.rejected_steps"`).
    /// Filled by `DoPri45Solver` (`solver.accepted_steps`,
    /// `solver.rejected_steps`, `solver.cfl_limited_steps`); empty for the
    /// fixed-step integrators.
    pub metadata: std::collections::HashMap<String, f64>,
}

impl SimulationResult {
    /// Returns the number of saved states.
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// Returns `true` if no states were saved.
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Returns the final simulation time.
    pub fn t_final(&self) -> Option<f64> {
        self.times.last().copied()
    }

    /// Writes the **final** saved state to an XML VTK unstructured grid
    /// (`.vtu`), for visualisation in ParaView/VisIt ([DT-027](https://github.com/biface/oxiflow/issues/75), issue [#78](https://github.com/biface/oxiflow/issues/78)).
    ///
    /// The nodes of `mesh` are the points of the file, with zeros below 3D
    /// for the three components VTK requires. Its cells follow the mesh:
    ///
    /// | Mesh | Cells |
    /// |---|---|
    /// | 1D | segments between consecutive nodes |
    /// | [`UnstructuredMesh2D`](crate::mesh::UnstructuredMesh2D) | triangles |
    /// | [`TetrahedralMesh3D`](crate::mesh::TetrahedralMesh3D) | tetrahedra |
    ///
    /// The mesh is a `dyn Mesh`: one implemented outside the crate gives its
    /// elements through
    /// [`Mesh::as_finite_elements`](crate::mesh::Mesh::as_finite_elements).
    /// The structured grid in 2D and 3D comes with v0.11.5
    /// ([#257](https://github.com/biface/oxiflow/issues/257)).
    ///
    /// The state is written as point data, one scalar `Float64` array per
    /// component. A result holds values only, hence generic names:
    ///
    /// | Final state | Point-data arrays |
    /// |---|---|
    /// | `ScalarField` (n values) | `field` |
    /// | `VectorField` (n × d) | `field_0`, `field_1`, …, `field_{d-1}` (column `c` → `field_c`) |
    /// | `Fields` | those of each field `k`, with `field_k` in place of `field` |
    ///
    /// As a state, a `VectorField` holds d unknowns per node (several
    /// species, several physical fields), with d unrelated to the mesh
    /// dimension: a 1D two-species model has d = 2. One array per component
    /// gives each its own colour map and range in ParaView, where a single
    /// `NumberOfComponents = d` array would be shown as a geometric vector
    /// (magnitude by default). The first array is declared as the
    /// active scalars (`<PointData Scalars="…">`).
    ///
    /// The file is UTF-8 XML; data arrays use VTK's inline `binary` format
    /// (little-endian bytes, base64-encoded, `UInt64` size header), so every
    /// `f64` is stored bit for bit — NaN and infinities included, which lets
    /// a diverged state be inspected in ParaView. It is written by the crate
    /// itself, with no third-party VTK dependency ([#191](https://github.com/biface/oxiflow/issues/191)).
    ///
    /// Exports the last entry of `states` only — not the full time series.
    ///
    /// Requires the `vtk` feature.
    ///
    /// # Errors
    ///
    /// Returns [`OxiflowError::Persistence`], before the file is created, if:
    ///
    /// - `states` is empty;
    /// - `mesh` has no node, is in 2D or 3D and lists no element, or lists an
    ///   element that is not a segment, a triangle or a tetrahedron of its
    ///   nodes;
    /// - a field is neither a `ScalarField` nor a `VectorField`, has no
    ///   component, or does not have one row per node of `mesh`.
    ///
    /// The same error if the file cannot be created or written.
    #[cfg(feature = "vtk")]
    pub fn write_vtk(
        &self,
        mesh: &dyn crate::mesh::Mesh,
        path: &std::path::Path,
    ) -> Result<(), OxiflowError> {
        vtk::write_nodal_state(self.states.last(), mesh, path)
    }
}

// ── Solver trait ──────────────────────────────────────────────────────────────

/// Orchestrates the time integration loop.
///
/// Implementations receive a `Scenario` (WHAT) and a `SolverConfiguration`
/// (HOW) and execute the contractual loop until `t_end`.
///
/// `Solver` implementations must:
/// - Verify `scenario.n_domains() == 1`
/// - Build the calculator chain via `chain::build_calculator_chain()`
/// - Follow the contractual execution order
///
/// `Solver` is deliberately kept single-domain ([DA-031](https://github.com/biface/oxiflow/issues/82)) — coupled
/// multi-domain scenarios go through [`orchestrator::MultiDomainOrchestrator`]
/// instead, which drives one [`methods::SteppableSolver`] per domain and
/// invokes `CouplingOperator`s between steps. This keeps each domain free
/// to use a different integrator, and leaves `Solver`/`SimulationResult`
/// unchanged for the well-tested single-domain path.
///
/// # Object safety
///
/// This trait is object-safe to support INV-4 (plugin-safe API, v0.30.0 / J30, [DA-017](https://github.com/biface/oxiflow/issues/17)).
pub trait Solver: Send + Sync {
    /// Runs the simulation and returns the collected states.
    fn solve(
        &self,
        scenario: &Scenario,
        config: &SolverConfiguration,
    ) -> Result<SimulationResult, OxiflowError>;

    /// Completes the initial `state` of `domain` with what this integrator
    /// needs, at time `t`: the last part of the
    /// [`initialisation`], run once, before the boundary
    /// conditions are applied.
    ///
    /// The default is that of an integrator of ordinary differential
    /// equations: nothing to complete, and a model that defines an
    /// [algebraic field](crate::model::Evolution::Algebraic) is refused. An
    /// integrator of differential-algebraic systems computes here the values
    /// of these fields that satisfy their constraints
    /// ([DD-056](https://github.com/biface/oxiflow/issues/158)).
    ///
    /// # Errors
    ///
    /// By default, `OxiflowError::InvalidDomain`, naming the domain and the
    /// field, for an algebraic field.
    fn complete_initial_state(
        &self,
        domain: &Domain,
        state: &mut ContextValue,
        t: f64,
    ) -> Result<(), OxiflowError> {
        let _ = (state, t);
        initialisation::refuse_algebraic_fields(domain)
    }

    /// Called automatically right before a divergence-class error is
    /// returned, with a [`SimulationSnapshot`] capturing the state at the
    /// point of failure ([DT-025](https://github.com/biface/oxiflow/issues/66) Option B, issue [#71](https://github.com/biface/oxiflow/issues/71)). Two distinct
    /// failure modes are routed through this hook:
    ///
    /// - [`OxiflowError::SolverDivergence`] — a non-finite value appeared
    ///   in the field itself (checked after every step by
    ///   [`methods`]'s internal finiteness check).
    /// - [`OxiflowError::NewtonNotConverged`] — the iterated Newton
    ///   solver ([`methods::newton`]) exhausted its iteration budget
    ///   without satisfying its convergence criterion ([DD-044](https://github.com/biface/oxiflow/issues/109), v0.7.0).
    ///   This is a failure of the *nonlinear correction* to converge, not
    ///   necessarily a non-finite state — the last iterate may still be
    ///   finite, just not accepted as converged.
    ///
    /// Both cases reuse the same [`SimulationSnapshot`] checkpoint
    /// infrastructure; implementations that override this hook to
    /// persist or log should not assume the snapshot's `error` field
    /// always describes a non-finite value.
    ///
    /// Default implementation is a no-op — override to persist (e.g. via
    /// `snapshot::write_snapshot`, `serde` feature) or log. There is no `checkpoint()`
    /// counterpart on this trait; see the [`snapshot`] module docs for why
    /// explicit checkpoints are constructed directly by caller code instead.
    fn on_divergence(&self, snapshot: &snapshot::SimulationSnapshot) {
        let _ = snapshot;
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DVector;

    #[test]
    fn simulation_result_len() {
        let r = SimulationResult {
            states: vec![ContextValue::ScalarField(DVector::from_element(5, 0.0))],
            times: vec![1.0],
            n_steps: 10,
            metadata: std::collections::HashMap::new(),
        };
        assert_eq!(r.len(), 1);
        assert!(!r.is_empty());
    }

    #[test]
    fn simulation_result_t_final() {
        let r = SimulationResult {
            states: vec![
                ContextValue::ScalarField(DVector::from_element(5, 0.0)),
                ContextValue::ScalarField(DVector::from_element(5, 1.0)),
            ],
            times: vec![0.0, 1.0],
            n_steps: 2,
            metadata: std::collections::HashMap::new(),
        };
        assert_eq!(r.t_final(), Some(1.0));
    }

    #[test]
    fn empty_result() {
        let r = SimulationResult {
            states: vec![],
            times: vec![],
            n_steps: 0,
            metadata: std::collections::HashMap::new(),
        };
        assert!(r.is_empty());
        assert_eq!(r.t_final(), None);
    }

    #[test]
    fn solver_is_object_safe() {
        fn assert_object_safe<T: Solver + ?Sized>() {}
        assert_object_safe::<dyn Solver>();
    }
}
