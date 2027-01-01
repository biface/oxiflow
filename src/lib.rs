//! # oxiflow
//!
//! Generic numerical engine for transport, reaction, and diffusion problems.
//!
//! ## The canonical form
//!
//! Every problem solved by oxiflow is expressed as a conservation law or field
//! equation of the form:
//!
//! $$\frac{\partial u}{\partial t} + \nabla \cdot F(u, \nabla u) = S(u, \mathbf{x}, t)$$
//!
//! where:
//!
//! - **`u(x, t)`** — the primary field: concentration, temperature, velocity,
//!   pressure, magnetic flux density, or any other quantity that evolves in
//!   time and space.
//! - **`F(u, ∇u)`** — the flux tensor, which may combine:
//!   - *advective* flux `v·u` (transport by a flow field),
//!   - *diffusive* flux `-D·∇u` (Fick, Fourier, Darcy),
//!   - *dispersive* flux (higher-order spreading, e.g. in chromatography).
//! - **`S(u, x, t)`** — source or reaction term: chemical reactions, heat
//!   generation, gravity, electromagnetic forcing, adsorption isotherms.
//!
//! Second-order-in-time problems (`∂²u/∂t²`, structural dynamics, wave
//! propagation) are reduced to this form by introducing `v = ∂u/∂t` as a
//! second field component: the state `(u, v)` evolves as a first-order
//! system. No dedicated second-order integrator (RKN, Newmark-β, HHT-α) is
//! planned: order reduction is the retained approach ([DD-030](https://github.com/biface/oxiflow/issues/81)).
//!
//! ## Physical domains
//!
//! oxiflow covers any problem expressible as the canonical form above.
//!
//! | Domain | Primary field `u` | Reference example (J10) |
//! |---|---|---|
//! | Chromatographic transport | concentrations `cᵢ(z,t)` | `competitive_frontal_analysis` ([#174](https://github.com/biface/oxiflow/issues/174)) |
//! | Transient heat conduction | temperature `T(x,t)` | `heat_transfer_1d` ([#175](https://github.com/biface/oxiflow/issues/175)) |
//! | Reaction-diffusion | species `(u,v)` | `gray_scott_1d` ([#176](https://github.com/biface/oxiflow/issues/176)) |
//! | Viscous flow (Burgers) | velocity `u(x,t)` | `burgers_boundary_layer` ([#177](https://github.com/biface/oxiflow/issues/177)) |
//! | Porous media consolidation (Terzaghi) | excess pore pressure `u(z,t)` | `consolidation_1d` ([#178](https://github.com/biface/oxiflow/issues/178)) |
//! | Resistive magnetic diffusion | flux density `B` | `magnetic_diffusion_1d` (prototype, [#179](https://github.com/biface/oxiflow/issues/179)) |
//! | Shallow water (Saint-Venant) | depth `h`, momentum `hv` | `lahar_lake_wave` ([#180](https://github.com/biface/oxiflow/issues/180)) |
//!
//! Other problems of the canonical form are candidates without a reference
//! example yet: Darcy flow (water content `θ`), Nernst-Planck (ionic
//! concentrations `cᵢ`), structural dynamics (displacement `u`, velocity `v`,
//! through order reduction, [DD-030](https://github.com/biface/oxiflow/issues/81)).
//!
//! For full equations, physical derivations, and numerical details,
//! see the **[project wiki](https://github.com/biface/oxiflow/wiki)**.
//!
//! ## Numerical structure
//!
//! In each domain above, `u` changes physical meaning, but the engine abstraction
//! is identical:
//!
//! | Physical concept | Engine abstraction |
//! |---|---|
//! | Field `u(x,t)` | `ContextValue::ScalarField` / `VectorField` |
//! | Spatial domain | `Mesh` (INV-1) — `UniformGrid1D` (J1), FEM (J11) |
//! | Flux F, source S | `PhysicalModel::compute_physics(u, ctx)` |
//! | Auxiliary quantities | `ComputeContext` ← `ContextCalculator` chain |
//! | Time integration | `Solver` — Euler, RK4, … (J4) |
//! | Boundary conditions | `BoundaryCondition: RequiresContext` (J2) |
//! | Multi-domain coupling | `CouplingOperator` (INV-3, J3) |
//! | Spatial operators | `DiscreteOperator<M: Mesh>` (INV-2, J5) |
//!
//! ## Architecture — WHAT / HOW separation
//!
//! Three strictly separated responsibilities:
//!
//! | Type | Pole | Role |
//! |---|---|---|
//! | [`solver::Scenario`] | WHAT | Declares the problem: model, mesh, domains, BCs |
//! | [`solver::SolverConfiguration`] | HOW | Configures solving: integrator, step control, calculators |
//! | [`solver::Solver`] | Execution | Orchestrates the time integration loop |
//!
//! The engine enforces a **contractual execution order** at each evaluation of
//! `du/dt`, which an integrator needs once or several times per step
//! ([DD-070](https://github.com/biface/oxiflow/issues/200)):
//!
//! 1. The calculators the boundary conditions require populate
//!    [`context::ComputeContext`]
//! 2. The boundary conditions are applied to the state
//! 3. The calculators the model reads complete the context, from the
//!    constrained state
//! 4. [`model::PhysicalModel::compute_physics`] computes `du/dt`, set to zero
//!    at the nodes the conditions hold
//!
//! The integrator then advances the state by `dt`, and the conditions are
//! applied to the result before it is checked and saved. [`solver`] gives the
//! full contract.
//!
//! ## Modules
//!
//! - [`context`]   — [`context::ContextVariable`], [`context::ContextValue`],
//!   [`context::OxiflowError`], [`context::ComputeContext`], [`context::ContextCalculator`]
//! - [`discretization`] — [`discretization::Discretization`], where the unknowns of a
//!   field live, ancestor of `Mesh`
//! - [`expression`] — [`expression::Expression`], a function of position and time
//!   written as data
//! - [`mesh`]      — [`mesh::Mesh`] trait (INV-1) and [`mesh::UniformGrid1D`] (J1)
//! - [`model`]     — [`model::RequiresContext`] and [`model::PhysicalModel`]
//! - [`solver`]    — [`solver::Scenario`], [`solver::SolverConfiguration`],
//!   [`solver::Solver`], [`solver::SimulationResult`]
//! - [`boundary`]  — `BoundaryCondition` trait (J2)
//! - [`operators`] — `DiscreteOperator<M: Mesh>` (INV-2, J5)
//! - [`coupling`]  — `CouplingOperator` (INV-3, J3)
//!
//! ## FEM invariants — forward compatibility
//!
//! All abstractions from v0.1 are designed to extend naturally to FEM from
//! v0.11.0 (J11) without any breaking change on existing code.
//!
//! | Invariant | Guarantee | Active from |
//! |---|---|---|
//! | INV-1 | No `dx`/`nx` in public API — all spatial access via [`mesh::Mesh`] | v0.1.0 |
//! | INV-2 | Integrators decoupled from spatial scheme via `DiscreteOperator<M>` | v0.5.0 |
//! | INV-3 | Inter-domain coupling only via `CouplingOperator` | v0.3.0 |
//! | INV-4 | All public traits object-safe — external crates can implement them | v0.30.0 ([DA-017](https://github.com/biface/oxiflow/issues/17)) |
//!
//! ## Getting started (J1)
//!
//! ```rust
//! use nalgebra::DVector;
//! use oxiflow::{
//!     context::{ComputeContext, ContextValue, ContextVariable, OxiflowError},
//!     mesh::{Mesh, UniformGrid1D},
//!     model::{PhysicalModel, RequiresContext},
//!     solver::{methods::ForwardEulerSolver, IntegratorKind, Scenario, Solver,
//!              SolverConfiguration, StepControl, TimeConfiguration},
//! };
//!
//! // 1. Declare the physical model: du/dt = -u
//! struct MyModel;
//! impl RequiresContext for MyModel {
//!     fn required_variables(&self) -> Vec<ContextVariable> {
//!         vec![ContextVariable::Time]
//!     }
//! }
//! impl PhysicalModel for MyModel {
//!     fn compute_physics(
//!         &self,
//!         state: &ContextValue,
//!         _ctx: &ComputeContext,
//!     ) -> Result<ContextValue, OxiflowError> {
//!         Ok(ContextValue::ScalarField(-state.as_scalar_field()?.clone()))
//!     }
//!     fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
//!         ContextValue::ScalarField(DVector::from_element(mesh.n_dof(), 1.0))
//!     }
//!     fn name(&self) -> &str {
//!         "my_model"
//!     }
//! }
//!
//! // 2. Declare the problem (WHAT)
//! let mesh = UniformGrid1D::new(100, 0.0, 1.0)?;
//! let scenario = Scenario::single(Box::new(MyModel), Box::new(mesh));
//!
//! // 3. Configure solving (HOW)
//! let config = SolverConfiguration::new(
//!     TimeConfiguration::new(1.0, StepControl::Fixed { dt: 0.1 }),
//!     IntegratorKind::Euler,
//! );
//!
//! // 4. Solve
//! let result = ForwardEulerSolver.solve(&scenario, &config)?;
//! assert_eq!(result.states.len(), result.times.len());
//! # Ok::<(), OxiflowError>(())
//! ```

pub mod boundary;
pub mod context;
pub mod coupling;
pub mod discretization;
pub mod expression;
pub mod mesh;
pub mod model;
pub mod operators;
pub mod solver;

#[cfg(test)]
mod tests {
    #[test]
    fn placeholder() {}
}
