//! Viscous Burgers model `du/dt + u*du/dx = nu*d2u/dx2`, with its exact
//! traveling-shock solution.
//!
//! Single definition shared by `examples/viscous_burgers.rs`,
//! `examples/viscous_burgers_plot.rs`, the boundary-layer scenario
//! `rsc/models/burgers_boundary_layer.rs` (its example, plot and
//! animation), `tests/viscous_burgers_analytical.rs` and
//! `benches/viscous_burgers.rs`, each of which includes this file as a
//! module with `#[path]`. The physics, the Cole-Hopf exact solution and its
//! finite-domain caveat are documented in `examples/viscous_burgers.rs`.
//! Scenario constants (mesh size, domain, end time) stay in each consumer.
//!
//! The model defines one field, the velocity, of rank `Vector`: a
//! `VectorField` with one column on a 1D grid, read with [`velocity`]. It is
//! transported, so that each consumer declares what holds at the ends of its
//! grid: [`open_line`] leaves them open.

use std::sync::Arc;

use nalgebra::{DMatrix, DVectorView};
use oxiflow::{
    boundary::Outflow,
    context::{
        calculators::{FDGradientCalculator, FDLaplacianCalculator, FDScheme},
        compute::ComputeContext,
        error::OxiflowError,
        quantity::PhysicalQuantity,
        value::ContextValue,
        variable::ContextVariable,
        ContextCalculator, Operand,
    },
    mesh::{BoundaryRegion, Mesh},
    model::{
        traits::{PhysicalModel, RequiresContext},
        FieldDefinition, FieldRank,
    },
    solver::scenario::{Domain, Scenario},
};

/// The only component of the velocity on a 1D grid.
const ALONG_X: Operand = Operand::component(0);

/// Context slot of du/dx.
fn gradient_variable() -> ContextVariable {
    ContextVariable::partial_of(ALONG_X, 0)
}

/// Context slot of d2u/dx2.
pub(crate) fn laplacian_variable() -> ContextVariable {
    ContextVariable::laplacian_of(ALONG_X)
}

/// The centred gradient and the Laplacian the model reads, on `mesh`.
pub(crate) fn calculators(mesh: &Arc<dyn Mesh>) -> Vec<Box<dyn ContextCalculator>> {
    vec![
        Box::new(FDGradientCalculator::new(
            Arc::clone(mesh),
            0,
            Some(0),
            FDScheme::Central,
        )),
        Box::new(FDLaplacianCalculator::new(
            Arc::clone(mesh),
            laplacian_variable(),
        )),
    ]
}

/// The model on a piece of an unbounded line: an `Outflow` at both ends
/// leaves them to the one-sided edge stencils of the calculators.
// Not used by the boundary-layer scenario, which holds both ends.
#[allow(dead_code)]
pub(crate) fn open_line(
    model: ViscousBurgers,
    mesh: &Arc<dyn Mesh>,
) -> Result<Scenario, OxiflowError> {
    let domain = Domain::new("line", Box::new(model), Box::new(Arc::clone(mesh)))
        .with_boundary_conditions(vec![Box::new(Outflow::new(BoundaryRegion::Rest))]);
    Scenario::multi(vec![domain])
}

/// The velocity along x of a state of the model, at every node.
pub(crate) fn velocity(state: &ContextValue) -> Result<DVectorView<'_, f64>, OxiflowError> {
    Ok(state.as_vector_field()?.column(0))
}

/// `du/dt + u*du/dx = nu*d2u/dx2`.
pub(crate) struct ViscousBurgers {
    pub(crate) nu: f64,
    pub(crate) u_l: f64,
    pub(crate) u_r: f64,
    pub(crate) x0: f64,
}

impl ViscousBurgers {
    /// Exact traveling-shock solution at `(x, t)` -- see
    /// `examples/viscous_burgers.rs` for the derivation and its
    /// finite-domain caveat.
    pub(crate) fn exact(&self, x: f64, t: f64) -> f64 {
        let speed = (self.u_l + self.u_r) / 2.0;
        let half_jump = (self.u_l - self.u_r) / 2.0;
        let arg = (self.u_l - self.u_r) / (4.0 * self.nu) * (x - self.x0 - speed * t);
        speed - half_jump * arg.tanh()
    }
}

impl RequiresContext for ViscousBurgers {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![gradient_variable(), laplacian_variable()]
    }
}

impl PhysicalModel for ViscousBurgers {
    /// One field, the velocity.
    fn fields(&self) -> Vec<FieldDefinition> {
        vec![FieldDefinition::new(
            "velocity",
            PhysicalQuantity::velocity(),
            FieldRank::Vector,
        )]
    }

    fn compute_physics(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        let u = velocity(state)?;
        let du_dx = ctx.external(gradient_variable())?.as_scalar_field()?;
        let lap = ctx.external(laplacian_variable())?.as_scalar_field()?;

        // du/dt = -u*du/dx + nu*d2u/dx2 -- no boundary special-casing here:
        // FDGradientCalculator/FDLaplacianCalculator already handle their
        // own edge stencils internally, same as diffusion_1d.
        let rate: Vec<f64> = u
            .as_slice()
            .iter()
            .zip(du_dx.as_slice())
            .zip(lap.as_slice())
            .map(|((u, du_dx), lap)| self.nu * lap - u * du_dx)
            .collect();
        let du_dt = DMatrix::from_vec(rate.len(), 1, rate);
        Ok(ContextValue::VectorField(du_dt))
    }

    fn initial_state(&self, mesh: &dyn Mesh) -> ContextValue {
        let u0 = DMatrix::from_fn(mesh.n_dof(), 1, |i, _| {
            self.exact(mesh.coordinates(i)[0], 0.0)
        });
        ContextValue::VectorField(u0)
    }

    fn name(&self) -> &str {
        "viscous_burgers"
    }
}
