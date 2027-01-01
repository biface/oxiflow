//! # Module `context`
//!
//! Context variables and calculators management.
//!
//! This module gathers the fundamental types enabling a physical model to declare
//! its context variable requirements and the engine to resolve them before solving.
//!
//! ## Submodules
//!
//! - [`variable`] — Type `ContextVariable`: typed key for context variables
//! - [`derivation`] — Types `Derivation`, `Operator`, `Operand`: derived quantities ([DA-079](https://github.com/biface/oxiflow/issues/267))
//! - [`error`]    — Type `OxiflowError`: typed engine error enum ([DD-004](https://github.com/biface/oxiflow/issues/4))
//! - [`value`]    — Type `ContextValue`: typed value enum ([DD-003](https://github.com/biface/oxiflow/issues/3))
//! - [`compute`]  — Type `ComputeContext` and trait `RequiresContext` ([DA-005](https://github.com/biface/oxiflow/issues/5), [DA-006](https://github.com/biface/oxiflow/issues/6))

pub mod calculator;
pub mod calculators;
pub mod compute;
pub mod derivation;
pub mod error;
pub mod quantity;
pub mod state;
pub mod value;
pub mod variable;

// ── Re-exports ────────────────────────────────────────────────────────────────

pub use calculator::ContextCalculator;
pub use compute::ComputeContext;
pub use derivation::{Derivation, Operand, Operator};
pub use error::OxiflowError;
pub use quantity::PhysicalQuantity;
pub use state::MultiDomainState;
pub use value::ContextValue;
pub use variable::ContextVariable;
