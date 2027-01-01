//! # Module `context::error`
//!
//! Main error type of the oxiflow engine ([DD-004](https://github.com/biface/oxiflow/issues/4), issue [#28](https://github.com/biface/oxiflow/issues/28)).
//!
//! `OxiflowError` is a typed enum built with `thiserror` covering all engine
//! failure cases. Every public function returns `Result<_, OxiflowError>` —
//! never `Result<_, String>`.
//!
//! ## Design rationale
//!
//! chrom-rs used `Result<_, String>` throughout. String errors are not
//! matchable programmatically: downstream code cannot distinguish a missing
//! calculator from a solver divergence without parsing strings. `OxiflowError`
//! makes every failure case a first-class type.

use crate::context::variable::ContextVariable;
use crate::expression::ExpressionError;

/// Typed error enum for all oxiflow engine failures.
///
/// Each variant corresponds to a distinct, matchable failure mode.
/// The `source` field in `ComputationFailed` preserves the original error
/// for error-chain display while keeping the variant matchable.
///
/// The enum is `#[non_exhaustive]`: a `match` outside the crate needs a
/// wildcard arm, and a new variant does not break it.
///
/// # Serialisation
///
/// `OxiflowError` does not implement `serde::Serialize` / `serde::Deserialize`.
/// The `ComputationFailed` variant holds a `Box<dyn std::error::Error + Send + Sync>`
/// (a trait object), which cannot be serialised directly. Error context for
/// post-mortem analysis is captured as a `String` in `SimulationSnapshot`
/// ([DT-025](https://github.com/biface/oxiflow/issues/66) Option B, v0.6.0).
///
/// # Examples
///
/// ```rust
/// use oxiflow::context::error::OxiflowError;
/// use oxiflow::context::variable::ContextVariable;
///
/// let err = OxiflowError::MissingCalculator(ContextVariable::Time);
/// assert!(matches!(err, OxiflowError::MissingCalculator(ContextVariable::Time)));
///
/// let err = OxiflowError::TypeMismatch {
///     expected: "Scalar",
///     actual:   "Vector",
/// };
/// assert!(matches!(err, OxiflowError::TypeMismatch { .. }));
/// ```
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum OxiflowError {
    /// No calculator registered for the required variable.
    #[error("missing calculator for variable: {0}{note}", note = .0.missing_note())]
    MissingCalculator(ContextVariable),

    /// A calculator returned an error while computing a variable.
    #[error("computation failed for {variable}: {source}")]
    ComputationFailed {
        variable: ContextVariable,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// A circular dependency was detected among calculators.
    #[error("circular dependency detected involving: {0}")]
    CircularDependency(ContextVariable),

    /// A context accessor was called with the wrong `ContextValue` variant.
    #[error("type mismatch: expected {expected}, actual {actual}")]
    TypeMismatch {
        expected: &'static str,
        actual: &'static str,
    },

    /// The mesh or domain configuration is invalid.
    #[error("invalid domain: {0}")]
    InvalidDomain(String),

    /// A required physical or numerical precondition was violated.
    ///
    /// Used when a computation cannot proceed due to an invalid parameter value
    /// or an inconsistent input state. Distinct from [`ComputationFailed`] which
    /// wraps an upstream error: `PreconditionFailed` is raised by the component
    /// itself upon detecting a violated invariant.
    ///
    /// `context` identifies the component that raised the error (e.g.
    /// `"DanckwertsInlet"`, `"UniformGrid1D"`). `message` describes the
    /// violated condition and may include dynamic values.
    ///
    /// [`ComputationFailed`]: OxiflowError::ComputationFailed
    #[error("precondition failed in {context}: {message}")]
    PreconditionFailed {
        /// Name of the component that detected the violation.
        context: &'static str,
        /// Human-readable description of the violated condition.
        message: String,
    },

    /// An external data source returned an error or is unavailable.
    #[error("external data error: {0}")]
    ExternalData(String),

    /// The solver produced a non-finite state and cannot continue.
    #[error("solver divergence at t={time:.4e}: {reason}")]
    SolverDivergence { time: f64, reason: String },

    /// A `SimulationSnapshot` read/write operation failed — file I/O or
    /// (de)serialisation (JSON or bincode). See
    /// [`crate::solver::snapshot`] ([DT-025](https://github.com/biface/oxiflow/issues/66) Option B / [DD-029](https://github.com/biface/oxiflow/issues/77), issue [#71](https://github.com/biface/oxiflow/issues/71)).
    #[error("snapshot persistence error: {0}")]
    Persistence(String),

    /// The iterated Newton solver ([`crate::solver::methods::newton`])
    /// did not reach its convergence criterion within `iterations` steps.
    ///
    /// Distinct from [`SolverDivergence`]: this is a failure of the
    /// *nonlinear correction* to converge, not a non-finite field value —
    /// though both are routed through [`crate::solver::Solver::on_divergence`]
    /// before being returned ([DD-044](https://github.com/biface/oxiflow/issues/109)).
    ///
    /// # Settings to adjust
    ///
    /// The three implicit solvers ([`BackwardEulerSolver`],
    /// [`CrankNicolsonSolver`], [`BDF2Solver`]) start from one Newton
    /// correction with the Jacobian frozen at the start of the step
    /// ([`JacobianStrategy::ModifiedFrozen`]), accepted when the Euclidean
    /// norm of the residual over all unknowns falls below
    /// `tol_abs + tol_rel·‖u‖`, with `tol_abs = 1e-5` and `tol_rel = 1e-6`
    /// ([`NewtonConvergence::ResidualOnly`]). These defaults are exact on a
    /// model affine in `u` and are meant to be adjusted for any other case,
    /// on each solver or through the fields of the same names in
    /// `IntegratorSpec` (`sparse` feature):
    ///
    /// - the budget, `with_max_newton_iterations` (`max_iterations`), the
    ///   first setting to raise;
    /// - the Jacobian strategy, `with_jacobian_strategy`
    ///   (`jacobian_strategy`): [`JacobianStrategy::FullNewton`] reassembles
    ///   the Jacobian at every iteration, for a strongly nonlinear model;
    /// - the criterion and its tolerances, `with_newton_convergence`
    ///   (`newton_convergence`).
    ///
    /// Two typical cases need more than the defaults:
    ///
    /// - a model nonlinear in `u`: one frozen-Jacobian correction is then a
    ///   first-order approximation of the step, and the loop reports it
    ///   instead of returning it;
    /// - a fine grid, typically on the banded path of the `sparse` feature:
    ///   the residual norm is taken over every unknown while `tol_abs` stays
    ///   fixed, so a correction accepted on a coarse grid can fail on a fine
    ///   one. On the multi-compound Langmuir benchmark, for a tolerance of
    ///   about 1e-5, one Backward Euler step passes at 1,000 nodes but leaves
    ///   a residual of 1.02e-5 at 10,000 nodes and 7.14e-5 at 50,000; two
    ///   iterations converge in both cases.
    ///
    /// [`SolverDivergence`]: OxiflowError::SolverDivergence
    /// [`BackwardEulerSolver`]: crate::solver::methods::backward_euler::BackwardEulerSolver
    /// [`CrankNicolsonSolver`]: crate::solver::methods::crank_nicolson::CrankNicolsonSolver
    /// [`BDF2Solver`]: crate::solver::methods::bdf2::BDF2Solver
    /// [`JacobianStrategy::ModifiedFrozen`]: crate::solver::methods::newton::JacobianStrategy::ModifiedFrozen
    /// [`JacobianStrategy::FullNewton`]: crate::solver::methods::newton::JacobianStrategy::FullNewton
    /// [`NewtonConvergence::ResidualOnly`]: crate::solver::methods::newton::NewtonConvergence::ResidualOnly
    #[error("Newton iteration did not converge after {iterations} iterations (residual = {residual:.4e})")]
    NewtonNotConverged {
        /// Number of iterations actually performed (equals the configured
        /// `max_iterations` — the loop only reaches this variant once its
        /// budget is exhausted).
        iterations: usize,
        /// Norm of the residual at the last iterate.
        residual: f64,
    },

    /// No compatible GPU adapter was found ([DT-045](https://github.com/biface/oxiflow/issues/128), `gpu` feature).
    ///
    /// Returned by `solver::gpu::GpuContext::new` — never a silent
    /// CPU fallback ([DT-045](https://github.com/biface/oxiflow/issues/128)'s explicit-error policy). The caller decides
    /// which CPU solver to fall back to. Present unconditionally (not
    /// `#[cfg(feature = "gpu")]`), consistent with `Persistence` above,
    /// which is likewise feature-agnostic in the enum's shape even though
    /// only produced under specific features.
    #[error("no GPU adapter available (gpu feature enabled but no compatible device found)")]
    GpuUnavailable,

    /// An [`Expression`](crate::expression::Expression) has no value at the
    /// point, or reads a coordinate the position does not have
    /// ([DD-072](https://github.com/biface/oxiflow/issues/215)).
    #[error("expression error{}: {error}", in_place(.place))]
    Expression {
        /// What the expression was evaluated for: the condition and its
        /// region, the node or the point, the time. `None` when it comes from
        /// [`Expression::evaluate`](crate::expression::Expression::evaluate)
        /// itself, whose caller knows the point.
        place: Option<String>,
        /// Why it has no value there.
        error: ExpressionError,
    },
}

fn in_place(place: &Option<String>) -> String {
    place
        .as_ref()
        .map_or_else(String::new, |place| format!(" in {place}"))
}

impl OxiflowError {
    /// Says what the expression was evaluated for, if this is the error of
    /// one that does not say it yet. `place` is called in that case only.
    pub(crate) fn evaluated_for(self, place: impl FnOnce() -> String) -> Self {
        match self {
            Self::Expression { place: None, error } => Self::Expression {
                place: Some(place()),
                error,
            },
            other => other,
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_place_given_to_an_expression_error_is_kept() {
        let axis = OxiflowError::Expression {
            place: None,
            error: ExpressionError::UnknownAxis {
                axis: 1,
                dimension: 1,
            },
        };
        let text = "the expression reads coordinate 1 in dimension 1";
        assert_eq!(axis.to_string(), format!("expression error: {text}"));
        let placed = axis.evaluated_for(|| "node 3".into());
        let placed = placed.evaluated_for(|| "the domain".into());
        assert_eq!(
            placed.to_string(),
            format!("expression error in node 3: {text}")
        );
    }

    #[test]
    fn missing_calculator_matches_variable() {
        let err = OxiflowError::MissingCalculator(ContextVariable::Time);
        assert!(matches!(
            err,
            OxiflowError::MissingCalculator(ContextVariable::Time)
        ));
    }

    #[test]
    fn a_missing_calculator_says_when_the_crate_has_none() {
        use crate::context::derivation::{Derivation, Operand, Operator};
        let message = |v: ContextVariable| OxiflowError::MissingCalculator(v).to_string();
        let divergence = Derivation::new(Operator::Divergence, "velocity");
        let tau = Operand::Variable { name: "tau".into() };
        for variable in [
            divergence.clone().into(),
            ContextVariable::partial_of(tau, 0),
        ] {
            assert!(message(variable).contains("no built-in calculator"));
        }
        for variable in [
            ContextVariable::partial(0),
            ContextVariable::laplacian_of("u"),
        ] {
            assert!(!message(variable).contains("no built-in calculator"));
        }
    }

    #[test]
    fn missing_calculator_display_contains_variable() {
        let err = OxiflowError::MissingCalculator(ContextVariable::TimeStep);
        assert!(err.to_string().contains("TimeStep"));
    }

    #[test]
    fn computation_failed_is_matchable() {
        let source: Box<dyn std::error::Error + Send + Sync> =
            Box::new(std::io::Error::other("calculator error"));
        let err = OxiflowError::ComputationFailed {
            variable: ContextVariable::partial(0),
            source,
        };
        assert!(matches!(err, OxiflowError::ComputationFailed { .. }));
    }

    #[test]
    fn computation_failed_display_contains_variable_and_source() {
        let source: Box<dyn std::error::Error + Send + Sync> =
            Box::new(std::io::Error::other("overflow"));
        let err = OxiflowError::ComputationFailed {
            variable: ContextVariable::partial(1),
            source,
        };
        let msg = err.to_string();
        assert!(msg.contains("Partial(axis=1"));
        assert!(msg.contains("overflow"));
    }

    #[test]
    fn circular_dependency_matches_variable() {
        let err = OxiflowError::CircularDependency(ContextVariable::External {
            name: "flux".into(),
        });
        assert!(matches!(err, OxiflowError::CircularDependency(_)));
    }

    #[test]
    fn circular_dependency_display_contains_variable() {
        let err = OxiflowError::CircularDependency(ContextVariable::Time);
        assert!(err.to_string().contains("Time"));
    }

    #[test]
    fn type_mismatch_fields_are_accessible() {
        let err = OxiflowError::TypeMismatch {
            expected: "Scalar",
            actual: "Vector",
        };
        assert!(matches!(
            err,
            OxiflowError::TypeMismatch {
                expected: "Scalar",
                actual: "Vector"
            }
        ));
    }

    #[test]
    fn type_mismatch_display_contains_both_types() {
        let err = OxiflowError::TypeMismatch {
            expected: "Matrix",
            actual: "ScalarField",
        };
        let msg = err.to_string();
        assert!(msg.contains("Matrix"));
        assert!(msg.contains("ScalarField"));
    }

    #[test]
    fn invalid_domain_display_contains_reason() {
        let err = OxiflowError::InvalidDomain("n_points must be > 1".into());
        assert!(err.to_string().contains("n_points must be > 1"));
    }

    #[test]
    fn external_data_display_contains_reason() {
        let err = OxiflowError::ExternalData("file not found".into());
        assert!(err.to_string().contains("file not found"));
    }

    #[test]
    fn solver_divergence_display_contains_time_and_reason() {
        let err = OxiflowError::SolverDivergence {
            time: 1.23e-4,
            reason: "NaN detected in state vector".into(),
        };
        let msg = err.to_string();
        assert!(msg.contains("NaN detected"));
        assert!(msg.contains("1.23"));
    }

    #[test]
    fn solver_divergence_time_formatted_scientific() {
        let err = OxiflowError::SolverDivergence {
            time: 0.001,
            reason: "diverged".into(),
        };
        assert!(err.to_string().contains("e-"));
    }

    #[test]
    fn precondition_failed_is_matchable() {
        let err = OxiflowError::PreconditionFailed {
            context: "DanckwertsInlet",
            message: "velocity must be non-zero".into(),
        };
        assert!(matches!(err, OxiflowError::PreconditionFailed { .. }));
    }

    #[test]
    fn precondition_failed_display_contains_context_and_message() {
        let err = OxiflowError::PreconditionFailed {
            context: "DanckwertsInlet",
            message: "velocity must be non-zero".into(),
        };
        let msg = err.to_string();
        assert!(msg.contains("DanckwertsInlet"));
        assert!(msg.contains("velocity must be non-zero"));
    }

    #[test]
    fn precondition_failed_context_is_static_str() {
        let err = OxiflowError::PreconditionFailed {
            context: "UniformGrid1D",
            message: "n_points must be >= 2".into(),
        };
        assert!(matches!(
            err,
            OxiflowError::PreconditionFailed {
                context: "UniformGrid1D",
                ..
            }
        ));
    }

    #[test]
    fn all_variants_implement_debug() {
        let variants: Vec<Box<dyn std::fmt::Debug>> = vec![
            Box::new(OxiflowError::MissingCalculator(ContextVariable::Time)),
            Box::new(OxiflowError::CircularDependency(ContextVariable::TimeStep)),
            Box::new(OxiflowError::TypeMismatch {
                expected: "Scalar",
                actual: "Boolean",
            }),
            Box::new(OxiflowError::InvalidDomain("test".into())),
            Box::new(OxiflowError::PreconditionFailed {
                context: "test",
                message: "test condition".into(),
            }),
            Box::new(OxiflowError::ExternalData("test".into())),
            Box::new(OxiflowError::SolverDivergence {
                time: 0.0,
                reason: "test".into(),
            }),
            Box::new(OxiflowError::NewtonNotConverged {
                iterations: 20,
                residual: 1.0e-3,
            }),
        ];
        for v in &variants {
            assert!(!format!("{:?}", v).is_empty());
        }
    }

    #[test]
    fn newton_not_converged_is_matchable() {
        let err = OxiflowError::NewtonNotConverged {
            iterations: 20,
            residual: 1.0e-3,
        };
        assert!(matches!(err, OxiflowError::NewtonNotConverged { .. }));
    }

    #[test]
    fn newton_not_converged_display_contains_iterations_and_residual() {
        let err = OxiflowError::NewtonNotConverged {
            iterations: 20,
            residual: 1.0e-3,
        };
        let msg = err.to_string();
        assert!(msg.contains("20"));
        assert!(msg.contains("1.0"));
        assert!(msg.contains("e-"));
    }
}
