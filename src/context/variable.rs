//! # Module `context::variable`
//!
//! Typed keys identifying context variables required or produced by calculators.
//!
//! `ContextVariable` is the key type of the context map
//! (`HashMap<ContextVariable, ContextValue>`). It must satisfy `Hash + Eq`
//! to serve as a map key — which rules out `f64` fields ([DD-003](https://github.com/biface/oxiflow/issues/3)).
//!
//! ## Design note — no `position: f64`
//!
//! chrom-rs stored gradients as point-wise scalars keyed by `(dimension, position)`.
//! oxiflow stores the complete field of a derived quantity under a single key,
//! `Derived(..)` → `ContextValue::ScalarField` for a partial derivative
//! ([`context::derivation`](crate::context::derivation)).
//! Node-level access is the operator's responsibility (INV-2, J5).

use std::borrow::Cow;

use crate::context::derivation::{Derivation, Operand, Operator};

/// Typed key identifying a context variable in the compute context.
///
/// All variants implement `Hash + Eq` so that `ContextVariable` can serve as
/// a `HashMap` key without workarounds. In particular, no `f64` field appears
/// here — the full field of a derivative is stored as `ContextValue::ScalarField`.
///
/// # Examples
///
/// ```rust
/// use oxiflow::context::variable::ContextVariable;
///
/// let t   = ContextVariable::Time;
/// let dt  = ContextVariable::TimeStep;
/// let gx  = ContextVariable::partial(0);
/// let ext = ContextVariable::External { name: "ambient_temperature".into() };
///
/// assert_ne!(t, dt);
/// assert_ne!(
///     ContextVariable::partial(0),
///     ContextVariable::partial(1),
/// );
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ContextVariable {
    /// Current simulation time `t`.
    Time,

    /// Current time step `dt`.
    TimeStep,

    /// A derived quantity: a differential operator applied to a field, to a
    /// computed variable or to another derived quantity
    /// ([DA-079](https://github.com/biface/oxiflow/issues/267)).
    ///
    /// The associated `ContextValue` has one entry per node of the field: a
    /// `ScalarField` for the partial derivative of a scalar. See
    /// [`partial`](Self::partial) and [`laplacian`](Self::laplacian) for the
    /// common ones.
    Derived(Derivation),

    /// External value provided by the user or by a built-in calculator: a
    /// scalar (e.g. ambient temperature, feed concentration, a spatial
    /// integral) or a field (e.g. the FD Laplacian of the primary field).
    ///
    /// The `name` is a static string and participates in `Hash + Eq`.
    External {
        /// Unique name of the external variable.
        name: Cow<'static, str>,
    },

    /// Coefficient field c(x) or c(x, t) evaluated on the mesh nodes
    /// ([DD-066](https://github.com/biface/oxiflow/issues/181)): a `ScalarField` with one value per node, provided by
    /// [`CoefficientField`](crate::context::calculators::CoefficientField).
    ///
    /// Distinct from `External` with the same name. The `name` participates
    /// in `Hash + Eq`.
    Coefficient {
        /// Unique name of the coefficient.
        name: Cow<'static, str>,
    },
}

impl ContextVariable {
    /// The derivative of the only field of the state along `axis`:
    /// `axis = 0` → ∂u/∂x, `axis = 1` → ∂u/∂y.
    ///
    /// A model that reads it at every evaluation can keep the key, and read
    /// the context by reference:
    ///
    /// ```rust
    /// use oxiflow::context::{ComputeContext, ContextVariable};
    ///
    /// const SLOPE: ContextVariable = ContextVariable::partial(0);
    ///
    /// let ctx = ComputeContext::new(0.0, 0.1);
    /// assert!(ctx.try_get(&SLOPE).is_none());
    /// ```
    pub const fn partial(axis: usize) -> Self {
        Self::Derived(Derivation {
            operator: Operator::Partial { axis },
            of: Operand::only_field(),
        })
    }

    /// The derivative of `operand` along `axis`.
    ///
    /// ```rust
    /// use oxiflow::context::{ContextVariable, Operand};
    ///
    /// let bed_slope = ContextVariable::partial_of("bed", 0);
    /// let of_species = ContextVariable::partial_of(Operand::component(2), 0);
    /// assert_eq!(bed_slope.to_string(), "Partial(axis=0, of=bed)");
    /// assert_eq!(of_species.to_string(), "Partial(axis=0, of=field[2])");
    /// ```
    pub fn partial_of(operand: impl Into<Operand>, axis: usize) -> Self {
        Derivation::new(Operator::Partial { axis }, operand).into()
    }

    /// The Laplacian of the only field of the state.
    pub const fn laplacian() -> Self {
        Self::Derived(Derivation {
            operator: Operator::Laplacian,
            of: Operand::only_field(),
        })
    }

    /// The Laplacian of `operand`.
    pub fn laplacian_of(operand: impl Into<Operand>) -> Self {
        Derivation::new(Operator::Laplacian, operand).into()
    }

    /// The same variable, where the only field of the state, `only`, is
    /// designated without its name: the key under which a run stores it.
    /// `None` leaves the variable as it is.
    pub(crate) fn unnamed(mut self, only: Option<&str>) -> Self {
        if let (Self::Derived(derivation), Some(only)) = (&mut self, only) {
            derivation.of.unname(only);
        }
        self
    }

    /// What the message of a missing calculator adds, for a derived quantity
    /// that no calculator of this crate provides.
    pub(crate) fn missing_note(&self) -> &'static str {
        match self {
            Self::Derived(derivation) if !derivation.is_built_in() => {
                " (no built-in calculator computes it: register one that provides it)"
            }
            _ => "",
        }
    }
}

impl From<Derivation> for ContextVariable {
    fn from(derivation: Derivation) -> Self {
        Self::Derived(derivation)
    }
}

impl std::fmt::Display for ContextVariable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Time => write!(f, "Time"),
            Self::TimeStep => write!(f, "TimeStep"),
            Self::Derived(derivation) => derivation.fmt(f),
            Self::External { name } => write!(f, "External({})", name),
            Self::Coefficient { name } => write!(f, "Coefficient({})", name),
            // Variants added later (`#[non_exhaustive]`) fall back here
            #[allow(unreachable_patterns)]
            _ => write!(f, "Unknown"),
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    // ── Construction & equality ───────────────────────────────────────────────

    #[test]
    fn time_equals_time() {
        assert_eq!(ContextVariable::Time, ContextVariable::Time);
    }

    #[test]
    fn time_differs_from_timestep() {
        assert_ne!(ContextVariable::Time, ContextVariable::TimeStep);
    }

    #[test]
    fn partial_derivatives_along_the_same_axis_are_equal() {
        let a = ContextVariable::partial(0);
        let b = ContextVariable::partial(0);
        assert_eq!(a, b);
    }

    #[test]
    fn partial_derivatives_along_two_axes_are_not_equal() {
        let a = ContextVariable::partial(0);
        let b = ContextVariable::partial(1);
        assert_ne!(a, b);
    }

    #[test]
    fn external_same_name_equal() {
        let a = ContextVariable::External {
            name: "temperature".into(),
        };
        let b = ContextVariable::External {
            name: "temperature".into(),
        };
        assert_eq!(a, b);
    }

    #[test]
    fn external_different_name_not_equal() {
        let a = ContextVariable::External {
            name: "temperature".into(),
        };
        let b = ContextVariable::External {
            name: "pressure".into(),
        };
        assert_ne!(a, b);
    }

    #[test]
    fn coefficient_differs_from_external_of_the_same_name() {
        let coefficient = ContextVariable::Coefficient {
            name: "porosity".into(),
        };
        let external = ContextVariable::External {
            name: "porosity".into(),
        };
        assert_ne!(coefficient, external);
        assert_eq!(coefficient.to_string(), "Coefficient(porosity)");
    }

    #[test]
    fn the_only_field_named_or_not_gives_one_key() {
        let nested = |name: Operand| {
            let gradient = Derivation::new(Operator::Gradient, name);
            ContextVariable::from(Derivation::new(Operator::Divergence, gradient))
        };
        for (named, unnamed) in [
            (
                ContextVariable::partial_of("u", 0),
                ContextVariable::partial(0),
            ),
            (
                ContextVariable::laplacian_of(Operand::component_of("u", 1)),
                ContextVariable::laplacian_of(Operand::component(1)),
            ),
            (nested("u".into()), nested(Operand::only_field())),
        ] {
            assert_eq!(named.clone().unnamed(Some("u")), unnamed);
            assert_eq!(unnamed.clone().unnamed(Some("u")), unnamed);
            assert_eq!(named.clone().unnamed(Some("v")), named);
            assert_eq!(named.clone().unnamed(None), named);
        }
        // The name of a variable is not that of a field.
        let external = ContextVariable::External { name: "u".into() };
        assert_eq!(external.clone().unnamed(Some("u")), external);
    }

    // ── Clone ─────────────────────────────────────────────────────────────────

    #[test]
    fn clone_preserves_equality() {
        let vars = [
            ContextVariable::Time,
            ContextVariable::TimeStep,
            ContextVariable::partial(2),
            ContextVariable::External {
                name: "feed".into(),
            },
        ];
        for v in &vars {
            assert_eq!(v.clone(), *v);
        }
    }

    // ── Hash (usable as HashMap key) ──────────────────────────────────────────

    #[test]
    fn usable_as_hashmap_key() {
        let mut map: HashMap<ContextVariable, f64> = HashMap::new();
        map.insert(ContextVariable::Time, 1.5);
        map.insert(ContextVariable::TimeStep, 0.01);
        map.insert(ContextVariable::partial(0), 0.3);
        map.insert(
            ContextVariable::External {
                name: "T_amb".into(),
            },
            298.15,
        );

        assert_eq!(map[&ContextVariable::Time], 1.5);
        assert_eq!(map[&ContextVariable::TimeStep], 0.01);
        assert_eq!(map[&ContextVariable::partial(0)], 0.3);
        assert_eq!(
            map[&ContextVariable::External {
                name: "T_amb".into()
            }],
            298.15
        );
    }

    #[test]
    fn gradient_dimensions_are_distinct_keys() {
        let mut map: HashMap<ContextVariable, f64> = HashMap::new();
        map.insert(ContextVariable::partial(0), 1.0);
        map.insert(ContextVariable::partial(1), 2.0);

        assert_eq!(map[&ContextVariable::partial(0)], 1.0);
        assert_eq!(map[&ContextVariable::partial(1)], 2.0);
    }

    // ── Display ───────────────────────────────────────────────────────────────

    #[test]
    fn display_time() {
        assert_eq!(format!("{}", ContextVariable::Time), "Time");
    }

    #[test]
    fn display_timestep() {
        assert_eq!(format!("{}", ContextVariable::TimeStep), "TimeStep");
    }

    #[test]
    fn display_partial_derivative() {
        let v = ContextVariable::partial(1);
        assert_eq!(format!("{}", v), "Partial(axis=1, of=field)");
    }

    #[test]
    fn display_external() {
        let v = ContextVariable::External {
            name: "T_amb".into(),
        };
        assert_eq!(format!("{}", v), "External(T_amb)");
    }

    // ── Debug ─────────────────────────────────────────────────────────────────

    #[test]
    fn debug_is_non_empty() {
        let s = format!("{:?}", ContextVariable::partial(0));
        assert!(s.contains("Partial"));
        assert!(s.contains('0'));
    }
}
