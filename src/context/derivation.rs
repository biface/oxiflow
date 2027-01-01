//! # Module `context::derivation`
//!
//! Derived quantities: a differential operator applied to a field, to a
//! computed variable or to another derived quantity
//! ([DA-079](https://github.com/biface/oxiflow/issues/267)).
//!
//! | Notation | Written |
//! |---|---|
//! | ∂u/∂x, `u` the only field | [`ContextVariable::partial(0)`](crate::context::ContextVariable::partial) |
//! | ∂b/∂x, `b` one of several fields | `ContextVariable::partial_of("b", 0)` |
//! | ∂c₂/∂x, a component of the only field | `ContextVariable::partial_of(Operand::component(2), 0)` |
//! | Δu | [`ContextVariable::laplacian()`](crate::context::ContextVariable::laplacian) |
//! | ∇·v | `Derivation::new(Operator::Divergence, "v")` |
//! | ∇·(∇u) | `Derivation::new(Operator::Divergence, Derivation::new(Operator::Gradient, "u"))` |
//!
//! The model says which quantity it reads, never how it is computed: the
//! calculator that provides it is part of the solver configuration (INV-8).
//! Nothing is computed that no model, condition or coupling reads (INV-9).
//!
//! ## What is computed today
//!
//! The language is wider than the calculators of this crate, which provide
//! [`Partial`](Operator::Partial) and [`Laplacian`](Operator::Laplacian) of a
//! component of a field, in 1D. A run that requires another quantity stops
//! before its first step, unless a calculator of the user provides it. A
//! nesting is never replaced by a chain of calculators: two centred
//! differences do not make a compact Laplacian.
//!
//! ## Ranks
//!
//! | Operator | Rank of the operand | Rank of the result |
//! |---|---|---|
//! | `Partial`, `Laplacian` | r | r |
//! | `Gradient` | r | r + 1 |
//! | `Divergence` | r ≥ 1 | r − 1 |
//! | `Curl`, in 3D | 1 | 1 |
//! | `Curl`, in 2D | 1 | 0 |
//!
//! They are checked at the start of a run, against the
//! [fields the model defines](crate::model::PhysicalModel::fields). The
//! components of [`FieldRank::Components`], such as the species of a mixture,
//! are not those of a vector of space: `Divergence` and `Curl` refuse them.
//! The rank of a named variable is not known, nor is that of the field of a
//! model that does not define it: only what does not depend on it is checked.

// GPU-READY: no, justified (DA-079): keys stay on the CPU side.

use std::borrow::Cow;
use std::fmt;

use crate::model::{FieldDefinition, FieldRank};

/// A differential operator: a use of ∇.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Operator {
    /// ∂u/∂xᵢ, along one axis.
    Partial {
        /// Axis of the derivative: 0 for x, 1 for y, 2 for z.
        axis: usize,
    },
    /// ∇u, all the partial derivatives.
    Gradient,
    /// ∇·u, the trace of the gradient.
    Divergence,
    /// ∇×u, the antisymmetric part of the gradient. In 2D, its component
    /// normal to the plane; there is none in 1D.
    Curl,
    /// Δu, of second order. An operator of its own, with its compact
    /// stencil, and not the divergence of the gradient.
    Laplacian,
}

/// What an [`Operator`] applies to.
///
/// A name converts into a field, and a [`Derivation`] into a nested
/// quantity:
///
/// ```rust
/// use oxiflow::context::Operand;
///
/// assert_eq!(Operand::from("bed"), Operand::field("bed"));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Operand {
    /// A field of the state, or one of its components.
    Field {
        /// Name of the field, as the model defines it; `None` for the only
        /// field of the state. Named or not, the only field gives the same
        /// quantity.
        name: Option<Cow<'static, str>>,
        /// Component of the field; `None` for the whole field.
        component: Option<usize>,
    },
    /// A variable that a calculator provides under a name.
    Variable {
        /// Name of the variable.
        name: Cow<'static, str>,
    },
    /// Another derived quantity.
    Derived(Box<Derivation>),
}

/// A derived quantity: an operator and what it applies to.
///
/// # Examples
///
/// ```rust
/// use oxiflow::context::{ContextVariable, Derivation, Operator};
///
/// let slope = Derivation::new(Operator::Partial { axis: 0 }, "bed");
/// assert_eq!(slope.to_string(), "Partial(axis=0, of=bed)");
/// assert_eq!(ContextVariable::from(slope), ContextVariable::partial_of("bed", 0));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Derivation {
    /// The operator.
    pub operator: Operator,
    /// What it applies to.
    pub of: Operand,
}

impl Operand {
    /// The only field of the state.
    pub const fn only_field() -> Self {
        Self::Field {
            name: None,
            component: None,
        }
    }

    /// Component `component` of the only field of the state.
    pub const fn component(component: usize) -> Self {
        Self::Field {
            name: None,
            component: Some(component),
        }
    }

    /// The field `name`.
    pub fn field(name: impl Into<Cow<'static, str>>) -> Self {
        Self::Field {
            name: Some(name.into()),
            component: None,
        }
    }

    /// Component `component` of the field `name`.
    pub fn component_of(name: impl Into<Cow<'static, str>>, component: usize) -> Self {
        Self::Field {
            name: Some(name.into()),
            component: Some(component),
        }
    }

    /// Designates the field `only` without its name, wherever it appears.
    pub(crate) fn unname(&mut self, only: &str) {
        match self {
            Self::Field { name, .. } if name.as_deref() == Some(only) => *name = None,
            Self::Derived(derivation) => derivation.of.unname(only),
            _ => {}
        }
    }

    fn rank(&self, fields: &[FieldDefinition], dimension: usize) -> Result<Rank, String> {
        let (name, component) = match self {
            Self::Field { name, component } => (name.as_deref(), *component),
            Self::Variable { .. } => return Ok(Rank::Unknown),
            Self::Derived(derivation) => return derivation.rank(fields, dimension),
        };
        let field = match (name, fields) {
            (None, []) => return Ok(Rank::Unknown),
            (None, [only]) => only,
            (None, _) => {
                return Err(format!(
                    "the field is not named, and the state has several: {}",
                    names(fields)
                ))
            }
            (Some(name), []) => {
                return Err(format!(
                    "the model does not define its fields, so none can be designated as '{name}'"
                ))
            }
            (Some(name), _) => fields.iter().find(|f| f.name == name).ok_or_else(|| {
                format!("the model defines no field '{name}', but {}", names(fields))
            })?,
        };
        let Some(component) = component else {
            return Ok(match field.rank {
                FieldRank::Scalar => Rank::Tensor(0),
                FieldRank::Vector => Rank::Tensor(1),
                FieldRank::Components(_) => Rank::Components,
            });
        };
        if field.rank == FieldRank::Scalar {
            return Err(format!(
                "the field '{}' is a scalar, without components",
                field.name
            ));
        }
        let count = field.rank.components(dimension);
        if component >= count {
            return Err(format!(
                "component {component} is out of range, the field '{}' has {count}",
                field.name
            ));
        }
        Ok(Rank::Tensor(0))
    }
}

impl From<&'static str> for Operand {
    fn from(name: &'static str) -> Self {
        Self::field(name)
    }
}

impl From<String> for Operand {
    fn from(name: String) -> Self {
        Self::field(name)
    }
}

impl From<Derivation> for Operand {
    fn from(derivation: Derivation) -> Self {
        Self::Derived(Box::new(derivation))
    }
}

/// Rank of a quantity, as far as is known.
#[derive(Clone, Copy)]
enum Rank {
    Unknown,
    /// 0 for a scalar, 1 for a vector of space, and so on.
    Tensor(usize),
    /// Components that are not those of a vector of space.
    Components,
}

impl Derivation {
    /// The quantity `operator` applied to `of`.
    pub fn new(operator: Operator, of: impl Into<Operand>) -> Self {
        Self {
            operator,
            of: of.into(),
        }
    }

    /// Checks that the quantity exists for a model with these `fields`, on a
    /// mesh of `dimension` dimensions. The error is the reason alone.
    pub(crate) fn check(&self, fields: &[FieldDefinition], dimension: usize) -> Result<(), String> {
        self.rank(fields, dimension).map(drop)
    }

    fn rank(&self, fields: &[FieldDefinition], dimension: usize) -> Result<Rank, String> {
        let of = self.of.rank(fields, dimension)?;
        match (self.operator, of) {
            (Operator::Partial { axis }, _) if axis >= dimension => Err(format!(
                "axis {axis} is out of range, the mesh has {dimension} dimension(s)"
            )),
            (Operator::Partial { .. } | Operator::Laplacian, rank) => Ok(rank),
            (Operator::Gradient, Rank::Tensor(r)) => Ok(Rank::Tensor(r + 1)),
            // The gradient of components adds an axis of space to theirs.
            (Operator::Gradient, _) => Ok(Rank::Unknown),
            (Operator::Curl, _) if !(2..=3).contains(&dimension) => {
                Err(format!("there is no curl in {dimension}D"))
            }
            (Operator::Divergence | Operator::Curl, Rank::Unknown) => Ok(Rank::Unknown),
            (Operator::Divergence, Rank::Tensor(r)) if r >= 1 => Ok(Rank::Tensor(r - 1)),
            (Operator::Curl, Rank::Tensor(1)) => Ok(Rank::Tensor(dimension - 2)),
            (operator, Rank::Components) => Err(format!(
                "{} applies to a vector of space, not to the components of a mixture",
                operator.name()
            )),
            (operator, Rank::Tensor(r)) => Err(format!(
                "{} does not apply to {}",
                operator.name(),
                match r {
                    0 => "a scalar".to_string(),
                    r => format!("a tensor of rank {r}"),
                }
            )),
        }
    }

    /// Whether a calculator of this crate can provide the quantity.
    pub(crate) fn is_built_in(&self) -> bool {
        matches!(
            self,
            Self {
                operator: Operator::Partial { .. } | Operator::Laplacian,
                of: Operand::Field { .. },
            }
        )
    }
}

fn names(fields: &[FieldDefinition]) -> String {
    let names: Vec<_> = fields.iter().map(|f| format!("'{}'", f.name)).collect();
    names.join(", ")
}

impl Operator {
    fn name(self) -> &'static str {
        match self {
            Self::Partial { .. } => "Partial",
            Self::Gradient => "Gradient",
            Self::Divergence => "Divergence",
            Self::Curl => "Curl",
            Self::Laplacian => "Laplacian",
        }
    }
}

impl fmt::Display for Derivation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.operator.name())?;
        if let Operator::Partial { axis } = self.operator {
            write!(f, "axis={axis}, ")?;
        }
        write!(f, "of={})", self.of)
    }
}

/// `field` stands for the only field of the state.
impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Field { name, component } => {
                f.write_str(name.as_deref().unwrap_or("field"))?;
                component.map_or(Ok(()), |c| write!(f, "[{c}]"))
            }
            Self::Variable { name } => write!(f, "variable {name}"),
            Self::Derived(derivation) => derivation.fmt(f),
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::Operator::{Curl, Divergence, Gradient, Laplacian};
    use super::*;
    use crate::context::PhysicalQuantity;

    const DX: Operator = Operator::Partial { axis: 0 };

    fn field(name: &'static str, rank: FieldRank) -> FieldDefinition {
        FieldDefinition::new(name, PhysicalQuantity::temperature(), rank)
    }

    fn fields() -> Vec<FieldDefinition> {
        vec![
            field("p", FieldRank::Scalar),
            field("v", FieldRank::Vector),
            field("c", FieldRank::Components(4)),
        ]
    }

    fn of(operator: Operator, of: impl Into<Operand>) -> Derivation {
        Derivation::new(operator, of)
    }

    #[test]
    fn quantities_that_exist_are_accepted() {
        for (quantity, dimension) in [
            (of(DX, "p"), 1),
            (of(DX, "v"), 1),
            (of(DX, Operand::component_of("c", 3)), 1),
            (of(Laplacian, "c"), 1),
            (of(Gradient, "p"), 2),
            (of(Divergence, "v"), 1),
            (of(Curl, "v"), 2),
            (of(Curl, "v"), 3),
            (of(Curl, of(Curl, "v")), 3),
            (of(Gradient, of(Curl, "v")), 2),
            (of(Divergence, of(Gradient, "p")), 1),
            (of(Divergence, of(Gradient, "c")), 2),
            (of(Divergence, of(Gradient, "v")), 3),
            (of(DX, of(Divergence, "v")), 1),
        ] {
            assert_eq!(quantity.check(&fields(), dimension), Ok(()), "{quantity}");
        }
    }

    #[test]
    fn quantities_that_do_not_exist_are_refused_with_the_reason() {
        for (quantity, dimension, reason) in [
            (of(Divergence, "p"), 2, "a scalar"),
            (of(Divergence, "c"), 2, "not to the components"),
            (of(Curl, "c"), 2, "not to the components"),
            (of(Curl, "p"), 3, "a scalar"),
            (of(Curl, "v"), 1, "no curl in 1D"),
            (of(Curl, of(Gradient, "v")), 3, "rank 2"),
            // The curl of a plane flow is a scalar.
            (of(Curl, of(Curl, "v")), 2, "a scalar"),
            (of(Laplacian, of(Divergence, "p")), 2, "a scalar"),
            (of(DX, "w"), 1, "no field 'w', but 'p', 'v', 'c'"),
            (of(DX, Operand::only_field()), 1, "several: 'p', 'v', 'c'"),
            (of(DX, Operand::component_of("c", 4)), 1, "'c' has 4"),
            (of(DX, Operand::component_of("v", 2)), 2, "'v' has 2"),
            (of(DX, Operand::component_of("p", 0)), 1, "is a scalar"),
            (of(Operator::Partial { axis: 1 }, "p"), 1, "axis 1"),
        ] {
            let error = quantity.check(&fields(), dimension).unwrap_err();
            assert!(error.contains(reason), "{quantity}: {error}");
        }
    }

    #[test]
    fn what_depends_on_an_unknown_rank_is_not_checked() {
        let tau = Operand::Variable { name: "tau".into() };
        assert!(of(Divergence, tau.clone()).check(&fields(), 2).is_ok());
        assert!(of(Curl, tau).check(&fields(), 1).is_err());
        // A model that does not define its fields.
        assert!(of(Divergence, Operand::only_field()).check(&[], 2).is_ok());
        let error = of(DX, "p").check(&[], 1).unwrap_err();
        assert!(error.contains("does not define its fields"), "{error}");
    }

    #[test]
    fn quantities_are_displayed_with_what_they_apply_to() {
        for (quantity, text) in [
            (of(DX, Operand::only_field()), "Partial(axis=0, of=field)"),
            (
                of(DX, Operand::component(3)),
                "Partial(axis=0, of=field[3])",
            ),
            (of(Laplacian, "bed"), "Laplacian(of=bed)"),
            (
                of(Divergence, of(Gradient, Operand::component_of("c", 1))),
                "Divergence(of=Gradient(of=c[1]))",
            ),
            (
                of(Curl, Operand::Variable { name: "tau".into() }),
                "Curl(of=variable tau)",
            ),
        ] {
            assert_eq!(quantity.to_string(), text);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn a_quantity_read_from_a_file_equals_the_one_built_in_code() {
        let built = of(Divergence, of(Gradient, Operand::component_of("c", 1)));
        let text = r#"{
            "operator": "Divergence",
            "of": { "Derived": {
                "operator": "Gradient",
                "of": { "Field": { "name": "c", "component": 1 } }
            } }
        }"#;
        let read: Derivation = serde_json::from_str(text).unwrap();
        assert_eq!(read, built);
        let written = serde_json::to_string(&built).unwrap();
        assert_eq!(serde_json::from_str::<Derivation>(&written).unwrap(), built);
    }
}
