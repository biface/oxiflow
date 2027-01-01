//! # Module `model::fields`
//!
//! What the fields of a physical model are
//! ([DA-074](https://github.com/biface/oxiflow/issues/233), item 2).
//!
//! A model that evolves several fields, or whose field is not placed on the
//! nodes of the domain mesh, defines them through
//! [`PhysicalModel::fields`](crate::model::PhysicalModel::fields): their
//! name, physical quantity, rank, and the two properties of their equation
//! the engine cannot read from
//! [`compute_physics`](crate::model::PhysicalModel::compute_physics),
//! namely whether it has a time derivative ([`Evolution`]) and spatial ones
//! ([`Transport`]).
//!
//! A definition holds neither a size nor a placement (INV-8): the domain
//! binds each field to a support, and the engine derives the sizes. The same
//! model runs on a staggered grid or on finite-element spaces, in 1D, 2D or
//! 3D.

use std::borrow::Cow;

use crate::context::quantity::PhysicalQuantity;

/// Number of components of a field at each of its unknowns.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldRank {
    /// One value: pressure, temperature. The field is a
    /// [`ScalarField`](crate::context::ContextValue::ScalarField).
    Scalar,
    /// As many components as the support has spatial dimensions: velocity.
    /// The field is a [`VectorField`](crate::context::ContextValue::VectorField),
    /// with one column in 1D.
    Vector,
    /// A fixed number of components, whatever the dimension: the species of
    /// a mixture. The field is a
    /// [`VectorField`](crate::context::ContextValue::VectorField).
    Components(usize),
}

impl FieldRank {
    /// Number of components on a support of dimension `spatial_dimension`.
    ///
    /// ```rust
    /// use oxiflow::model::FieldRank;
    ///
    /// assert_eq!(FieldRank::Scalar.components(3), 1);
    /// assert_eq!(FieldRank::Vector.components(3), 3);
    /// assert_eq!(FieldRank::Components(2).components(3), 2);
    /// ```
    pub fn components(self, spatial_dimension: usize) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vector => spatial_dimension,
            Self::Components(n) => n,
        }
    }
}

/// Whether the equation of a field has a time derivative.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Evolution {
    /// The field has a time derivative, which `compute_physics` returns.
    #[default]
    Evolutive,
    /// The field is set by a constraint, without a time derivative: the
    /// pressure of an incompressible flow.
    ///
    /// The integrators refuse it until differential-algebraic systems are
    /// supported ([DD-056](https://github.com/biface/oxiflow/issues/158)).
    Algebraic,
}

/// Whether the equation of a field has spatial derivatives.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Transport {
    /// The equation has spatial derivatives: the field needs boundary
    /// conditions ([DA-075](https://github.com/biface/oxiflow/issues/234)).
    #[default]
    Transported,
    /// The field evolves at each point on its own, without a boundary
    /// condition: the concentration of a stationary phase.
    Local,
}

/// Definition of one field of a [`PhysicalModel`](crate::model::PhysicalModel).
///
/// # Examples
///
/// The fields of an incompressible flow:
///
/// ```rust
/// use oxiflow::context::PhysicalQuantity;
/// use oxiflow::model::{Evolution, FieldDefinition, FieldRank, Transport};
///
/// let velocity = FieldDefinition::new("velocity", PhysicalQuantity::velocity(), FieldRank::Vector);
/// let pressure = FieldDefinition::new("pressure", PhysicalQuantity::pressure(), FieldRank::Scalar)
///     .with_evolution(Evolution::Algebraic);
///
/// assert_eq!(velocity.evolution, Evolution::Evolutive);
/// assert_eq!(velocity.transport, Transport::Transported);
/// assert_eq!(pressure.evolution, Evolution::Algebraic);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDefinition {
    /// Name of the field, unique in its model. The domain binds the field to
    /// a support under this name.
    pub name: Cow<'static, str>,
    /// Physical quantity, unique in its model: the key of the field in a
    /// [`MultiDomainState`](crate::context::MultiDomainState). For a field
    /// with several components, the quantity of its first one.
    pub quantity: PhysicalQuantity,
    /// Number of components.
    pub rank: FieldRank,
    /// Presence of a time derivative.
    pub evolution: Evolution,
    /// Presence of spatial derivatives.
    pub transport: Transport,
}

impl FieldDefinition {
    /// An evolutive and transported field.
    pub fn new(
        name: impl Into<Cow<'static, str>>,
        quantity: PhysicalQuantity,
        rank: FieldRank,
    ) -> Self {
        Self {
            name: name.into(),
            quantity,
            rank,
            evolution: Evolution::default(),
            transport: Transport::default(),
        }
    }

    /// Sets whether the field has a time derivative.
    pub fn with_evolution(mut self, evolution: Evolution) -> Self {
        self.evolution = evolution;
        self
    }

    /// Sets whether the equation of the field has spatial derivatives.
    pub fn with_transport(mut self, transport: Transport) -> Self {
        self.transport = transport;
        self
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vector_has_the_dimension_of_its_support() {
        for dimension in 1..=3 {
            assert_eq!(FieldRank::Vector.components(dimension), dimension);
            assert_eq!(FieldRank::Scalar.components(dimension), 1);
            assert_eq!(FieldRank::Components(5).components(dimension), 5);
        }
    }

    #[test]
    fn a_field_is_evolutive_and_transported_by_default() {
        let field = FieldDefinition::new("q", PhysicalQuantity::custom("q"), FieldRank::Scalar);
        assert_eq!(field.evolution, Evolution::Evolutive);
        assert_eq!(field.transport, Transport::Transported);

        let field = field
            .with_evolution(Evolution::Algebraic)
            .with_transport(Transport::Local);
        assert_eq!(field.evolution, Evolution::Algebraic);
        assert_eq!(field.transport, Transport::Local);
    }
}
