//! # Module `solver::methods::state_layout`
//!
//! Ordering of the unknowns of a state for the implicit integrators ([#192](https://github.com/biface/oxiflow/issues/192)).
//!
//! Newton's method and the finite-difference Jacobians work on one flat
//! vector of unknowns. A `ScalarField` already is one. A `VectorField`
//! (n nodes × d components, one row per node) is flattened **interleaved by
//! node**:
//!
//! $$\left(u_0^{(0)}, \dots, u_0^{(d-1)},\ u_1^{(0)}, \dots, u_1^{(d-1)},\ \dots\right)$$
//!
//! so the unknowns of one node are contiguous. A stencil of half-width `s`
//! couples node `i` to nodes `i − s … i + s`, and every component of a node
//! to every other: the Jacobian stays banded, with half-width
//! `k = d·(s + 1) − 1` in flat unknowns (`k = s` for a `ScalarField`, d = 1).
//! That `k` is the value to give `with_jacobian_bandwidth`.
//!
//! A state of several fields ([`ContextValue::Fields`]) is flattened field
//! after field, each in the order above
//! ([DA-074](https://github.com/biface/oxiflow/issues/233), item 4). It is
//! the order a saddle-point system is written in, one block per pair of
//! fields. A bandwidth has no meaning across blocks:
//! `StateLayout::single_field` refuses such a state for the banded path.
//!
//! A `VectorField` is stored column-major (one column per component), so
//! its storage order is not the flat order. [`StateLayout`] reads and writes
//! the unknowns of a state in place, without building the flat vector: the
//! finite-difference Jacobians refill and perturb one work state per
//! Jacobian ([#197](https://github.com/biface/oxiflow/issues/197)).
//!
//! The ordering is internal to the solver (HOW, INV-8): models and
//! calculators only ever see `ContextValue` states. The general numbering
//! of degrees of freedom for the finite-element work stays with [DA-049](https://github.com/biface/oxiflow/issues/150)
//! ([#150](https://github.com/biface/oxiflow/issues/150)), [DT-055](https://github.com/biface/oxiflow/issues/157) and [#133](https://github.com/biface/oxiflow/issues/133).

use std::borrow::Cow;

use nalgebra::{DMatrix, DVector};

use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;

/// Shape of a state, captured once per step, with the conversions between
/// the state and its flat vector of unknowns. See the [module docs](self)
/// for the ordering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StateLayout {
    /// `ScalarField` or `VectorField`.
    Single(FieldLayout),
    /// `Fields`: each field with the index of its first unknown in the flat
    /// order.
    Fields {
        fields: Vec<(usize, FieldLayout)>,
        len: usize,
    },
}

impl StateLayout {
    /// Layout of `state`.
    ///
    /// # Errors
    ///
    /// `OxiflowError::TypeMismatch` if `state` is not a `ScalarField`, a
    /// `VectorField` or a `Fields` of these.
    pub(crate) fn of(state: &ContextValue) -> Result<Self, OxiflowError> {
        let ContextValue::Fields(values) = state else {
            return FieldLayout::of(state).map(Self::Single);
        };
        let mut fields = Vec::with_capacity(values.len());
        let mut len = 0;
        for value in values {
            let layout = FieldLayout::of(value)?;
            fields.push((len, layout));
            len += layout.len();
        }
        Ok(Self::Fields { fields, len })
    }

    /// Number of unknowns in the flat vector.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Single(layout) => layout.len(),
            Self::Fields { len, .. } => *len,
        }
    }

    /// The layout of a state of one field.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` for a state of several fields,
    /// which the banded Jacobian path does not support: its unknowns are
    /// ordered field after field, and a bandwidth says nothing across them.
    #[cfg(feature = "sparse")]
    pub(crate) fn single_field(&self) -> Result<&FieldLayout, OxiflowError> {
        match self {
            Self::Single(layout) => Ok(layout),
            Self::Fields { fields, .. } => Err(OxiflowError::PreconditionFailed {
                context: "banded Jacobian",
                message: format!(
                    "a bandwidth has no meaning for a state of {} fields; leave the Jacobian \
                     bandwidth unset to use the dense path",
                    fields.len()
                ),
            }),
        }
    }

    /// Flat vector of unknowns of `value`, which must have this layout.
    /// Borrows a `ScalarField` as is, copies the others in flat order.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::TypeMismatch` if `value` is not the variant of this
    ///   layout.
    /// - `OxiflowError::InvalidDomain` if its shape differs.
    pub(crate) fn flatten<'a>(
        &self,
        value: &'a ContextValue,
    ) -> Result<Cow<'a, DVector<f64>>, OxiflowError> {
        if let Self::Single(layout) = self {
            return layout.flatten(value);
        }
        let mut flat = DVector::zeros(self.len());
        self.for_each_unknown(value, |i, x| flat[i] = x)?;
        Ok(Cow::Owned(flat))
    }

    /// Calls `f` with the flat index and the value of every unknown of
    /// `value`, without a copy. The values are read in storage order, one
    /// component after the other, so the flat indices are not increasing for
    /// a `VectorField`.
    ///
    /// # Errors
    ///
    /// Same as [`flatten`](Self::flatten).
    pub(crate) fn for_each_unknown(
        &self,
        value: &ContextValue,
        mut f: impl FnMut(usize, f64),
    ) -> Result<(), OxiflowError> {
        let mut visit = |offset: usize, layout: &FieldLayout, value: &ContextValue| {
            let values = layout.values(value)?;
            match *layout {
                FieldLayout::Scalar { .. } => {
                    for (i, &x) in values.iter().enumerate() {
                        f(offset + i, x);
                    }
                }
                // No unknown to visit, and no chunk of zero values.
                FieldLayout::Vector { nodes: 0, .. } => {}
                FieldLayout::Vector { nodes, components } => {
                    for (k, column) in values.chunks_exact(nodes).enumerate() {
                        for (node, &x) in column.iter().enumerate() {
                            f(offset + node * components + k, x);
                        }
                    }
                }
            }
            Ok(())
        };
        match self {
            Self::Single(layout) => visit(0, layout, value),
            Self::Fields { fields, .. } => {
                let values = value.as_fields()?;
                check_field_count(fields.len(), values.len())?;
                fields
                    .iter()
                    .zip(values)
                    .try_for_each(|((offset, layout), value)| visit(*offset, layout, value))
            }
        }
    }

    /// Copies the values of `from` into `to`, both of this layout, without
    /// allocating.
    ///
    /// # Errors
    ///
    /// Same as [`flatten`](Self::flatten).
    pub(crate) fn copy_values(
        &self,
        from: &ContextValue,
        to: &mut ContextValue,
    ) -> Result<(), OxiflowError> {
        match self {
            Self::Single(layout) => layout.copy_values(from, to),
            Self::Fields { fields, .. } => {
                let from = from.as_fields()?;
                let to = fields_mut(to)?;
                check_field_count(fields.len(), from.len())?;
                check_field_count(fields.len(), to.len())?;
                fields
                    .iter()
                    .zip(from.iter().zip(to))
                    .try_for_each(|((_, layout), (from, to))| layout.copy_values(from, to))
            }
        }
    }

    /// Unknown `flat` of `state`, in place.
    ///
    /// # Errors
    ///
    /// Same as [`flatten`](Self::flatten).
    pub(crate) fn unknown_mut<'a>(
        &self,
        state: &'a mut ContextValue,
        flat: usize,
    ) -> Result<&'a mut f64, OxiflowError> {
        debug_assert!(flat < self.len());
        let (layout, index, value) = match self {
            Self::Single(layout) => (layout, flat, state),
            Self::Fields { fields, .. } => {
                let state = fields_mut(state)?;
                check_field_count(fields.len(), state.len())?;
                // The last field that starts at or before `flat`.
                let k = fields.partition_point(|&(offset, _)| offset <= flat) - 1;
                let (offset, layout) = &fields[k];
                (layout, flat - offset, &mut state[k])
            }
        };
        Ok(&mut layout.values_mut(value)?[layout.storage_index(index)])
    }

    /// State of this layout whose flat vector of unknowns is `flat`.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if `flat.len() != self.len()`.
    pub(crate) fn rebuild(&self, flat: DVector<f64>) -> Result<ContextValue, OxiflowError> {
        match self {
            Self::Single(layout) => layout.rebuild(flat),
            Self::Fields { fields, len } => {
                check_length(flat.len(), *len)?;
                fields
                    .iter()
                    .map(|(offset, layout)| layout.rebuild(flat.rows(*offset, layout.len()).into()))
                    .collect::<Result<_, _>>()
                    .map(ContextValue::Fields)
            }
        }
    }
}

/// Mutable counterpart of [`ContextValue::as_fields`].
fn fields_mut(value: &mut ContextValue) -> Result<&mut [ContextValue], OxiflowError> {
    match value {
        ContextValue::Fields(fields) => Ok(fields),
        other => Err(OxiflowError::TypeMismatch {
            expected: "Fields",
            actual: other.variant_name(),
        }),
    }
}

fn check_field_count(expected: usize, actual: usize) -> Result<(), OxiflowError> {
    if actual == expected {
        Ok(())
    } else {
        Err(OxiflowError::InvalidDomain(format!(
            "state of {actual} fields, {expected} expected"
        )))
    }
}

fn check_length(actual: usize, expected: usize) -> Result<(), OxiflowError> {
    if actual == expected {
        Ok(())
    } else {
        Err(OxiflowError::InvalidDomain(format!(
            "flat vector length {actual} != {expected} unknowns"
        )))
    }
}

/// Shape of one field of a state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FieldLayout {
    /// `ScalarField` of `n` nodes: the flat vector is the field itself.
    Scalar { nodes: usize },
    /// `VectorField` of `nodes` × `components`, flattened by node.
    Vector { nodes: usize, components: usize },
}

impl FieldLayout {
    /// Layout of the field `state`.
    ///
    /// # Errors
    ///
    /// `OxiflowError::TypeMismatch` if `state` is neither `ScalarField`
    /// nor `VectorField`.
    fn of(state: &ContextValue) -> Result<Self, OxiflowError> {
        match state {
            ContextValue::ScalarField(v) => Ok(Self::Scalar { nodes: v.len() }),
            ContextValue::VectorField(m) => Ok(Self::Vector {
                nodes: m.nrows(),
                components: m.ncols(),
            }),
            other => Err(OxiflowError::TypeMismatch {
                expected: "ScalarField or VectorField",
                actual: other.variant_name(),
            }),
        }
    }

    /// Number of unknowns in the flat vector.
    pub(crate) fn len(&self) -> usize {
        match *self {
            Self::Scalar { nodes } => nodes,
            Self::Vector { nodes, components } => nodes * components,
        }
    }

    /// Flat vector of unknowns of `value`, which must have this layout.
    /// Borrows a `ScalarField` as is; a `VectorField` is copied in node
    /// order.
    ///
    /// # Errors
    ///
    /// - `OxiflowError::TypeMismatch` if `value` is not the variant of this
    ///   layout.
    /// - `OxiflowError::InvalidDomain` if its shape differs.
    pub(crate) fn flatten<'a>(
        &self,
        value: &'a ContextValue,
    ) -> Result<Cow<'a, DVector<f64>>, OxiflowError> {
        match (*self, value) {
            (Self::Scalar { .. }, ContextValue::ScalarField(v)) => {
                self.check_shape(v.shape())?;
                Ok(Cow::Borrowed(v))
            }
            (Self::Vector { .. }, ContextValue::VectorField(m)) => {
                self.check_shape(m.shape())?;
                // Column-major storage of the transpose (d × n) is exactly
                // the node-interleaved order.
                Ok(Cow::Owned(DVector::from_column_slice(
                    m.transpose().as_slice(),
                )))
            }
            (_, other) => Err(self.type_mismatch(other)),
        }
    }

    /// Storage of `value`, which must have this layout, as one slice: the
    /// field itself for a `ScalarField`, the column-major storage (one
    /// column per component) for a `VectorField`. No copy. Unknown `i` of
    /// the flat order is at [`storage_index(i)`](Self::storage_index).
    ///
    /// # Errors
    ///
    /// Same as [`flatten`](Self::flatten).
    pub(crate) fn values<'a>(&self, value: &'a ContextValue) -> Result<&'a [f64], OxiflowError> {
        match (*self, value) {
            (Self::Scalar { .. }, ContextValue::ScalarField(v)) => {
                self.check_shape(v.shape())?;
                Ok(v.as_slice())
            }
            (Self::Vector { .. }, ContextValue::VectorField(m)) => {
                self.check_shape(m.shape())?;
                Ok(m.as_slice())
            }
            (_, other) => Err(self.type_mismatch(other)),
        }
    }

    /// Mutable counterpart of [`values`](Self::values).
    ///
    /// # Errors
    ///
    /// Same as [`flatten`](Self::flatten).
    pub(crate) fn values_mut<'a>(
        &self,
        value: &'a mut ContextValue,
    ) -> Result<&'a mut [f64], OxiflowError> {
        match (*self, value) {
            (Self::Scalar { .. }, ContextValue::ScalarField(v)) => {
                self.check_shape(v.shape())?;
                Ok(v.as_mut_slice())
            }
            (Self::Vector { .. }, ContextValue::VectorField(m)) => {
                self.check_shape(m.shape())?;
                Ok(m.as_mut_slice())
            }
            (_, other) => Err(self.type_mismatch(other)),
        }
    }

    /// Copies the values of `from` into `to`, both of this layout.
    fn copy_values(&self, from: &ContextValue, to: &mut ContextValue) -> Result<(), OxiflowError> {
        self.values_mut(to)?.copy_from_slice(self.values(from)?);
        Ok(())
    }

    /// Position, in the storage returned by [`values`](Self::values), of
    /// unknown `flat` of the flat order. Identity for a `ScalarField`; for a
    /// `VectorField`, unknown `flat` is component `flat % d` of node
    /// `flat / d`, stored at `component · n + node`.
    pub(crate) fn storage_index(&self, flat: usize) -> usize {
        debug_assert!(flat < self.len());
        match *self {
            Self::Scalar { .. } => flat,
            Self::Vector { nodes, components } => (flat % components) * nodes + flat / components,
        }
    }

    /// State of this layout whose flat vector of unknowns is `flat`.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if `flat.len() != self.len()`.
    pub(crate) fn rebuild(&self, flat: DVector<f64>) -> Result<ContextValue, OxiflowError> {
        check_length(flat.len(), self.len())?;
        Ok(match *self {
            Self::Scalar { .. } => ContextValue::ScalarField(flat),
            Self::Vector { nodes, components } => ContextValue::VectorField(
                DMatrix::from_row_slice(nodes, components, flat.as_slice()),
            ),
        })
    }

    /// Checks that a field of `shape` (rows, columns) has this layout's
    /// shape; a `ScalarField` counts as one column.
    fn check_shape(&self, shape: (usize, usize)) -> Result<(), OxiflowError> {
        let expected = match *self {
            Self::Scalar { nodes } => (nodes, 1),
            Self::Vector { nodes, components } => (nodes, components),
        };
        if shape == expected {
            Ok(())
        } else {
            Err(OxiflowError::InvalidDomain(format!(
                "state shape {shape:?} != expected shape {expected:?}"
            )))
        }
    }

    fn type_mismatch(&self, other: &ContextValue) -> OxiflowError {
        OxiflowError::TypeMismatch {
            expected: self.variant_name(),
            actual: other.variant_name(),
        }
    }

    fn variant_name(&self) -> &'static str {
        match self {
            Self::Scalar { .. } => "ScalarField",
            Self::Vector { .. } => "VectorField",
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn vector_field() -> ContextValue {
        // 3 nodes × 2 components: node i holds (10·i, 10·i + 1).
        ContextValue::VectorField(DMatrix::from_row_slice(
            3,
            2,
            &[0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
        ))
    }

    #[test]
    fn vector_field_is_flattened_by_node() {
        let state = vector_field();
        let layout = FieldLayout::of(&state).unwrap();
        assert_eq!(
            layout,
            FieldLayout::Vector {
                nodes: 3,
                components: 2
            }
        );
        assert_eq!(layout.len(), 6);
        let flat = layout.flatten(&state).unwrap();
        assert_eq!(flat.as_slice(), &[0.0, 1.0, 10.0, 11.0, 20.0, 21.0]);
    }

    #[test]
    fn rebuild_inverts_flatten() {
        let state = vector_field();
        let layout = FieldLayout::of(&state).unwrap();
        let flat = layout.flatten(&state).unwrap().into_owned();
        assert_eq!(layout.rebuild(flat).unwrap(), state);
    }

    #[test]
    fn scalar_field_is_borrowed_as_is() {
        let state = ContextValue::ScalarField(DVector::from_vec(vec![1.0, 2.0, 3.0]));
        let layout = FieldLayout::of(&state).unwrap();
        let flat = layout.flatten(&state).unwrap();
        assert!(matches!(flat, Cow::Borrowed(_)));
        assert_eq!(layout.rebuild(flat.into_owned()).unwrap(), state);
    }

    #[test]
    fn flatten_rejects_other_shape_or_variant() {
        let layout = FieldLayout::of(&vector_field()).unwrap();
        let other_shape = ContextValue::VectorField(DMatrix::zeros(2, 3));
        let scalar = ContextValue::ScalarField(DVector::zeros(6));
        assert!(matches!(
            layout.flatten(&other_shape),
            Err(OxiflowError::InvalidDomain(_))
        ));
        assert!(matches!(
            layout.flatten(&scalar),
            Err(OxiflowError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn storage_index_points_at_the_unknown_of_the_flat_order() {
        for state in [
            vector_field(),
            ContextValue::ScalarField(DVector::from_vec(vec![1.0, 2.0, 3.0])),
        ] {
            let layout = FieldLayout::of(&state).unwrap();
            let flat = layout.flatten(&state).unwrap();
            let values = layout.values(&state).unwrap();
            for i in 0..layout.len() {
                assert_eq!(values[layout.storage_index(i)].to_bits(), flat[i].to_bits());
            }
        }
    }

    #[test]
    fn values_mut_writes_in_place_at_the_storage_index() {
        let mut state = vector_field();
        let layout = FieldLayout::of(&state).unwrap();
        // Unknown 3 of the flat order: component 1 of node 1.
        layout.values_mut(&mut state).unwrap()[layout.storage_index(3)] = -1.0;
        assert_eq!(state.as_vector_field().unwrap()[(1, 1)], -1.0);
        assert_eq!(layout.flatten(&state).unwrap()[3], -1.0);
    }

    #[test]
    fn values_reject_other_shape_or_variant() {
        let layout = FieldLayout::of(&vector_field()).unwrap();
        let mut other_shape = ContextValue::VectorField(DMatrix::zeros(2, 3));
        let mut scalar = ContextValue::ScalarField(DVector::zeros(6));
        assert!(matches!(
            layout.values(&other_shape),
            Err(OxiflowError::InvalidDomain(_))
        ));
        assert!(matches!(
            layout.values_mut(&mut other_shape),
            Err(OxiflowError::InvalidDomain(_))
        ));
        assert!(matches!(
            layout.values(&scalar),
            Err(OxiflowError::TypeMismatch { .. })
        ));
        assert!(matches!(
            layout.values_mut(&mut scalar),
            Err(OxiflowError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn rebuild_rejects_wrong_length_and_of_rejects_non_fields() {
        let layout = FieldLayout::of(&vector_field()).unwrap();
        assert!(matches!(
            layout.rebuild(DVector::zeros(5)),
            Err(OxiflowError::InvalidDomain(_))
        ));
        assert!(matches!(
            FieldLayout::of(&ContextValue::Scalar(1.0)),
            Err(OxiflowError::TypeMismatch { .. })
        ));
    }

    // ── Several fields ───────────────────────────────────────────────────────

    /// A scalar of 2 unknowns, then 3 nodes × 2 components: 8 unknowns.
    fn two_fields() -> ContextValue {
        ContextValue::Fields(vec![
            ContextValue::ScalarField(DVector::from_vec(vec![-2.0, -1.0])),
            vector_field(),
        ])
    }

    const FLAT: [f64; 8] = [-2.0, -1.0, 0.0, 1.0, 10.0, 11.0, 20.0, 21.0];

    #[test]
    fn fields_are_flattened_one_after_the_other() {
        let state = two_fields();
        let layout = StateLayout::of(&state).unwrap();
        assert_eq!(layout.len(), 8);
        let flat = layout.flatten(&state).unwrap().into_owned();
        assert_eq!(flat.as_slice(), &FLAT);
        assert_eq!(layout.rebuild(flat).unwrap(), state);
        assert!(matches!(
            layout.rebuild(DVector::zeros(7)),
            Err(OxiflowError::InvalidDomain(_))
        ));
    }

    #[test]
    fn unknowns_are_reached_in_place_across_fields() {
        for state in [two_fields(), vector_field()] {
            let layout = StateLayout::of(&state).unwrap();
            let flat = layout.flatten(&state).unwrap().into_owned();
            let mut work = state.clone();
            for j in 0..layout.len() {
                *layout.unknown_mut(&mut work, j).unwrap() += 0.5;
                let mut expected = flat.clone();
                expected[j] += 0.5;
                assert_eq!(layout.flatten(&work).unwrap().as_ref(), &expected);
                layout.copy_values(&state, &mut work).unwrap();
                assert_eq!(work, state);
            }
        }
    }

    #[test]
    fn a_field_without_unknowns_does_not_shift_the_others() {
        let empty = || ContextValue::ScalarField(DVector::zeros(0));
        let one = |x| ContextValue::ScalarField(DVector::from_element(1, x));
        let mut state = ContextValue::Fields(vec![empty(), one(1.0), empty(), one(2.0), empty()]);
        let layout = StateLayout::of(&state).unwrap();
        *layout.unknown_mut(&mut state, 1).unwrap() = 3.0;
        assert_eq!(layout.flatten(&state).unwrap().as_slice(), &[1.0, 3.0]);
    }

    #[test]
    fn fields_reject_another_count_shape_or_variant() {
        let layout = StateLayout::of(&two_fields()).unwrap();
        let scalar = |n| ContextValue::ScalarField(DVector::zeros(n));
        let mut good = two_fields();
        for mut bad in [
            ContextValue::Fields(vec![scalar(2)]),
            ContextValue::Fields(vec![scalar(3), vector_field()]),
        ] {
            assert!(matches!(
                layout.flatten(&bad),
                Err(OxiflowError::InvalidDomain(_))
            ));
            assert!(layout.copy_values(&bad, &mut good).is_err());
            assert!(layout.copy_values(&two_fields(), &mut bad).is_err());
            assert!(layout.unknown_mut(&mut bad, 0).is_err());
        }
        assert!(matches!(
            layout.unknown_mut(&mut scalar(8), 0),
            Err(OxiflowError::TypeMismatch { .. })
        ));
        // No nesting.
        assert!(matches!(
            StateLayout::of(&ContextValue::Fields(vec![two_fields()])),
            Err(OxiflowError::TypeMismatch { .. })
        ));
    }

    #[cfg(feature = "sparse")]
    #[test]
    fn a_bandwidth_is_refused_for_several_fields() {
        assert!(StateLayout::of(&vector_field())
            .unwrap()
            .single_field()
            .is_ok());
        assert!(matches!(
            StateLayout::of(&two_fields()).unwrap().single_field(),
            Err(OxiflowError::PreconditionFailed { .. })
        ));
    }
}
