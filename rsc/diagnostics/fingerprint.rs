//! Fingerprint of a run: a hash of the bits of its saved states and times.
//!
//! The examples print rounded values. A change below the printed digits
//! would go unseen when two commits are compared, whereas a fingerprint
//! covers every bit. Each example includes this file as a module with
//! `#[path]` and calls [`print`] after each of its runs;
//! `scripts/compare.py` relies on the `fingerprint: ` prefix of the line
//! ([#273](https://github.com/biface/oxiflow/issues/273)).
//!
//! What is hashed, state by state: the time, the number of values, then the
//! values in the order they are stored. The type of the state is left out:
//! the same numbers give the same fingerprint as one `VectorField` of `d`
//! columns or as `Fields` of `d` scalar fields, so a run can be compared
//! across a change of the way its fields are declared. The entries of a
//! multi-domain state are taken by domain, then by quantity, since its map
//! has no order of its own.
//!
//! `0.0` and `-0.0` differ, and so do two NaN of different bits. Any change
//! limited to one value changes the fingerprint; several changes at once can
//! only cancel out by a collision, whose odds are about 2⁻⁶⁴. It is not a
//! cryptographic hash.

use oxiflow::context::{state::MultiDomainState, value::ContextValue};
use oxiflow::solver::{orchestrator::MultiDomainSimulationResult, SimulationResult};

/// A result whose saved states and times can be hashed.
pub(crate) trait SavedRun {
    /// Times of the saved states.
    fn times(&self) -> &[f64];
    /// Numerical values of the saved state `index`, one slice per field.
    fn values(&self, index: usize) -> Vec<&[f64]>;
}

impl SavedRun for SimulationResult {
    fn times(&self) -> &[f64] {
        &self.times
    }

    fn values(&self, index: usize) -> Vec<&[f64]> {
        let mut slices = Vec::new();
        collect(&self.states[index], &mut slices);
        slices
    }
}

impl SavedRun for MultiDomainSimulationResult {
    fn times(&self) -> &[f64] {
        &self.times
    }

    fn values(&self, index: usize) -> Vec<&[f64]> {
        let state: &MultiDomainState = &self.states[index];
        let mut entries: Vec<_> = state
            .iter()
            .map(|(domain, quantity, value)| ((domain.as_str(), format!("{quantity:?}")), value))
            .collect();
        entries.sort_by(|(a, _), (b, _)| a.cmp(b));
        let mut slices = Vec::new();
        for (_, value) in entries {
            collect(value, &mut slices);
        }
        slices
    }
}

/// Appends the storage of each field of `value`.
///
/// # Panics
///
/// On a variant that is not a field: no example saves one, and leaving it out
/// would make two different runs look identical.
fn collect<'a>(value: &'a ContextValue, slices: &mut Vec<&'a [f64]>) {
    match value {
        ContextValue::ScalarField(field) => slices.push(field.as_slice()),
        ContextValue::VectorField(field) => slices.push(field.as_slice()),
        ContextValue::Fields(fields) => fields.iter().for_each(|field| collect(field, slices)),
        other => panic!(
            "no fingerprint for a state of type {}",
            other.variant_name()
        ),
    }
}

/// Mixes `word` into `hash`. For a given word the operation is a bijection of
/// the hash: two hashes that differ still do afterwards.
fn mix(hash: u64, word: u64) -> u64 {
    // The multiplier is 2⁶⁴ over the golden ratio, made odd. The shift brings
    // the high bits down, which a multiplication alone never does: two
    // changes of sign in a row would cancel out.
    let hash = (hash ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    hash ^ (hash >> 32)
}

/// The fingerprint of `run`.
pub(crate) fn fingerprint(run: &impl SavedRun) -> u64 {
    let mut hash = 0x9e37_79b9_7f4a_7c15;
    for (index, time) in run.times().iter().enumerate() {
        let slices = run.values(index);
        hash = mix(hash, time.to_bits());
        hash = mix(hash, slices.iter().map(|slice| slice.len() as u64).sum());
        for value in slices.into_iter().flatten() {
            hash = mix(hash, value.to_bits());
        }
    }
    hash
}

/// Prints the fingerprint of `run`, on one line.
// `tests/run_fingerprint.rs` reads the value instead.
#[allow(dead_code)]
pub(crate) fn print(run: &impl SavedRun) {
    println!(
        "fingerprint: {:016x}, {} saved states",
        fingerprint(run),
        run.times().len()
    );
}
