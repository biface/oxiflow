//! # Module `context::calculators::coefficient`
//!
//! Coefficient fields c(x) and c(x, t) evaluated on the mesh nodes ([DD-066](https://github.com/biface/oxiflow/issues/181),
//! [#182](https://github.com/biface/oxiflow/issues/182)).
//!
//! [`CoefficientField`] evaluates a user function, or an [`Expression`]
//! ([#278](https://github.com/biface/oxiflow/issues/278)), on `Mesh::coordinates(i)`
//! for every node `i` and publishes the result as a `ScalarField` under
//! `ContextVariable::Coefficient { name }`. It is the space-dependent sibling
//! of `ExternalTabulated`, which stays a function of time only and publishes
//! a `Scalar`.
//!
//! ## Sharing without copy ([DT-068](https://github.com/biface/oxiflow/issues/195))
//!
//! The calculator overrides `ContextCalculator::compute_shared`, so the
//! solver receives the field it keeps instead of a copy:
//!
//! - c(x) is evaluated once, at construction, and every evaluation gets the
//!   same allocation;
//! - c(x, t) keeps its last time and value: evaluations at the same time
//!   (the stages of a step at one time, the n + 1 evaluations of a dense
//!   Jacobian) share one computation.
//!
//! Both caches assume the mesh does not change after construction. This is
//! an implementation detail, not a public contract: invalidation on a moving
//! or adapted mesh is for v0.11.0 and later ([DD-066](https://github.com/biface/oxiflow/issues/181)).
//!
//! The cache of c(x, t) is never locked while the field is computed. The
//! solver may evaluate derivatives inside Rayon tasks ([DT-069](https://github.com/biface/oxiflow/issues/198)), and a
//! worker waiting for its own parallel loop can run another such task: if
//! that task blocked on a lock held by the same worker, it would never be
//! released. Concurrent misses at the same time therefore compute the same
//! field independently; the finite-difference Jacobians do not cause them,
//! since they evaluate the unperturbed state before dispatching columns.
//!
//! ## Parallel dispatch ([DA-048](https://github.com/biface/oxiflow/issues/140))
//!
//! With the `parallel` feature, the nodes are evaluated through Rayon once
//! the mesh has at least as many nodes as the calculator's threshold, and
//! each value is written directly into the output vector (no intermediate
//! collection, see [#144](https://github.com/biface/oxiflow/issues/144)). The threshold governs c(x, t); c(x) is evaluated
//! once, at construction, with the default threshold. Each node is
//! evaluated by the same function with the same arguments in both modes, so
//! the sequential and parallel fields are bit-for-bit identical.

use std::borrow::Cow;
use std::sync::{Arc, PoisonError, RwLock};

use nalgebra::DVector;

use crate::context::calculator::ContextCalculator;
use crate::context::compute::ComputeContext;
use crate::context::error::OxiflowError;
use crate::context::value::ContextValue;
use crate::context::variable::ContextVariable;
use crate::discretization::FieldSupports;
use crate::expression::Expression;
use crate::mesh::{Mesh, SPACING_TOLERANCE};
use crate::model::traits::RequiresContext;
#[cfg(feature = "parallel")]
use crate::solver::parallel::ParallelThreshold;

/// Default Rayon dispatch threshold of a [`CoefficientField`] given by a
/// function, in nodes — an indicative value. One node costs one call of the
/// function, so the crossover moves with it.
///
/// Measured by `benches/heat_transfer_1d.rs`'s `coefficient_dispatch` on the
/// design machine (12 logical cores) for v0.11.0
/// ([#284](https://github.com/biface/oxiflow/issues/284)), as parallel time
/// over sequential time:
///
/// | Nodes | 1 000 | 10 000 | 100 000 |
/// |---|---|---|---|
/// | graded profile | 11 | 1.9 | 0.54 |
/// | layered profile | 4.3 | 0.88 | 0.36 |
///
/// The graded profile, the cheapest function measured, crosses near 32 000
/// nodes and the layered one near 8 000. When the same host ran parallel code
/// slowly, they crossed near 420 000 and 45 000: the default sits between the
/// two states. Measure the crossover on the target function and mesh, and set
/// it with [`CoefficientField::with_parallel_threshold`].
#[cfg(feature = "parallel")]
pub(crate) fn default_parallel_threshold() -> usize {
    100_000
}

/// [`default_parallel_threshold`] of a coefficient given by an expression,
/// which costs more per node than its closure: 35 ns against 3 ns for the
/// graded profile. From the same run:
///
/// | Nodes | 1 000 | 10 000 | 100 000 |
/// |---|---|---|---|
/// | graded profile | 1.5 | 0.38 | 0.24 |
/// | layered profile | 1.1 | 0.34 | 0.23 |
///
/// They cross below 2 000 nodes, and below 5 000 when the host ran parallel
/// code slowly. The default keeps a margin for an expression of a few terms,
/// which costs less than these two and crosses later.
#[cfg(feature = "parallel")]
fn default_expression_threshold() -> usize {
    10_000
}

/// Space-time coefficient function, as stored by [`CoefficientField::of_x_t`].
type SpaceTimeFunction = dyn Fn(&[f64], f64) -> f64 + Send + Sync;

/// What the calculator evaluates, and what it keeps between evaluations.
enum Source {
    /// c(x): the field evaluated at construction.
    Space(Arc<ContextValue>),
    /// c(x, t): the function, and the last time with its field.
    SpaceTime {
        function: Box<SpaceTimeFunction>,
        /// The expression `function` evaluates, if it is one: it knows why it
        /// has no value at a node.
        expression: Option<Arc<Expression>>,
        last: RwLock<Option<(f64, Arc<ContextValue>)>>,
    },
}

/// Coefficient field c(x) or c(x, t), evaluated on every mesh node ([DD-066](https://github.com/biface/oxiflow/issues/181)).
///
/// The function receives `Mesh::coordinates(i)`, a slice of length
/// `spatial_dimension()`, so a coefficient written for a 1D grid keeps its
/// meaning when the mesh gains dimensions. Any mesh is accepted: only its
/// coordinates are read.
///
/// The result is a `ScalarField` of `n_dof()` values, published under
/// [`ContextVariable::Coefficient`] with the name given at construction.
/// Models read it with [`ComputeContext::external`] or
/// [`ComputeContext::try_get`], then index the node they need.
///
/// # Function contract
///
/// The function must be pure — its result depends only on its arguments —
/// because nodes may be evaluated in parallel and in any order, and values
/// are reused between evaluations at the same time.
///
/// # Errors
///
/// A non-finite value (NaN or infinity) is an [`OxiflowError::ExternalData`]
/// naming the first such node (lowest index), its coordinates and, for
/// c(x, t), the time: at construction for c(x) ([`Self::of_x`] returns a
/// `Result`), at evaluation for c(x, t). An expression reports the same node
/// in an [`OxiflowError::Expression`], which also says what has no value.
///
/// The state is not read, whatever its shape: the positions of the nodes are
/// checked once, at the start of a run ([`ContextCalculator::check_supports`]).
///
/// # GPU
///
/// `GPU-READY: no` for the source: a user closure does not translate into a
/// shader. The output is a contiguous `ScalarField`, computed on the CPU and
/// handed over like any other context value (INV-GPU-1 to INV-GPU-5 review
/// under [DD-066](https://github.com/biface/oxiflow/issues/181)).
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
///
/// use nalgebra::DVector;
/// use oxiflow::context::calculators::CoefficientField;
/// use oxiflow::context::{
///     ComputeContext, ContextCalculator, ContextValue, ContextVariable, OxiflowError,
/// };
/// use oxiflow::mesh::{Mesh, UniformGrid1D};
///
/// let mesh: Arc<dyn Mesh> = Arc::new(UniformGrid1D::new(5, 0.0, 1.0)?);
/// let state = ContextValue::ScalarField(DVector::zeros(5));
///
/// // c(x): porosity varying along a column, evaluated once.
/// let porosity = CoefficientField::of_x(Arc::clone(&mesh), "porosity", |x| 0.4 + 0.1 * x[0])?;
/// assert_eq!(
///     porosity.provides(),
///     ContextVariable::Coefficient { name: "porosity".into() }
/// );
/// let ctx = ComputeContext::new(0.0, 0.01);
/// let field = porosity.compute(&state, &ctx)?;
/// assert_eq!(field.as_scalar_field()?[4], 0.5);
///
/// // c(x, t): a source decaying in time, evaluated at the context's time.
/// let source = CoefficientField::of_x_t(mesh, "source", |x, t| x[0] * (-t).exp());
/// let ctx = ComputeContext::new(2.0, 0.01);
/// let field = source.compute(&state, &ctx)?;
/// assert_eq!(field.as_scalar_field()?[4], (-2.0_f64).exp());
/// # Ok::<(), OxiflowError>(())
/// ```
pub struct CoefficientField {
    mesh: Arc<dyn Mesh>,
    name: Cow<'static, str>,
    source: Source,
    /// Rayon dispatch threshold ([DT-014](https://github.com/biface/oxiflow/issues/14), [DA-048](https://github.com/biface/oxiflow/issues/140)) — see `ParallelThreshold`.
    #[cfg(feature = "parallel")]
    parallel_threshold: ParallelThreshold,
}

impl CoefficientField {
    /// Creates a coefficient c(x), evaluated once on every node of `mesh`.
    ///
    /// `f` receives the coordinates of a node. It is not kept today; the
    /// `Send + Sync + 'static` bounds leave room for re-evaluating it on a
    /// changed mesh ([DD-066](https://github.com/biface/oxiflow/issues/181)) without a breaking change.
    ///
    /// # Errors
    ///
    /// [`OxiflowError::ExternalData`] if `f` returns a non-finite value on
    /// some node: the first such node is reported, with its coordinates.
    pub fn of_x<F>(
        mesh: Arc<dyn Mesh>,
        name: impl Into<Cow<'static, str>>,
        f: F,
    ) -> Result<Self, OxiflowError>
    where
        F: Fn(&[f64]) -> f64 + Send + Sync + 'static,
    {
        let name = name.into();
        let source = evaluate_once(&*mesh, &name, None, f)?;
        Ok(Self::with_source(mesh, name, source))
    }

    /// Creates the coefficient `expression` describes, on every node of
    /// `mesh`.
    ///
    /// Whether it depends on the time is read from the expression: without
    /// [`Expression::Time`], it is evaluated once, here, as with
    /// [`of_x`](Self::of_x); otherwise at the time of each evaluation
    /// context, as with [`of_x_t`](Self::of_x_t). The values are those of the
    /// equivalent closure, bit for bit, at the cost given in the
    /// documentation of [`expression`](crate::expression#cost).
    ///
    /// # Errors
    ///
    /// - [`OxiflowError::InvalidDomain`] if `expression` reads a coordinate
    ///   the mesh does not have;
    /// - [`OxiflowError::Expression`] if one that does not read the time has
    ///   no value on some node: the first such node is reported, with its
    ///   coordinates. One that reads the time reports it at evaluation, with
    ///   the time.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use std::sync::Arc;
    /// use oxiflow::context::calculators::CoefficientField;
    /// use oxiflow::expression::Expression;
    /// use oxiflow::mesh::UniformGrid1D;
    ///
    /// let bar = Arc::new(UniformGrid1D::new(5, 0.0, 1.0)?);
    /// let graded = 50.0 * (1.0 + Expression::Coord(0));
    /// let conductivity = CoefficientField::from_expression(bar, "conductivity", graded)?;
    /// # Ok::<(), oxiflow::context::OxiflowError>(())
    /// ```
    pub fn from_expression(
        mesh: Arc<dyn Mesh>,
        name: impl Into<Cow<'static, str>>,
        expression: impl Into<Expression>,
    ) -> Result<Self, OxiflowError> {
        let (name, expression) = (name.into(), Arc::new(expression.into()));
        match expression.check_dimension(mesh.spatial_dimension()) {
            Err(OxiflowError::Expression { error, .. }) => {
                return Err(OxiflowError::InvalidDomain(format!(
                    "coefficient field '{name}': {error}"
                )))
            }
            other => other?,
        }
        let function = {
            let expression = Arc::clone(&expression);
            // A node without a value is found as for a closure, and explained
            // by `evaluate`.
            move |x: &[f64], t| expression.evaluate(x, t).unwrap_or(f64::NAN)
        };
        if expression.reads_time() {
            let source = Source::SpaceTime {
                function: Box::new(function),
                expression: Some(expression),
                last: RwLock::new(None),
            };
            return Ok(Self::with_source(mesh, name, source));
        }
        // The time is not read: any value does.
        let source = evaluate_once(&*mesh, &name, Some(&expression), |x| function(x, 0.0))?;
        Ok(Self::with_source(mesh, name, source))
    }

    fn with_source(mesh: Arc<dyn Mesh>, name: Cow<'static, str>, source: Source) -> Self {
        Self {
            mesh,
            name,
            source,
            #[cfg(feature = "parallel")]
            parallel_threshold: ParallelThreshold::unset(),
        }
    }

    /// Creates a coefficient c(x, t), evaluated on every node of `mesh` at
    /// the time of each evaluation context.
    ///
    /// `f` receives the coordinates of a node and the time. Non-finite
    /// values are reported at evaluation, since they depend on t.
    pub fn of_x_t<F>(mesh: Arc<dyn Mesh>, name: impl Into<Cow<'static, str>>, f: F) -> Self
    where
        F: Fn(&[f64], f64) -> f64 + Send + Sync + 'static,
    {
        let source = Source::SpaceTime {
            function: Box::new(f),
            expression: None,
            last: RwLock::new(None),
        };
        Self::with_source(mesh, name.into(), source)
    }

    /// Overrides the Rayon dispatch threshold at construction time ([DT-014](https://github.com/biface/oxiflow/issues/14),
    /// [DA-048](https://github.com/biface/oxiflow/issues/140)). It governs c(x, t); c(x) has already been evaluated. Only
    /// exists when the crate is built with the `parallel` feature.
    ///
    /// The default is 100 000 nodes for a function, and 10 000 for an
    /// expression ([`from_expression`](Self::from_expression)), which costs
    /// more per node. Both are indicative: `cargo bench --features parallel
    /// --bench oxiflow_parallel -- coefficient_dispatch` measures the two forms
    /// on the machine at hand.
    ///
    /// # Panics
    ///
    /// Panics when `threshold == 0` — see `ParallelThreshold::set`.
    #[cfg(feature = "parallel")]
    pub fn with_parallel_threshold(self, threshold: usize) -> Self {
        self.parallel_threshold.set(threshold);
        self
    }

    /// Reconfigures the Rayon dispatch threshold at runtime, through `&self`.
    /// Scoped to this instance. Only exists when the crate is built with the
    /// `parallel` feature.
    ///
    /// # Panics
    ///
    /// Panics when `threshold == 0` — see `ParallelThreshold::set`.
    #[cfg(feature = "parallel")]
    pub fn set_parallel_threshold(&self, threshold: usize) {
        self.parallel_threshold.set(threshold);
    }

    /// Returns the effective Rayon dispatch threshold, in nodes: the
    /// configured override if one was set, otherwise an indicative default
    /// to be replaced by a measured value: 10 000 for an expression that reads
    /// the time, 100 000 for a function. A coefficient c(x), already
    /// evaluated, makes no use of it. Only exists when the crate is built with
    /// the `parallel` feature.
    #[cfg(feature = "parallel")]
    pub fn parallel_threshold(&self) -> usize {
        let default = match self.source {
            Source::SpaceTime {
                expression: Some(_),
                ..
            } => default_expression_threshold(),
            _ => default_parallel_threshold(),
        };
        self.parallel_threshold.get(default)
    }

    /// Whether `n` nodes are evaluated through Rayon: `n >= threshold`, as
    /// at every dispatch site of the crate. Always `false` without the
    /// `parallel` feature.
    fn is_parallel_for(&self, n: usize) -> bool {
        #[cfg(feature = "parallel")]
        {
            n >= self.parallel_threshold()
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = n;
            false
        }
    }
}

/// The field of a coefficient c(x), dispatched on the default threshold of its
/// form.
fn evaluate_once<F>(
    mesh: &dyn Mesh,
    name: &str,
    expression: Option<&Expression>,
    f: F,
) -> Result<Source, OxiflowError>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    #[cfg(feature = "parallel")]
    let parallel = mesh.n_dof()
        >= match expression {
            Some(_) => default_expression_threshold(),
            None => default_parallel_threshold(),
        };
    #[cfg(not(feature = "parallel"))]
    let parallel = false;

    let field = evaluate(mesh, name, None, expression, parallel, f)?;
    Ok(Source::Space(Arc::new(field)))
}

/// Evaluates `f` on every node of `mesh` and checks that every value is
/// finite. `time` is only used in the error message, as is `expression`, the
/// one `f` evaluates if there is one.
fn evaluate<F>(
    mesh: &dyn Mesh,
    name: &str,
    time: Option<f64>,
    expression: Option<&Expression>,
    parallel: bool,
    f: F,
) -> Result<ContextValue, OxiflowError>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    let mut values = DVector::<f64>::zeros(mesh.n_dof());
    fill(values.as_mut_slice(), mesh, parallel, &f);

    match first_non_finite(values.as_slice(), parallel) {
        None => Ok(ContextValue::ScalarField(values)),
        Some(i) => {
            let at_time = time.map_or_else(String::new, |t| format!(", t = {t}"));
            let x = mesh.coordinates(i);
            if let Some(expression) = expression {
                expression
                    .evaluate(x, time.unwrap_or(0.0))
                    .map_err(|error| {
                        error.evaluated_for(|| {
                            format!("coefficient field '{name}', node {i} at {x:?}{at_time}")
                        })
                    })?;
            }
            Err(OxiflowError::ExternalData(format!(
                "coefficient field '{name}': non-finite value {} at node {i}, \
                 coordinates {x:?}{at_time}",
                values[i]
            )))
        }
    }
}

/// Writes `f(coordinates(i))` into `slots[i]`, through Rayon when
/// `parallel`, in order otherwise.
fn fill<F>(slots: &mut [f64], mesh: &dyn Mesh, parallel: bool, f: &F)
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        slots
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, slot)| *slot = f(mesh.coordinates(i)));
        return;
    }
    #[cfg(not(feature = "parallel"))]
    debug_assert!(
        !parallel,
        "no parallel dispatch without the `parallel` feature"
    );

    for (i, slot) in slots.iter_mut().enumerate() {
        *slot = f(mesh.coordinates(i));
    }
}

/// Index of the first non-finite value, the lowest one in both modes.
fn first_non_finite(values: &[f64], parallel: bool) -> Option<usize> {
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        return values.par_iter().position_first(|v| !v.is_finite());
    }
    #[cfg(not(feature = "parallel"))]
    debug_assert!(
        !parallel,
        "no parallel dispatch without the `parallel` feature"
    );

    values.iter().position(|v| !v.is_finite())
}

impl std::fmt::Debug for CoefficientField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self.source {
            Source::Space(_) => "c(x)",
            Source::SpaceTime { .. } => "c(x, t)",
        };
        let mut s = f.debug_struct("CoefficientField");
        s.field("name", &self.name).field("kind", &kind);
        #[cfg(feature = "parallel")]
        s.field("parallel_threshold", &self.parallel_threshold());
        s.field("mesh_n_dof", &self.mesh.n_dof()).finish()
    }
}

impl RequiresContext for CoefficientField {
    fn required_variables(&self) -> Vec<ContextVariable> {
        vec![]
    }

    // External data, same rank as `ExternalTabulated`.
    fn priority(&self) -> u32 {
        50
    }
}

impl ContextCalculator for CoefficientField {
    fn provides(&self) -> ContextVariable {
        ContextVariable::Coefficient {
            name: self.name.clone(),
        }
    }

    /// Returns a copy of the field `compute_shared` hands over.
    fn compute(
        &self,
        state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<ContextValue, OxiflowError> {
        self.compute_shared(state, ctx).map(Arc::unwrap_or_clone)
    }

    /// Hands over the kept field: the one evaluated at construction for
    /// c(x); for c(x, t), the one of the last evaluation if it was at the
    /// same time (compared bit for bit), otherwise a new one, which is kept.
    fn compute_shared(
        &self,
        _state: &ContextValue,
        ctx: &ComputeContext,
    ) -> Result<Arc<ContextValue>, OxiflowError> {
        match &self.source {
            Source::Space(field) => Ok(Arc::clone(field)),
            Source::SpaceTime {
                function,
                expression,
                last,
            } => {
                let t = ctx.time();
                // The lock is only held to read or replace the pair, never
                // while evaluating (see the module documentation), so it
                // cannot be poisoned by a panic of `function`.
                let cached = last
                    .read()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_ref()
                    .filter(|(time, _)| time.to_bits() == t.to_bits())
                    .map(|(_, field)| Arc::clone(field));
                if let Some(field) = cached {
                    return Ok(field);
                }

                let parallel = self.is_parallel_for(self.mesh.n_dof());
                let field = evaluate(
                    &*self.mesh,
                    &self.name,
                    Some(t),
                    expression.as_deref(),
                    parallel,
                    |x| function(x, t),
                )?;
                let field = Arc::new(field);
                *last.write().unwrap_or_else(PoisonError::into_inner) =
                    Some((t, Arc::clone(&field)));
                Ok(field)
            }
        }
    }

    /// The nodes must be those of a mesh of the domain: the coefficient is a
    /// function of the position.
    fn check_supports(&self, supports: &FieldSupports) -> Result<(), OxiflowError> {
        let bound = SPACING_TOLERANCE * self.mesh.characteristic_length();
        let suits = |other: &Arc<dyn Mesh>| {
            let mesh = &self.mesh;
            Arc::ptr_eq(mesh, other)
                || other.spatial_dimension() == mesh.spatial_dimension()
                    && other.n_dof() == mesh.n_dof()
                    && (0..mesh.n_dof()).all(|i| {
                        let mut axes = mesh.coordinates(i).iter().zip(other.coordinates(i));
                        axes.all(|(x, y)| (x - y).abs() <= bound)
                    })
        };
        if supports.any_mesh(suits) {
            return Ok(());
        }
        Err(OxiflowError::InvalidDomain(format!(
            "it was evaluated on a mesh of {} nodes, which are not those of the domain ({} nodes)",
            self.mesh.n_dof(),
            supports.mesh().n_dof()
        )))
    }

    fn name(&self) -> &str {
        "coefficient_field (built-in)"
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{NodeCloud, UniformGrid1D};
    use nalgebra::DMatrix;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn grid(n: usize) -> Arc<dyn Mesh> {
        Arc::new(UniformGrid1D::new(n, 0.0, 1.0).unwrap())
    }

    fn scalar_state(n: usize) -> ContextValue {
        ContextValue::ScalarField(DVector::zeros(n))
    }

    fn values(value: &ContextValue) -> Vec<f64> {
        value.as_scalar_field().unwrap().iter().copied().collect()
    }

    fn bits(value: &ContextValue) -> Vec<u64> {
        values(value).iter().map(|v| v.to_bits()).collect()
    }

    // ── Exact values ──────────────────────────────────────────────────────────

    #[test]
    fn constant_coefficient_on_every_node() {
        let calc = CoefficientField::of_x(grid(7), "k", |_| 2.5).unwrap();
        let field = calc
            .compute(&scalar_state(7), &ComputeContext::new(0.0, 0.1))
            .unwrap();
        assert_eq!(values(&field), vec![2.5; 7]);
    }

    #[test]
    fn linear_coefficient_matches_the_node_coordinates() {
        let mesh = grid(11);
        let calc = CoefficientField::of_x(Arc::clone(&mesh), "k", |x| 1.0 + 2.0 * x[0]).unwrap();
        let field = calc
            .compute(&scalar_state(11), &ComputeContext::new(0.0, 0.1))
            .unwrap();
        let expected: Vec<f64> = (0..11)
            .map(|i| 1.0 + 2.0 * mesh.coordinates(i)[0])
            .collect();
        assert_eq!(values(&field), expected);
        assert_eq!(values(&field)[10], 3.0);
    }

    #[test]
    fn space_time_coefficient_uses_the_context_time() {
        let mesh = grid(5);
        let calc = CoefficientField::of_x_t(Arc::clone(&mesh), "q", |x, t| x[0] * t + 1.0);
        let field = calc
            .compute(&scalar_state(5), &ComputeContext::new(0.5, 0.1))
            .unwrap();
        let expected: Vec<f64> = (0..5).map(|i| mesh.coordinates(i)[0] * 0.5 + 1.0).collect();
        assert_eq!(values(&field), expected);
    }

    #[test]
    fn coordinates_of_a_two_dimensional_mesh_are_passed_whole() {
        let mesh: Arc<dyn Mesh> = Arc::new(NodeCloud::new(
            &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            1.0,
        ));
        let calc = CoefficientField::of_x(mesh, "k", |x| x[0] + 10.0 * x[1]).unwrap();
        let field = calc
            .compute(&scalar_state(4), &ComputeContext::new(0.0, 0.1))
            .unwrap();
        assert_eq!(values(&field), vec![0.0, 1.0, 10.0, 11.0]);
    }

    #[test]
    fn vector_field_state_with_one_row_per_node_is_accepted() {
        let calc = CoefficientField::of_x(grid(4), "k", |_| 1.0).unwrap();
        let state = ContextValue::VectorField(DMatrix::zeros(4, 3));
        let field = calc
            .compute(&state, &ComputeContext::new(0.0, 0.1))
            .unwrap();
        assert_eq!(values(&field), vec![1.0; 4]);
    }

    // ── Errors ────────────────────────────────────────────────────────────────

    #[test]
    fn non_finite_space_coefficient_fails_at_construction_on_the_first_node() {
        let err =
            CoefficientField::of_x(grid(11), "k", |x| if x[0] > 0.55 { f64::NAN } else { 1.0 })
                .unwrap_err();
        let OxiflowError::ExternalData(message) = err else {
            panic!("expected ExternalData, got {err:?}");
        };
        assert!(message.contains("'k'"), "{message}");
        assert!(message.contains("node 6,"), "{message}");
        assert!(message.contains("[0.6"), "{message}");
        assert!(!message.contains("t ="), "{message}");
    }

    #[test]
    fn infinite_value_is_reported_as_well() {
        let result = CoefficientField::of_x(grid(3), "k", |_| f64::INFINITY);
        assert!(matches!(result, Err(OxiflowError::ExternalData(_))));
    }

    #[test]
    fn non_finite_space_time_coefficient_fails_at_evaluation_with_its_time() {
        let calc = CoefficientField::of_x_t(grid(5), "q", |_, t| 1.0 / (t - 1.0));
        let state = scalar_state(5);
        assert!(calc.compute(&state, &ComputeContext::new(0.0, 0.1)).is_ok());

        for _ in 0..2 {
            let err = calc
                .compute(&state, &ComputeContext::new(1.0, 0.1))
                .unwrap_err();
            let OxiflowError::ExternalData(message) = err else {
                panic!("expected ExternalData, got {err:?}");
            };
            assert!(message.contains("node 0,"), "{message}");
            assert!(message.contains("t = 1"), "{message}");
        }
    }

    #[test]
    fn a_state_of_any_shape_gives_the_same_values() {
        let calc = CoefficientField::of_x(grid(5), "k", |x| x[0]).unwrap();
        let ctx = ComputeContext::new(0.0, 0.1);
        let expected = calc.compute(&scalar_state(5), &ctx).unwrap();
        let pair = ContextValue::Fields(vec![scalar_state(5), scalar_state(4)]);
        for state in [pair, ContextValue::Scalar(1.0)] {
            assert_eq!(calc.compute(&state, &ctx).unwrap(), expected);
        }
    }

    // ── Sharing and caching ───────────────────────────────────────────────────

    #[test]
    fn space_coefficient_hands_over_the_same_allocation() {
        let calc = CoefficientField::of_x(grid(5), "k", |x| x[0]).unwrap();
        let state = scalar_state(5);
        let first = calc
            .compute_shared(&state, &ComputeContext::new(0.0, 0.1))
            .unwrap();
        let later = calc
            .compute_shared(&state, &ComputeContext::new(3.0, 0.1))
            .unwrap();
        assert!(Arc::ptr_eq(&first, &later));
    }

    #[test]
    fn space_time_coefficient_is_evaluated_once_per_time() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let calc = CoefficientField::of_x_t(grid(5), "q", move |x, t| {
            counter.fetch_add(1, Ordering::Relaxed);
            x[0] + t
        });
        let state = scalar_state(5);

        let first = calc
            .compute_shared(&state, &ComputeContext::new(0.5, 0.1))
            .unwrap();
        let again = calc
            .compute_shared(&state, &ComputeContext::new(0.5, 0.2))
            .unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(calls.load(Ordering::Relaxed), 5);

        let next = calc
            .compute_shared(&state, &ComputeContext::new(0.75, 0.1))
            .unwrap();
        assert!(!Arc::ptr_eq(&first, &next));
        assert_eq!(calls.load(Ordering::Relaxed), 10);
        assert_eq!(values(&next)[0], 0.75);

        // Going back to an earlier time evaluates again, with its values.
        let back = calc
            .compute_shared(&state, &ComputeContext::new(0.5, 0.1))
            .unwrap();
        assert_eq!(bits(&back), bits(&first));
        assert_eq!(calls.load(Ordering::Relaxed), 15);
    }

    #[test]
    fn compute_returns_the_value_compute_shared_hands_over() {
        let state = scalar_state(6);
        let ctx = ComputeContext::new(0.25, 0.1);
        let calcs = [
            CoefficientField::of_x(grid(6), "k", |x| x[0] * x[0]).unwrap(),
            CoefficientField::of_x_t(grid(6), "q", |x, t| x[0] - t),
        ];
        for calc in &calcs {
            let shared = calc.compute_shared(&state, &ctx).unwrap();
            assert_eq!(calc.compute(&state, &ctx).unwrap(), *shared);
        }
    }

    // ── Calculator metadata ───────────────────────────────────────────────────

    #[test]
    fn metadata_of_the_calculator() {
        let calc = CoefficientField::of_x_t(grid(3), "porosity", |_, _| 0.4);
        assert_eq!(
            calc.provides(),
            ContextVariable::Coefficient {
                name: "porosity".into()
            }
        );
        assert!(calc.required_variables().is_empty());
        assert_eq!(calc.priority(), 50);
        assert_eq!(calc.name(), "coefficient_field (built-in)");
        let debug = format!("{calc:?}");
        assert!(
            debug.contains("porosity") && debug.contains("c(x, t)"),
            "{debug}"
        );
    }

    // ── Parallel dispatch ─────────────────────────────────────────────────────

    #[cfg(feature = "parallel")]
    mod parallel {
        use super::*;

        #[test]
        fn threshold_defaults_and_overrides() {
            let calc = CoefficientField::of_x_t(grid(3), "q", |_, _| 1.0);
            assert_eq!(calc.parallel_threshold(), default_parallel_threshold());
            calc.set_parallel_threshold(7);
            assert_eq!(calc.parallel_threshold(), 7);
            let calc = calc.with_parallel_threshold(9);
            assert_eq!(calc.parallel_threshold(), 9);
            assert!(!calc.is_parallel_for(8));
            assert!(calc.is_parallel_for(9));
        }

        #[test]
        fn sequential_and_parallel_fields_are_bit_identical() {
            let n = 2_001;
            let state = scalar_state(n);
            let ctx = ComputeContext::new(0.3, 0.1);
            let f = |x: &[f64], t: f64| (x[0] * 7.0).sin() * (-t * x[0]).exp() + x[0].ln_1p();
            let sequential =
                CoefficientField::of_x_t(grid(n), "q", f).with_parallel_threshold(usize::MAX);
            let parallel = CoefficientField::of_x_t(grid(n), "q", f).with_parallel_threshold(1);
            assert!(!sequential.is_parallel_for(n) && parallel.is_parallel_for(n));
            assert_eq!(
                bits(&sequential.compute(&state, &ctx).unwrap()),
                bits(&parallel.compute(&state, &ctx).unwrap())
            );
        }

        #[test]
        fn parallel_evaluation_reports_the_first_non_finite_node() {
            let n = 2_001;
            let calc =
                CoefficientField::of_x_t(
                    grid(n),
                    "q",
                    |x, _| {
                        if x[0] >= 0.2502 {
                            f64::NAN
                        } else {
                            0.0
                        }
                    },
                )
                .with_parallel_threshold(1);
            let err = calc
                .compute(&scalar_state(n), &ComputeContext::new(0.0, 0.1))
                .unwrap_err();
            let OxiflowError::ExternalData(message) = err else {
                panic!("expected ExternalData, got {err:?}");
            };
            assert!(message.contains("node 501,"), "{message}");
        }
    }

    // ── Expressions ───────────────────────────────────────────────────────────

    fn x() -> Expression {
        Expression::Coord(0)
    }

    #[test]
    fn an_expression_gives_the_field_of_its_closure() {
        let state = scalar_state(101);
        let in_space = (3.0 * x()).sin() / (1.0 + x().powi(2));
        let expressed = CoefficientField::from_expression(grid(101), "k", in_space).unwrap();
        let closure = CoefficientField::of_x(grid(101), "k", |x| {
            (3.0 * x[0]).sin() / (1.0 + x[0].powi(2))
        });
        let ctx = ComputeContext::new(0.7, 0.1);
        assert_eq!(
            expressed.compute(&state, &ctx).unwrap(),
            closure.unwrap().compute(&state, &ctx).unwrap()
        );

        let in_time = x() * (-Expression::Time).exp() + 0.1;
        let expressed = CoefficientField::from_expression(grid(101), "q", in_time).unwrap();
        let closure = CoefficientField::of_x_t(grid(101), "q", |x, t| x[0] * (-t).exp() + 0.1);
        for t in [0.0, 0.7, 1.3] {
            let ctx = ComputeContext::new(t, 0.1);
            assert_eq!(
                expressed.compute(&state, &ctx).unwrap(),
                closure.compute(&state, &ctx).unwrap()
            );
        }
    }

    #[test]
    fn an_expression_without_the_time_is_evaluated_once() {
        let state = scalar_state(5);
        let at = |field: &CoefficientField, t| {
            field
                .compute_shared(&state, &ComputeContext::new(t, 0.1))
                .unwrap()
        };
        let constant = CoefficientField::from_expression(grid(5), "k", 2.0 * x()).unwrap();
        assert!(Arc::ptr_eq(&at(&constant, 0.0), &at(&constant, 1.0)));
        let varying =
            CoefficientField::from_expression(grid(5), "k", x() * Expression::Time).unwrap();
        assert!(!Arc::ptr_eq(&at(&varying, 0.0), &at(&varying, 1.0)));
    }

    #[test]
    fn an_expression_without_a_value_names_the_coefficient_the_node_and_the_time() {
        // Undefined from the node 3 of 5 on.
        let root = (0.6 - x()).sqrt();
        let err = CoefficientField::from_expression(grid(5), "k", root.clone()).unwrap_err();
        let place = "in coefficient field 'k', node 3 at [0.75]: square root";
        assert!(err.to_string().contains(place), "{err}");

        // The same nodes, at t = 2 only.
        let root = (1.2 - x() * Expression::Time).sqrt();
        let field = CoefficientField::from_expression(grid(5), "k", root);
        let ctx = ComputeContext::new(2.0, 0.1);
        let err = field.unwrap().compute(&scalar_state(5), &ctx).unwrap_err();
        assert!(matches!(err, OxiflowError::Expression { .. }), "{err:?}");
        let place = "in coefficient field 'k', node 3 at [0.75], t = 2: square root";
        assert!(err.to_string().contains(place), "{err}");
    }

    #[test]
    fn an_expression_beyond_the_dimension_of_the_mesh_is_refused() {
        for expression in [
            Expression::Coord(1),
            Expression::Coord(1) * Expression::Time,
        ] {
            let err = CoefficientField::from_expression(grid(5), "k", expression).unwrap_err();
            assert!(
                matches!(&err, OxiflowError::InvalidDomain(m) if m.contains("'k'")),
                "{err}"
            );
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn an_expression_has_a_lower_default_threshold_than_a_function() {
        let wave = x() * Expression::Time;
        let expressed = CoefficientField::from_expression(grid(5), "k", wave).unwrap();
        let closure = CoefficientField::of_x_t(grid(5), "k", |x, t| x[0] * t);
        assert_eq!(expressed.parallel_threshold(), 10_000);
        assert_eq!(closure.parallel_threshold(), 100_000);
        // The override holds for both forms.
        for field in [expressed, closure] {
            assert_eq!(field.with_parallel_threshold(7).parallel_threshold(), 7);
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn an_expression_dispatches_without_changing_its_field_or_its_error() {
        let (n, ctx) = (10_001, ComputeContext::new(0.5, 0.1));
        let compute = |expression: &Expression, threshold| {
            CoefficientField::from_expression(grid(n), "k", expression.clone())
                .unwrap()
                .with_parallel_threshold(threshold)
                .compute(&scalar_state(n), &ctx)
        };
        let wave = (x() * 7.0).cos() * Expression::Time;
        assert_eq!(
            compute(&wave, 1).unwrap(),
            compute(&wave, usize::MAX).unwrap()
        );
        // No value from x = 0.4 on.
        let root = (0.4 - x()).ln() * Expression::Time;
        let [parallel, sequential] =
            [1, usize::MAX].map(|threshold| compute(&root, threshold).unwrap_err().to_string());
        assert!(sequential.contains("node 4000 at"), "{sequential}");
        assert_eq!(parallel, sequential);
    }
}
