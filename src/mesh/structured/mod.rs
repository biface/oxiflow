//! # Module `mesh::structured`
//!
//! Structured mesh implementations — uniform grids for FD/FV schemes ([DA-019](https://github.com/biface/oxiflow/issues/56)).
//!
//! ## J1 (v0.1.0)
//!
//! - [`UniformGrid1D`] — 1D uniform grid, the first `Mesh` implementation,
//!   with two ends or periodic.
//!
//! ## Future (v0.11.5 (J11))
//!
//! - Generalisation of `UniformGrid1D` to nD ([DD-051](https://github.com/biface/oxiflow/issues/152)).

use crate::context::error::OxiflowError;
use crate::mesh::{is_new_name, BoundaryRegion, Discretization, Mesh, NodeCoordinates};

/// 1D uniform grid — first concrete implementation of [`Mesh`] (INV-1, J1).
///
/// Nodes are evenly spaced at positions:
///
/// $$x_i = x_{\text{start}} + i \cdot \Delta x, \quad i = 0, \ldots, n-1$$
///
/// where $\Delta x = (x_{\text{end}} - x_{\text{start}}) / (n - 1)$.
/// The coordinate table is pre-computed at construction so that
/// `coordinates(i)` returns a zero-allocation slice.
///
/// # Invariant compliance (INV-1)
///
/// `dx` and the node storage are private. Callers access spatial information only
/// through trait methods — `n_dof()` and `spatial_dimension()` of
/// [`Discretization`], `coordinates()` and `characteristic_length()` of
/// [`Mesh`].
///
/// # Examples
///
/// ```rust
/// use oxiflow::mesh::{Discretization, Mesh, UniformGrid1D};
///
/// let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
///
/// assert_eq!(grid.n_dof(), 5);
/// assert_eq!(grid.spatial_dimension(), 1);
/// assert!((grid.characteristic_length() - 0.25).abs() < 1e-12);
///
/// // Coordinates: 0.0, 0.25, 0.50, 0.75, 1.0
/// assert!((grid.coordinates(0)[0] - 0.0).abs() < 1e-12);
/// assert!((grid.coordinates(2)[0] - 0.5).abs() < 1e-12);
/// assert!((grid.coordinates(4)[0] - 1.0).abs() < 1e-12);
/// ```
#[derive(Debug)]
pub struct UniformGrid1D {
    /// Spatial step — private per INV-1.
    dx: f64,
    /// Pre-computed node coordinates.
    nodes: NodeCoordinates,
    /// Length of the ring, for a periodic grid.
    period: Option<f64>,
    /// Names given to its ends.
    region_aliases: Vec<(BoundaryRegion, String)>,
}

impl UniformGrid1D {
    /// Creates a uniform 1D grid with `n_points` nodes from `x_start` to `x_end`.
    ///
    /// Node positions: $x_i = x_{\text{start}} + i \cdot \Delta x$
    /// where $\Delta x = (x_{\text{end}} - x_{\text{start}}) / (n - 1)$.
    ///
    /// # Errors
    ///
    /// Returns [`OxiflowError::PreconditionFailed`] (context `"UniformGrid1D"`) if:
    /// - `n_points < 2` — a grid must have at least 2 nodes;
    /// - `x_start` or `x_end` is not finite (NaN or infinite);
    /// - `x_end <= x_start` — the domain must be non-degenerate.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use oxiflow::mesh::{Discretization, UniformGrid1D};
    ///
    /// let grid = UniformGrid1D::new(100, 0.0, 1.0).unwrap();
    /// assert_eq!(grid.n_dof(), 100);
    ///
    /// assert!(UniformGrid1D::new(1, 0.0, 1.0).is_err()); // n_points < 2
    /// assert!(UniformGrid1D::new(10, 1.0, 0.0).is_err()); // x_end <= x_start
    /// assert!(UniformGrid1D::new(10, 0.0, f64::NAN).is_err()); // non-finite bound
    /// ```
    pub fn new(n_points: usize, x_start: f64, x_end: f64) -> Result<Self, OxiflowError> {
        check_bounds(n_points, 2, x_start, x_end)?;
        let dx = (x_end - x_start) / (n_points - 1) as f64;
        Ok(Self::with_step(n_points, x_start, dx, None))
    }

    /// Creates a periodic grid of `n_points` nodes on a ring of length
    /// `x_end − x_start`.
    ///
    /// The nodes are at $x_i = x_{\text{start}} + i \cdot \Delta x$ with
    /// $\Delta x = (x_{\text{end}} - x_{\text{start}}) / n$: `x_end` is the
    /// same point as `x_start` and is not repeated. The grid has no boundary,
    /// so a condition on `x_min` or `x_max` is refused. On it, the
    /// finite-difference operators and calculators wrap around, and a flux
    /// scheme must be closed by
    /// [`FluxBoundary::Periodic`](crate::operators::FluxBoundary::Periodic).
    ///
    /// # Errors
    ///
    /// Those of [`new`](Self::new), with at least 3 nodes, so that the two
    /// neighbours of a node are distinct.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use oxiflow::mesh::{Mesh, UniformGrid1D};
    ///
    /// let ring = UniformGrid1D::periodic(4, 0.0, 1.0)?;
    /// assert_eq!(ring.coordinates(3), [0.75]);
    /// assert_eq!(ring.period(0), Some(1.0));
    /// assert!(ring.boundary_regions()?.is_empty());
    /// # Ok::<(), oxiflow::context::OxiflowError>(())
    /// ```
    pub fn periodic(n_points: usize, x_start: f64, x_end: f64) -> Result<Self, OxiflowError> {
        check_bounds(n_points, 3, x_start, x_end)?;
        let period = x_end - x_start;
        let dx = period / n_points as f64;
        Ok(Self::with_step(n_points, x_start, dx, Some(period)))
    }

    fn with_step(n_points: usize, x_start: f64, dx: f64, period: Option<f64>) -> Self {
        Self {
            dx,
            nodes: NodeCoordinates::new((0..n_points).map(|i| [x_start + i as f64 * dx])),
            period,
            region_aliases: Vec::new(),
        }
    }

    /// Gives the name `alias` to the end designated by `name`, its automatic
    /// name `x_min` or `x_max`, or one it was given.
    ///
    /// [`Mesh::region`] then finds it by either.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` if `name` designates no region;
    /// `OxiflowError::InvalidDomain` if `alias` is empty or designates the
    /// other end.
    pub fn with_region_name(
        mut self,
        name: &str,
        alias: impl Into<String>,
    ) -> Result<Self, OxiflowError> {
        let (region, alias) = (self.region(name)?, alias.into());
        if is_new_name(&self, region, &alias)? {
            self.region_aliases.push((region, alias));
        }
        Ok(self)
    }
}

/// Checks the parameters of a grid of at least `min_points` nodes.
fn check_bounds(
    n_points: usize,
    min_points: usize,
    x_start: f64,
    x_end: f64,
) -> Result<(), OxiflowError> {
    let invalid = |message: String| {
        Err(OxiflowError::PreconditionFailed {
            context: "UniformGrid1D",
            message,
        })
    };
    if n_points < min_points {
        return invalid(format!(
            "requires at least {min_points} nodes, got {n_points}"
        ));
    }
    // NaN fails every comparison: without this check, `x_end <= x_start`
    // would let a NaN bound through and produce a grid of NaN nodes.
    if !x_start.is_finite() || !x_end.is_finite() {
        return invalid(format!("requires finite bounds, got [{x_start}, {x_end}]"));
    }
    if x_end <= x_start {
        return invalid(format!(
            "requires x_end > x_start, got [{x_start}, {x_end}]"
        ));
    }
    Ok(())
}

impl Discretization for UniformGrid1D {
    fn n_dof(&self) -> usize {
        self.nodes.len()
    }

    fn spatial_dimension(&self) -> usize {
        1
    }
}

impl Mesh for UniformGrid1D {
    /// Returns the coordinate of node `i` as a single-element slice `[x_i]`.
    ///
    /// Zero allocation — the slice points into the pre-computed node storage.
    ///
    /// # Panics
    ///
    /// Panics if `i >= n_dof()`.
    fn coordinates(&self, i: usize) -> &[f64] {
        self.nodes.node(i)
    }

    /// Returns `dx` — the uniform node spacing.
    ///
    /// Used by integrators for CFL and Péclet estimates.
    fn characteristic_length(&self) -> f64 {
        self.dx
    }

    fn period(&self, axis: usize) -> Option<f64> {
        self.period.filter(|_| axis == 0)
    }

    fn region_aliases(&self) -> &[(BoundaryRegion, String)] {
        &self.region_aliases
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Construction ──────────────────────────────────────────────────────────

    #[test]
    fn new_valid_grid_succeeds() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        assert_eq!(grid.n_dof(), 5);
    }

    #[test]
    fn new_with_one_node_fails() {
        assert!(UniformGrid1D::new(1, 0.0, 1.0).is_err());
    }

    #[test]
    fn new_with_zero_nodes_fails() {
        assert!(UniformGrid1D::new(0, 0.0, 1.0).is_err());
    }

    #[test]
    fn new_with_reversed_domain_fails() {
        assert!(UniformGrid1D::new(10, 1.0, 0.0).is_err());
    }

    #[test]
    fn new_with_equal_bounds_fails() {
        assert!(UniformGrid1D::new(10, 0.5, 0.5).is_err());
    }

    #[test]
    fn new_with_non_finite_bounds_fails() {
        for (a, b) in [
            (f64::NAN, 1.0),
            (0.0, f64::NAN),
            (f64::NEG_INFINITY, 1.0),
            (0.0, f64::INFINITY),
        ] {
            assert!(UniformGrid1D::new(10, a, b).is_err(), "[{a}, {b}] accepted");
        }
    }

    #[test]
    fn errors_are_precondition_failures_naming_the_constraint() {
        let message_of = |result: Result<UniformGrid1D, OxiflowError>| match result {
            Err(OxiflowError::PreconditionFailed { context, message }) => {
                assert_eq!(context, "UniformGrid1D");
                message
            }
            other => panic!("expected PreconditionFailed, got {other:?}"),
        };
        assert!(message_of(UniformGrid1D::new(1, 0.0, 1.0)).contains('2'));
        assert!(message_of(UniformGrid1D::new(10, 1.0, 0.0)).contains("x_end"));
        assert!(message_of(UniformGrid1D::new(10, 0.0, f64::NAN)).contains("finite"));
    }

    // ── n_dof ─────────────────────────────────────────────────────────────────

    #[test]
    fn n_dof_equals_n_points() {
        for n in [2, 10, 100, 1000] {
            let grid = UniformGrid1D::new(n, 0.0, 1.0).unwrap();
            assert_eq!(grid.n_dof(), n);
        }
    }

    // ── coordinates ───────────────────────────────────────────────────────────

    #[test]
    fn first_node_at_x_start() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        assert!((grid.coordinates(0)[0] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn last_node_at_x_end() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        assert!((grid.coordinates(4)[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn middle_node_correctly_positioned() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        // dx = 0.25 → node 2 at 0.5
        assert!((grid.coordinates(2)[0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn coordinates_with_non_zero_x_start() {
        let grid = UniformGrid1D::new(3, 1.0, 3.0).unwrap();
        // dx = 1.0 → nodes at 1.0, 2.0, 3.0
        assert!((grid.coordinates(0)[0] - 1.0).abs() < 1e-12);
        assert!((grid.coordinates(1)[0] - 2.0).abs() < 1e-12);
        assert!((grid.coordinates(2)[0] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn coordinates_slice_has_length_one() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        for i in 0..grid.n_dof() {
            assert_eq!(grid.coordinates(i).len(), 1);
        }
    }

    #[test]
    fn coordinates_are_strictly_increasing() {
        let grid = UniformGrid1D::new(10, 0.0, 1.0).unwrap();
        for i in 1..grid.n_dof() {
            assert!(grid.coordinates(i)[0] > grid.coordinates(i - 1)[0]);
        }
    }

    #[test]
    fn coordinates_zero_allocation_returns_reference() {
        // Verify coordinates() returns a slice into the node table,
        // not a newly allocated Vec — checked by testing two calls return
        // the same pointer for the same index.
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        let ptr1 = grid.coordinates(2).as_ptr();
        let ptr2 = grid.coordinates(2).as_ptr();
        assert_eq!(ptr1, ptr2);
    }

    #[test]
    #[should_panic]
    fn coordinates_out_of_bounds_panics() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        let _ = grid.coordinates(5); // index == n_dof → panic
    }

    // ── spatial_dimension ─────────────────────────────────────────────────────

    #[test]
    fn spatial_dimension_is_one() {
        let grid = UniformGrid1D::new(10, 0.0, 1.0).unwrap();
        assert_eq!(grid.spatial_dimension(), 1);
    }

    // ── characteristic_length ─────────────────────────────────────────────────

    #[test]
    fn characteristic_length_equals_dx() {
        // 5 nodes over [0, 1] → dx = 0.25
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        assert!((grid.characteristic_length() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn characteristic_length_halves_when_doubling_nodes() {
        let coarse = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        let fine = UniformGrid1D::new(9, 0.0, 1.0).unwrap();
        let ratio = coarse.characteristic_length() / fine.characteristic_length();
        assert!((ratio - 2.0).abs() < 1e-12);
    }

    #[test]
    fn characteristic_length_scales_with_domain() {
        let unit = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        let large = UniformGrid1D::new(5, 0.0, 4.0).unwrap();
        let ratio = large.characteristic_length() / unit.characteristic_length();
        assert!((ratio - 4.0).abs() < 1e-12);
    }

    // ── Regions ───────────────────────────────────────────────────────────────

    #[test]
    fn the_ends_are_found_by_automatic_and_given_names() {
        let grid = UniformGrid1D::new(5, 0.0, 1.0)
            .and_then(|g| g.with_region_name("x_min", "inlet"))
            .and_then(|g| g.with_region_name("inlet", "feed"))
            .and_then(|g| g.with_region_name("x_min", "feed"))
            .unwrap();
        let [lower, upper] = grid.boundary_regions().unwrap()[..] else {
            panic!("a 1D grid has two ends");
        };
        for name in ["x_min", "inlet", "feed"] {
            assert_eq!(grid.region(name).unwrap(), lower, "{name}");
        }
        assert_eq!(grid.region("x_max").unwrap(), upper);
        assert_eq!(grid.region_aliases().len(), 2);
        assert_eq!(grid.region_name(&lower), "inlet");
        assert_eq!(grid.region_name(&upper), "x_max");
        assert_eq!(grid.boundary_nodes(&upper).unwrap(), [4]);
        // A shared grid keeps its names.
        let shared: std::sync::Arc<dyn Mesh> = std::sync::Arc::new(grid);
        assert_eq!(Mesh::region_name(&shared, &lower), "inlet");
        assert_eq!(Mesh::region(&shared, "feed").unwrap(), lower);
        assert_eq!(Mesh::region_aliases(&shared).len(), 2);
    }

    #[test]
    fn an_unknown_or_ambiguous_name_is_refused() {
        let grid = || UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        let message = |error: OxiflowError| error.to_string();
        let unknown = grid().with_region_name("x_min", "inlet").unwrap();
        let unknown = message(unknown.region("y_min").unwrap_err());
        assert!(unknown.contains("'y_min'") && unknown.contains("inlet, x_max"));
        for (name, alias) in [("x_min", ""), ("x_min", "x_max"), ("y_min", "wall")] {
            assert!(grid().with_region_name(name, alias).is_err(), "{alias}");
        }
        let grid = grid().with_region_name("x_min", "wall").unwrap();
        let error = message(grid.with_region_name("x_max", "wall").unwrap_err());
        assert!(error.contains("designates region x_min"), "{error}");
    }

    // ── Periodic grid ─────────────────────────────────────────────────────────

    #[test]
    fn a_periodic_grid_closes_on_itself_without_a_boundary() {
        let ring = UniformGrid1D::periodic(10, -1.0, 4.0).unwrap();
        assert_eq!((ring.n_dof(), ring.characteristic_length()), (10, 0.5));
        assert_eq!((ring.period(0), ring.period(1)), (Some(5.0), None));
        assert_eq!(ring.coordinates(9), [3.5]);
        assert_eq!(crate::mesh::uniform_spacing(&ring), Some(0.5));
        let end = BoundaryRegion::Face {
            axis: 0,
            side: crate::mesh::FaceSide::Lower,
        };
        assert!(ring.boundary_nodes(&end).is_err());
        assert!(ring.boundary_neighbours(&end).is_err());
        assert!(ring.region("x_min").is_err());
        assert!(ring.with_region_name("x_min", "inlet").is_err());
        let shared = std::sync::Arc::new(UniformGrid1D::periodic(10, 0.0, 5.0).unwrap());
        assert_eq!(Mesh::period(&shared, 0), Some(5.0));

        assert!(UniformGrid1D::periodic(2, 0.0, 1.0).is_err());
        assert!(UniformGrid1D::periodic(10, 1.0, 0.0).is_err());
        assert_eq!(UniformGrid1D::new(3, 0.0, 1.0).unwrap().period(0), None);
    }

    // ── Mesh trait via dyn ────────────────────────────────────────────────────

    #[test]
    fn usable_as_dyn_mesh() {
        let grid: Box<dyn Mesh> = Box::new(UniformGrid1D::new(10, 0.0, 1.0).unwrap());
        assert_eq!(grid.n_dof(), 10);
        assert_eq!(grid.spatial_dimension(), 1);
        assert!((grid.characteristic_length() - 1.0 / 9.0).abs() < 1e-12);
    }

    #[test]
    fn mesh_vec_of_different_grids() {
        let grids: Vec<Box<dyn Mesh>> = vec![
            Box::new(UniformGrid1D::new(10, 0.0, 1.0).unwrap()),
            Box::new(UniformGrid1D::new(50, 0.0, 0.25).unwrap()),
        ];
        assert_eq!(grids[0].n_dof(), 10);
        assert_eq!(grids[1].n_dof(), 50);
    }

    // ── Send + Sync ───────────────────────────────────────────────────────────

    #[test]
    fn uniform_grid_1d_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<UniformGrid1D>();
    }

    // ── INV-1 — no dx/n_points in public API ──────────────────────────────────

    #[test]
    fn inv1_dx_not_accessible_directly() {
        // This test documents INV-1 compliance: the only way to get dx is
        // via characteristic_length(). There is no public `grid.dx` field.
        let grid = UniformGrid1D::new(5, 0.0, 1.0).unwrap();
        let dx = grid.characteristic_length(); // the only correct path
        assert!((dx - 0.25).abs() < 1e-12);
    }

    #[test]
    fn inv1_n_points_not_accessible_directly() {
        // The only way to get the number of nodes is via n_dof().
        let grid = UniformGrid1D::new(7, 0.0, 1.0).unwrap();
        assert_eq!(grid.n_dof(), 7);
    }
}
