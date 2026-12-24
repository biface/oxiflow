//! # Module `mesh::unstructured::simplicial`
//!
//! Meshes of triangles and of tetrahedra
//! ([DD-050](https://github.com/biface/oxiflow/issues/151),
//! [#237](https://github.com/biface/oxiflow/issues/237)).
//!
//! [`UnstructuredMesh2D`] and [`TetrahedralMesh3D`] are two names of one
//! type, [`SimplicialMesh`], whose code does not depend on the dimension.
//!
//! ## What is checked
//!
//! A mesh is checked once, when it is built, and an invalid one is refused
//! with an error that names the element, the node or the facet. Nothing is
//! repaired: an inverted element is the sign of a wrong connectivity, which
//! a silent correction would hide.
//!
//! ## Boundary
//!
//! The boundary is made of the facets, edges in 2D and faces in 3D, that
//! belong to one element only: it is found, not given. Each facet is in one
//! region ([DA-075](https://github.com/biface/oxiflow/issues/234), item 4), so
//! that a vertex at a corner is in several.
//!
//! ## What is stored
//!
//! What a time loop reads: the nodes, the connectivity, the nodes of each
//! region, which a boundary condition asks for at every evaluation. The
//! normals are computed from the vertices of a facet on demand (INV-9,
//! [DQ-078](https://github.com/biface/oxiflow/issues/252)).

use std::borrow::Cow;

use nalgebra::SVector;

use crate::context::error::OxiflowError;
use crate::discretization::Discretization;
use crate::mesh::coordinates::NodeCoordinates;
use crate::mesh::simplex::Simplex;
use crate::mesh::unstructured::FiniteElementMesh;
use crate::mesh::{BoundaryNode, BoundaryRegion, Mesh};

/// A mesh of triangles in the plane.
///
/// # Examples
///
/// The unit square cut along a diagonal, its left side in a region of its
/// own:
///
/// ```rust
/// use oxiflow::mesh::{Discretization, Mesh, NodeCoordinates, UnstructuredMesh2D};
///
/// let nodes = NodeCoordinates::new([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
/// let square = UnstructuredMesh2D::new(nodes, vec![[0, 1, 2], [0, 2, 3]])?;
/// assert_eq!(square.boundary_facets().count(), 4);
///
/// let square = square
///     .with_boundary_regions([([3, 0], 1)])?
///     .with_region_name(1, "inlet")?;
/// let inlet = square.region("inlet").expect("named above");
/// assert_eq!(square.boundary_nodes(&inlet)?, [0, 3]);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
pub type UnstructuredMesh2D = SimplicialMesh<2, 3>;

/// A mesh of tetrahedra in space.
///
/// # Examples
///
/// ```rust
/// use oxiflow::mesh::{Mesh, NodeCoordinates, TetrahedralMesh3D};
///
/// let nodes = NodeCoordinates::new([
///     [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
/// ]);
/// let mesh = TetrahedralMesh3D::new(nodes, vec![[0, 1, 2, 3]])?;
/// let area: f64 = mesh.boundary_facets().map(|f| mesh.facet_geometry(&f).measure).sum();
/// assert!((area - (1.5 + 0.75_f64.sqrt())).abs() < 1e-15);
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
pub type TetrahedralMesh3D = SimplicialMesh<3, 4>;

/// A mesh of simplices of dimension `D`, each with `V = D + 1` vertices; use
/// it as [`UnstructuredMesh2D`] or [`TetrahedralMesh3D`].
///
/// `V` is a parameter because stable Rust cannot write `D + 1` in a type.
/// Another pair of parameters does not compile.
///
/// # Memory layout
///
/// The nodes are in a [`NodeCoordinates`]; the elements are contiguous, `V`
/// indices each (INV-GPU-1 and 2). The regions and their names are read by
/// the CPU only (`GPU-READY: no`).
// GPU-READY: nodes and elements (DA-026 INV-GPU-5); not the regions.
#[derive(Debug, Clone, PartialEq)]
pub struct SimplicialMesh<const D: usize, const V: usize> {
    nodes: NodeCoordinates,
    elements: Vec<[usize; V]>,
    /// Boundary facets, vertices in the order that gives an outward normal.
    facets: Vec<[usize; D]>,
    /// Number of the region of each facet.
    facet_regions: Vec<u32>,
    /// Regions with at least one facet, by increasing number.
    regions: Vec<Region>,
    characteristic_length: f64,
}

/// A region of the boundary.
#[derive(Debug, Clone, PartialEq)]
struct Region {
    number: u32,
    /// Names given to the region, the first being the one displayed.
    names: Vec<String>,
    /// Vertices of its facets, increasing.
    nodes: Vec<usize>,
}

/// A facet of the boundary of a [`SimplicialMesh`]: an edge in 2D, a
/// triangle in 3D.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryFacet<const D: usize> {
    /// Its vertices, in the order that gives an outward normal:
    /// counterclockwise seen from outside in 3D, with the mesh on the left in
    /// 2D.
    pub nodes: [usize; D],
    /// The region it belongs to.
    pub region: BoundaryRegion,
}

/// Outward unit normal and measure of a [`BoundaryFacet`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FacetGeometry<const D: usize> {
    /// Unit vector normal to the facet, out of the mesh. A direction: a
    /// translation of the mesh does not change it.
    pub normal: SVector<f64, D>,
    /// Length of an edge, area of a face.
    pub measure: f64,
}

impl<const D: usize, const V: usize> SimplicialMesh<D, V> {
    /// The mesh of the given nodes and elements, its whole boundary in the
    /// region `Group(0)`.
    ///
    /// The vertices of an element are given in an order of positive measure:
    /// counterclockwise in 2D; in 3D, the edges from the first vertex form a
    /// right-handed frame.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain`, naming what is wrong, if:
    ///
    /// - the nodes do not have `D` coordinates, or there is no element;
    /// - an element names a node that does not exist;
    /// - an element is inverted or flat (its
    ///   [signed measure](Simplex::signed_measure) is not positive), or has a
    ///   coordinate that is not finite;
    /// - two elements lie on the same side of a facet they share: they
    ///   overlap;
    /// - a node belongs to no element: it would be an unknown without an
    ///   equation.
    pub fn new(nodes: NodeCoordinates, elements: Vec<[usize; V]>) -> Result<Self, OxiflowError> {
        const { assert!((D == 2 || D == 3) && V == D + 1, "triangles or tetrahedra") }
        if nodes.dimension() != D {
            return invalid(format!(
                "nodes of {} coordinate(s) for a mesh of dimension {D}",
                nodes.dimension()
            ));
        }
        if elements.is_empty() {
            return invalid("a mesh needs at least one element".to_string());
        }

        let mut used = vec![false; nodes.len()];
        let mut characteristic_length = f64::INFINITY;
        for (e, element) in elements.iter().enumerate() {
            for &node in element {
                match used.get_mut(node) {
                    Some(used) => *used = true,
                    None => {
                        return invalid(format!(
                            "element {e} {element:?} names node {node}, the mesh has {}",
                            nodes.len()
                        ))
                    }
                }
            }
            characteristic_length =
                characteristic_length.min(smallest_height::<D, V>(&nodes, e, element)?);
        }
        if let Some(node) = used.iter().position(|used| !used) {
            return invalid(format!("node {node} belongs to no element"));
        }

        let facets = boundary(&elements)?;
        let facet_regions = vec![0; facets.len()];
        let regions = collect_regions(&facets, &facet_regions, &[]);
        Ok(Self {
            nodes,
            elements,
            facets,
            facet_regions,
            regions,
            characteristic_length,
        })
    }

    /// Moves boundary facets, given by their vertices in any order, into the
    /// region of the given number.
    ///
    /// The other facets stay in their region: those that are never moved are
    /// in region 0. The number is free, the one of a Gmsh physical group for
    /// instance.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain`, naming the facet, if it is not on the
    /// boundary, or if it is given twice with different regions.
    pub fn with_boundary_regions(
        mut self,
        facets: impl IntoIterator<Item = ([usize; D], u32)>,
    ) -> Result<Self, OxiflowError> {
        let mut index: Vec<([usize; D], usize)> = self
            .facets
            .iter()
            .enumerate()
            .map(|(i, &facet)| (sorted(facet).0, i))
            .collect();
        index.sort_unstable();

        let mut given = vec![None; self.facets.len()];
        for (facet, number) in facets {
            let key = sorted(facet).0;
            let Ok(position) = index.binary_search_by(|(other, _)| other.cmp(&key)) else {
                return invalid(format!("{facet:?} is not a facet of the boundary"));
            };
            let i = index[position].1;
            match given[i].replace(number) {
                Some(other) if other != number => {
                    return invalid(format!(
                        "facet {facet:?} is given to regions {other} and {number}"
                    ))
                }
                _ => self.facet_regions[i] = number,
            }
        }
        self.regions = collect_regions(&self.facets, &self.facet_regions, &self.regions);
        Ok(self)
    }

    /// Gives a name to the region `number`.
    ///
    /// A region may have several names; the first one is displayed. The
    /// automatic name `group_<number>` always designates it too.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if no facet is in this region, if the
    /// name is empty, or if it already designates another region.
    pub fn with_region_name(
        mut self,
        number: u32,
        name: impl Into<String>,
    ) -> Result<Self, OxiflowError> {
        let name = name.into();
        if name.is_empty() {
            return invalid(format!("empty name for region {number}"));
        }
        match self.find_name(&name) {
            Some(other) if other == number => return Ok(self),
            Some(other) => {
                return invalid(format!(
                    "'{name}' cannot name region {number}: it designates region {other}"
                ))
            }
            None => {}
        }
        match self.regions.iter_mut().find(|r| r.number == number) {
            Some(region) => region.names.push(name),
            None => {
                return invalid(format!(
                    "'{name}' cannot name region {number}: it has no facet"
                ))
            }
        }
        Ok(self)
    }

    /// The regions of the boundary, by increasing number. Together, they
    /// cover it.
    pub fn boundary_regions(&self) -> impl Iterator<Item = BoundaryRegion> + '_ {
        self.regions.iter().map(|r| BoundaryRegion::Group(r.number))
    }

    /// The region a name designates, given or automatic; `None` if there is
    /// none.
    pub fn region(&self, name: &str) -> Option<BoundaryRegion> {
        self.find_name(name).map(BoundaryRegion::Group)
    }

    /// The name of a region of this mesh: the first one it was given,
    /// `group_<number>` if none was.
    pub fn region_name(&self, region: &BoundaryRegion) -> Option<Cow<'_, str>> {
        let region = self.find_region(region)?;
        Some(match region.names.first() {
            Some(name) => Cow::Borrowed(name),
            None => Cow::Owned(automatic_name(region.number)),
        })
    }

    /// The facets of the boundary.
    pub fn boundary_facets(&self) -> impl Iterator<Item = BoundaryFacet<D>> + '_ {
        self.facets
            .iter()
            .zip(&self.facet_regions)
            .map(|(&nodes, &number)| BoundaryFacet {
                nodes,
                region: BoundaryRegion::Group(number),
            })
    }

    /// Outward normal and measure of a facet, computed from its vertices.
    ///
    /// # Panics
    ///
    /// Panics if the facet names a node this mesh does not have.
    pub fn facet_geometry(&self, facet: &BoundaryFacet<D>) -> FacetGeometry<D> {
        let area = area_vector(facet.nodes.map(|i| vertex(&self.nodes, i)));
        let measure = area.norm();
        FacetGeometry {
            normal: area / measure,
            measure,
        }
    }

    fn find_name(&self, name: &str) -> Option<u32> {
        self.regions
            .iter()
            .find(|r| r.names.iter().any(|n| n == name) || automatic_name(r.number) == name)
            .map(|r| r.number)
    }

    fn find_region(&self, region: &BoundaryRegion) -> Option<&Region> {
        match region {
            BoundaryRegion::Group(number) => self.regions.iter().find(|r| r.number == *number),
            BoundaryRegion::Face { .. } => None,
        }
    }
}

impl<const D: usize, const V: usize> Discretization for SimplicialMesh<D, V> {
    fn n_dof(&self) -> usize {
        self.nodes.len()
    }

    fn spatial_dimension(&self) -> usize {
        D
    }
}

impl<const D: usize, const V: usize> Mesh for SimplicialMesh<D, V> {
    fn coordinates(&self, i: usize) -> &[f64] {
        self.nodes.node(i)
    }

    /// The smallest height of the elements: the distance from a vertex to the
    /// opposite facet.
    ///
    /// This length plays the part of `dx` in the estimates that bound a time
    /// step: the linear function worth one at a vertex and zero on the
    /// opposite facet has a gradient of one over that height. The length of
    /// an edge would be too optimistic for a flattened element, whose edges
    /// are long and whose height is small.
    fn characteristic_length(&self) -> f64 {
        self.characteristic_length
    }

    /// The vertices of the facets of a `Group`, increasing. A vertex shared
    /// by the facets of two regions is in both.
    ///
    /// # Errors
    ///
    /// `OxiflowError::PreconditionFailed` for a region this mesh does not
    /// have.
    fn boundary_nodes(&self, region: &BoundaryRegion) -> Result<Vec<usize>, OxiflowError> {
        self.find_region(region)
            .map(|region| region.nodes.clone())
            .ok_or_else(|| OxiflowError::PreconditionFailed {
                context: "Mesh::boundary_nodes",
                message: format!("this mesh has no boundary region {region:?}"),
            })
    }

    /// Always refused: a node of an unstructured mesh has no neighbour along
    /// the normal.
    fn boundary_neighbours(
        &self,
        _region: &BoundaryRegion,
    ) -> Result<Vec<BoundaryNode>, OxiflowError> {
        Err(OxiflowError::PreconditionFailed {
            context: "Mesh::boundary_neighbours",
            message: "the nodes of an unstructured mesh have no neighbour along the normal"
                .to_string(),
        })
    }
}

impl<const D: usize, const V: usize> FiniteElementMesh for SimplicialMesh<D, V> {
    fn n_elements(&self) -> usize {
        self.elements.len()
    }

    fn element_nodes(&self, e: usize) -> &[usize] {
        &self.elements[e]
    }
}

// ── Construction ──────────────────────────────────────────────────────────────

fn invalid<T>(message: String) -> Result<T, OxiflowError> {
    Err(OxiflowError::InvalidDomain(message))
}

fn automatic_name(number: u32) -> String {
    format!("group_{number}")
}

fn vertex<const D: usize>(nodes: &NodeCoordinates, i: usize) -> SVector<f64, D> {
    SVector::from_column_slice(nodes.node(i))
}

/// Smallest height of element `e`, after checking that its measure is
/// positive.
fn smallest_height<const D: usize, const V: usize>(
    nodes: &NodeCoordinates,
    e: usize,
    element: &[usize; V],
) -> Result<f64, OxiflowError> {
    let vertices = element.map(|i| vertex::<D>(nodes, i));
    let simplex = Simplex::<D>::new(
        vertices[0].into(),
        std::array::from_fn(|k| vertices[k + 1].into()),
    );
    let measure = simplex.signed_measure();
    // Written so that NaN is refused.
    if !(measure > 0.0 && measure.is_finite()) {
        let what = if measure < 0.0 {
            "is inverted"
        } else if measure == 0.0 {
            "is flat"
        } else {
            "has vertices that are not finite"
        };
        return invalid(format!(
            "element {e} {element:?} {what} (signed measure {measure})"
        ));
    }
    let largest_facet = (0..V)
        .map(|k| area_vector(facet_opposite(&vertices, k)).norm())
        .fold(0.0, f64::max);
    Ok(D as f64 * measure / largest_facet)
}

/// The vertices of an element without vertex `k`, in the order that gives an
/// outward normal if the measure of the element is positive.
fn facet_opposite<T: Copy, const D: usize, const V: usize>(element: &[T; V], k: usize) -> [T; D] {
    let mut facet = std::array::from_fn(|i| element[if i < k { i } else { i + 1 }]);
    if k % 2 == 1 {
        facet.swap(D - 2, D - 1);
    }
    facet
}

/// Normal of a facet, of length its measure: a quarter turn clockwise of an
/// edge, half the cross product of two edges of a triangle.
fn area_vector<const D: usize>(vertices: [SVector<f64, D>; D]) -> SVector<f64, D> {
    let a = vertices[1] - vertices[0];
    if D == 2 {
        return SVector::from_fn(|i, _| if i == 0 { a[1] } else { -a[0] });
    }
    let b = vertices[2] - vertices[0];
    SVector::from_fn(|i, _| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        0.5 * (a[j] * b[k] - a[k] * b[j])
    })
}

/// `nodes` in increasing order, and whether that took an odd number of
/// exchanges: two facets of the same vertices have the same normal if they
/// agree on it, opposite normals otherwise.
fn sorted<const D: usize>(mut nodes: [usize; D]) -> ([usize; D], bool) {
    let mut odd = false;
    for i in 1..D {
        for j in (1..=i).rev() {
            if nodes[j - 1] > nodes[j] {
                nodes.swap(j - 1, j);
                odd = !odd;
            }
        }
    }
    (nodes, odd)
}

/// The facets that belong to one element only, in the order of the elements.
fn boundary<const D: usize, const V: usize>(
    elements: &[[usize; V]],
) -> Result<Vec<[usize; D]>, OxiflowError> {
    // Sorted by vertices: the sides of a facet follow each other.
    let mut sides: Vec<([usize; D], bool, usize)> = elements
        .iter()
        .flat_map(|element| (0..V).map(|k| sorted(facet_opposite::<_, D, V>(element, k))))
        .enumerate()
        .map(|(side, (key, odd))| (key, odd, side))
        .collect();
    sides.sort_unstable();

    // Three elements on a facet put two of them on the same side.
    if let Some(pair) = sides
        .windows(2)
        .find(|pair| (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1))
    {
        return invalid(format!(
            "elements {} and {} lie on the same side of facet {:?}: they overlap",
            pair[0].2 / V,
            pair[1].2 / V,
            pair[0].0
        ));
    }

    let mut boundary: Vec<usize> = sides
        .chunk_by(|a, b| a.0 == b.0)
        .filter(|sides| sides.len() == 1)
        .map(|sides| sides[0].2)
        .collect();
    boundary.sort_unstable();
    Ok(boundary
        .into_iter()
        .map(|side| facet_opposite(&elements[side / V], side % V))
        .collect())
}

/// The regions that have a facet, with the names they have in `previous`.
fn collect_regions<const D: usize>(
    facets: &[[usize; D]],
    facet_regions: &[u32],
    previous: &[Region],
) -> Vec<Region> {
    let mut nodes: Vec<(u32, usize)> = facets
        .iter()
        .zip(facet_regions)
        .flat_map(|(facet, &number)| facet.iter().map(move |&node| (number, node)))
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes
        .chunk_by(|a, b| a.0 == b.0)
        .map(|region| {
            let number = region[0].0;
            let names = previous.iter().find(|r| r.number == number);
            Region {
                number,
                names: names.map(|r| r.names.clone()).unwrap_or_default(),
                nodes: region.iter().map(|&(_, node)| node).collect(),
            }
        })
        .collect()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::f64::consts::FRAC_1_SQRT_2;

    use nalgebra::{Vector2, Vector3};

    use super::*;
    use crate::mesh::{AffineTransformation, FaceSide};

    // ── Meshes ───────────────────────────────────────────────────────────────

    /// The cells of an `n × n` grid of unit squares that `keep` accepts, two
    /// triangles each.
    fn triangles(n: usize, keep: impl Fn(usize, usize) -> bool) -> UnstructuredMesh2D {
        let at = |i, j| i + (n + 1) * j;
        let mut elements = Vec::new();
        for j in 0..n {
            for i in (0..n).filter(|&i| keep(i, j)) {
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                elements.extend([[a, b, c], [a, c, d]]);
            }
        }
        let grid = |k| [(k % (n + 1)) as f64, (k / (n + 1)) as f64];
        let (nodes, elements) = compact(grid, elements);
        UnstructuredMesh2D::new(NodeCoordinates::new(nodes), elements).unwrap()
    }

    /// The cells of an `n × n × n` grid of unit cubes that `keep` accepts,
    /// six tetrahedra around a diagonal each.
    fn tetrahedra(n: usize, keep: impl Fn([usize; 3]) -> bool) -> TetrahedralMesh3D {
        let m = n + 1;
        let mut elements = Vec::new();
        for cell in (0..n * n * n).map(|c| [c % n, c / n % n, c / (n * n)]) {
            if !keep(cell) {
                continue;
            }
            let first = cell[0] + m * (cell[1] + m * cell[2]);
            let step = [1, m, m * m];
            // One tetrahedron per order in which the axes are followed.
            for (axes, even) in [
                ([0, 1, 2], true),
                ([1, 2, 0], true),
                ([2, 0, 1], true),
                ([0, 2, 1], false),
                ([2, 1, 0], false),
                ([1, 0, 2], false),
            ] {
                let mut element = [first; 4];
                for k in 0..3 {
                    element[k + 1] = element[k] + step[axes[k]];
                }
                if !even {
                    element.swap(2, 3);
                }
                elements.push(element);
            }
        }
        let grid = |k: usize| [k % m, k / m % m, k / (m * m)].map(|x| x as f64);
        let (nodes, elements) = compact(grid, elements);
        TetrahedralMesh3D::new(NodeCoordinates::new(nodes), elements).unwrap()
    }

    /// The nodes the elements name, and the elements numbered on them.
    fn compact<const D: usize, const V: usize>(
        position: impl Fn(usize) -> [f64; D],
        elements: Vec<[usize; V]>,
    ) -> (Vec<[f64; D]>, Vec<[usize; V]>) {
        let used: BTreeSet<usize> = elements.iter().flatten().copied().collect();
        let used: Vec<usize> = used.into_iter().collect();
        let number = |node| used.binary_search(&node).unwrap();
        let elements = elements.iter().map(|e| e.map(number)).collect();
        (used.iter().map(|&k| position(k)).collect(), elements)
    }

    fn measure<const D: usize, const V: usize>(mesh: &SimplicialMesh<D, V>) -> f64 {
        (0..mesh.n_elements())
            .map(|e| Simplex::<D>::of_element(mesh, e).unwrap().signed_measure())
            .sum()
    }

    fn boundary_measure<const D: usize, const V: usize>(mesh: &SimplicialMesh<D, V>) -> f64 {
        mesh.boundary_facets()
            .map(|f| mesh.facet_geometry(&f).measure)
            .sum()
    }

    /// `Σ (-1)^k · number of simplices of dimension k`.
    fn euler_characteristic<const D: usize, const V: usize>(mesh: &SimplicialMesh<D, V>) -> i64 {
        let mut simplices: BTreeSet<Vec<usize>> = BTreeSet::new();
        for element in &mesh.elements {
            for subset in 1_u32..1 << V {
                let mut nodes: Vec<usize> = (0..V)
                    .filter(|k| subset & (1 << k) != 0)
                    .map(|k| element[k])
                    .collect();
                nodes.sort_unstable();
                simplices.insert(nodes);
            }
        }
        simplices
            .iter()
            .map(|s| if s.len() % 2 == 1 { 1 } else { -1 })
            .sum()
    }

    /// `Σ measure · normal`, zero on a closed boundary, and
    /// `Σ measure · normal · x / D`, the measure of the mesh by the
    /// divergence theorem.
    fn boundary_integrals<const D: usize, const V: usize>(
        mesh: &SimplicialMesh<D, V>,
    ) -> (SVector<f64, D>, f64) {
        let mut closed = SVector::zeros();
        let mut enclosed = 0.0;
        for facet in mesh.boundary_facets() {
            let geometry = mesh.facet_geometry(&facet);
            let flux = geometry.normal * geometry.measure;
            closed += flux;
            enclosed += flux.dot(&vertex(&mesh.nodes, facet.nodes[0])) / D as f64;
        }
        (closed, enclosed)
    }

    // ── Geometry of whole meshes ─────────────────────────────────────────────

    #[test]
    fn polygons_have_their_exact_area_perimeter_and_topology() {
        let square = triangles(3, |_, _| true);
        let l_shape = triangles(4, |i, j| i < 2 || j < 2);
        let ring = triangles(3, |i, j| (i, j) != (1, 1));
        for (mesh, area, perimeter, euler) in [
            (&square, 9.0, 12.0, 1),
            (&l_shape, 12.0, 16.0, 1),
            // The hole has a boundary of its own.
            (&ring, 8.0, 16.0, 0),
        ] {
            assert_eq!(measure(mesh), area);
            assert_eq!(boundary_measure(mesh), perimeter);
            assert_eq!(euler_characteristic(mesh), euler);
            let (closed, enclosed) = boundary_integrals(mesh);
            assert_eq!((closed, enclosed), (Vector2::zeros(), area));
        }
        assert_eq!((square.n_dof(), square.n_elements()), (16, 18));
    }

    #[test]
    fn polyhedra_have_their_exact_volume_area_and_topology() {
        let cube = tetrahedra(2, |_| true);
        let l_shape = tetrahedra(2, |[i, j, _]| i == 0 || j == 0);
        let torus = tetrahedra(3, |[i, j, _]| (i, j) != (1, 1));
        let hollow = tetrahedra(3, |cell| cell != [1, 1, 1]);
        for (mesh, volume, area, euler) in [
            (&cube, 8.0, 24.0, 1),
            (&l_shape, 6.0, 22.0, 1),
            (&torus, 24.0, 64.0, 0),
            (&hollow, 26.0, 60.0, 2),
        ] {
            assert!((measure(mesh) - volume).abs() < 1e-12);
            assert!((boundary_measure(mesh) - area).abs() < 1e-12);
            assert_eq!(euler_characteristic(mesh), euler);
            let (closed, enclosed) = boundary_integrals(mesh);
            assert!(closed.amax() < 1e-12);
            assert!((enclosed - volume).abs() < 1e-12);
        }
    }

    #[test]
    fn a_moved_mesh_keeps_its_geometry() {
        let mesh = tetrahedra(2, |[i, j, _]| i == 0 || j == 0);
        let axis = Vector3::new(1.0, -2.0, 0.5);
        let motion = AffineTransformation::<3>::rotation(&nalgebra::Unit::new_normalize(axis), 1.1)
            .then(&AffineTransformation::translation([5.0, 7.0, -3.0].into()));
        let mut nodes = mesh.nodes.clone();
        nodes.transform(&motion).unwrap();
        let moved = TetrahedralMesh3D::new(nodes, mesh.elements.clone()).unwrap();

        assert!((measure(&moved) - 6.0).abs() < 1e-12);
        assert!((moved.characteristic_length() - mesh.characteristic_length()).abs() < 1e-12);
        for (before, after) in mesh.boundary_facets().zip(moved.boundary_facets()) {
            assert_eq!(before, after);
            let normal = motion.apply_to_direction(&mesh.facet_geometry(&before).normal);
            assert!((moved.facet_geometry(&after).normal - normal).amax() < 1e-12);
        }
    }

    // ── Reference elements ───────────────────────────────────────────────────

    fn triangle() -> UnstructuredMesh2D {
        let nodes = NodeCoordinates::new([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        UnstructuredMesh2D::new(nodes, vec![[0, 1, 2]]).unwrap()
    }

    fn tetrahedron() -> TetrahedralMesh3D {
        let nodes = NodeCoordinates::new([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        TetrahedralMesh3D::new(nodes, vec![[0, 1, 2, 3]]).unwrap()
    }

    #[test]
    fn normals_of_the_reference_triangle_point_outwards() {
        let mesh = triangle();
        let normals: Vec<_> = mesh
            .boundary_facets()
            .map(|f| (f.nodes, mesh.facet_geometry(&f).normal))
            .collect();
        // Opposite to each vertex in turn.
        assert_eq!(normals[0].0, [1, 2]);
        let diagonal = Vector2::repeat(FRAC_1_SQRT_2);
        assert!((normals[0].1 - diagonal).amax() < 1e-15);
        assert_eq!(normals[1], ([2, 0], -Vector2::x()));
        assert_eq!(normals[2], ([0, 1], -Vector2::y()));
    }

    #[test]
    fn normals_of_the_reference_tetrahedron_point_outwards() {
        let mesh = tetrahedron();
        let geometry: Vec<_> = mesh
            .boundary_facets()
            .map(|f| mesh.facet_geometry(&f))
            .collect();
        let diagonal = Vector3::repeat(1.0 / 3.0_f64.sqrt());
        assert!((geometry[0].normal - diagonal).amax() < 1e-15);
        assert!((geometry[0].measure - 0.75_f64.sqrt()).abs() < 1e-15);
        for k in 0..3 {
            assert_eq!(geometry[k + 1].normal, -Vector3::ith(k, 1.0));
            assert_eq!(geometry[k + 1].measure, 0.5);
        }
    }

    #[test]
    fn the_characteristic_length_is_the_smallest_height() {
        // From the right angle to the largest facet.
        assert!((triangle().characteristic_length() - FRAC_1_SQRT_2).abs() < 1e-15);
        let height = 1.0 / 3.0_f64.sqrt();
        assert!((tetrahedron().characteristic_length() - height).abs() < 1e-15);

        // A flattened element counts by its height, not by its edges, and
        // the smallest of the mesh is kept.
        let nodes = NodeCoordinates::new([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [1.0, -1e-3]]);
        let mesh = UnstructuredMesh2D::new(nodes, vec![[0, 1, 2], [0, 3, 1]]).unwrap();
        assert!((mesh.characteristic_length() - 1e-3).abs() < 1e-15);
    }

    // ── Refusals ─────────────────────────────────────────────────────────────

    fn refused<const D: usize, const V: usize>(
        nodes: impl IntoIterator<Item = [f64; D]>,
        elements: Vec<[usize; V]>,
    ) -> String {
        match SimplicialMesh::<D, V>::new(NodeCoordinates::new(nodes), elements) {
            Err(OxiflowError::InvalidDomain(message)) => message,
            other => panic!("{other:?}"),
        }
    }

    const SQUARE: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    #[test]
    fn an_invalid_element_is_named() {
        let first = [0, 1, 2];
        for (second, reason) in [
            ([0, 2, 4], "names node 4, the mesh has 4"),
            ([0, 3, 2], "is inverted (signed measure -0.5)"),
            ([0, 2, 2], "is flat"),
        ] {
            let message = refused(SQUARE, vec![first, second]);
            let expected = format!("element 1 {second:?} {reason}");
            assert!(message.starts_with(&expected), "{message}");
        }
        let mut nodes = SQUARE;
        nodes[3][0] = f64::NAN;
        let message = refused(nodes, vec![first, [0, 2, 3]]);
        assert!(message.contains("element 1") && message.contains("not finite"));
    }

    #[test]
    fn an_inverted_tetrahedron_is_refused() {
        let nodes = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        assert!(refused(nodes, vec![[0, 2, 1, 3]]).contains("is inverted"));
        assert!(refused(nodes, vec![[0, 1, 2, 2]]).contains("is flat"));
    }

    #[test]
    fn overlapping_elements_are_refused() {
        // The same element twice, then two elements above the same edge.
        let message = refused(SQUARE, vec![[0, 1, 2], [0, 2, 3], [1, 2, 0]]);
        assert!(message.contains("elements 0 and 2") && message.contains("overlap"));
        let message = refused(SQUARE, vec![[0, 1, 2], [0, 1, 3]]);
        assert!(message.contains("same side of facet [0, 1]"), "{message}");
    }

    #[test]
    fn a_mesh_without_elements_or_with_a_free_node_is_refused() {
        assert!(refused::<2, 3>(SQUARE, vec![]).contains("at least one element"));
        assert_eq!(
            refused(SQUARE, vec![[0, 1, 2]]),
            "node 3 belongs to no element"
        );
        let nodes = NodeCoordinates::new([[0.0, 0.0, 0.0]; 3]);
        assert!(UnstructuredMesh2D::new(nodes, vec![[0, 1, 2]]).is_err());
    }

    // ── Regions ──────────────────────────────────────────────────────────────

    /// A 2 × 2 square: region 1 on the left, region 7 at the bottom.
    fn tagged() -> UnstructuredMesh2D {
        let mesh = triangles(2, |_, _| true);
        let on = |axis: usize, number: u32| {
            let mesh = &mesh;
            mesh.boundary_facets()
                .filter(move |f| f.nodes.iter().all(|&i| mesh.coordinates(i)[axis] == 0.0))
                .map(move |f| (f.nodes, number))
        };
        let facets: Vec<_> = on(0, 1).chain(on(1, 7)).collect();
        assert_eq!(facets.len(), 4);
        mesh.with_boundary_regions(facets).unwrap()
    }

    #[test]
    fn a_new_mesh_has_one_region() {
        let mesh = triangles(2, |_, _| true);
        let regions: Vec<_> = mesh.boundary_regions().collect();
        assert_eq!(regions, [BoundaryRegion::Group(0)]);
        // Every node but the one in the middle.
        assert_eq!(
            mesh.boundary_nodes(&regions[0]).unwrap(),
            [0, 1, 2, 3, 5, 6, 7, 8]
        );
        assert_eq!(mesh.region_name(&regions[0]).unwrap(), "group_0");
    }

    #[test]
    fn a_corner_belongs_to_the_regions_of_its_facets() {
        let mesh = tagged();
        let regions: Vec<_> = mesh.boundary_regions().collect();
        assert_eq!(regions, [0, 1, 7].map(BoundaryRegion::Group));
        let nodes = |k: usize| mesh.boundary_nodes(&regions[k]).unwrap();
        assert_eq!(nodes(0), [2, 5, 6, 7, 8]);
        assert_eq!(nodes(1), [0, 3, 6]);
        assert_eq!(nodes(2), [0, 1, 2]);

        // Each facet is in one region.
        let count = |region| {
            mesh.boundary_facets()
                .filter(|f| f.region == region)
                .count()
        };
        assert_eq!(
            [0, 1, 7].map(|n| count(BoundaryRegion::Group(n))),
            [4, 2, 2]
        );
    }

    #[test]
    fn a_facet_is_found_whatever_the_order_of_its_vertices() {
        let mesh = tetrahedron()
            .with_boundary_regions([([3, 1, 2], 4), ([2, 3, 1], 4)])
            .unwrap();
        let facet = mesh.boundary_facets().next().unwrap();
        assert_eq!(facet.nodes, [1, 2, 3]);
        assert_eq!(facet.region, BoundaryRegion::Group(4));
    }

    #[test]
    fn a_facet_that_cannot_be_moved_is_refused() {
        let message = |facets: Vec<([usize; 2], u32)>| {
            let mesh = triangles(1, |_, _| true);
            match mesh.with_boundary_regions(facets) {
                Err(OxiflowError::InvalidDomain(message)) => message,
                other => panic!("{other:?}"),
            }
        };
        // The diagonal, a node out of range, and a facet given twice.
        assert!(message(vec![([0, 3], 1)]).contains("[0, 3] is not a facet"));
        assert!(message(vec![([0, 9], 1)]).contains("not a facet"));
        assert!(message(vec![([0, 1], 1), ([1, 0], 2)]).contains("regions 1 and 2"));
    }

    #[test]
    fn a_region_is_found_by_its_names() {
        let mesh = tagged()
            .with_region_name(1, "inlet")
            .unwrap()
            .with_region_name(1, "left")
            .unwrap()
            .with_region_name(1, "inlet")
            .unwrap();
        let inlet = BoundaryRegion::Group(1);
        for name in ["inlet", "left", "group_1"] {
            assert_eq!(mesh.region(name), Some(inlet));
        }
        assert_eq!(mesh.region_name(&inlet).unwrap(), "inlet");
        assert_eq!(
            mesh.region_name(&BoundaryRegion::Group(7)).unwrap(),
            "group_7"
        );
        for name in ["outlet", "group_2", "group_01", ""] {
            assert_eq!(mesh.region(name), None);
        }
        assert_eq!(mesh.region_name(&BoundaryRegion::Group(2)), None);

        // The names stay when other facets are moved.
        let mesh = mesh.with_boundary_regions([([0, 1], 2)]).unwrap();
        assert_eq!(mesh.region("inlet"), Some(inlet));
    }

    #[test]
    fn an_ambiguous_or_useless_name_is_refused() {
        for (number, name, reason) in [
            (7, "inlet", "it designates region 1"),
            (1, "group_7", "it designates region 7"),
            (3, "outlet", "it has no facet"),
            (1, "", "empty name"),
        ] {
            let mesh = tagged().with_region_name(1, "inlet").unwrap();
            let err = mesh.with_region_name(number, name).unwrap_err();
            assert!(err.to_string().contains(reason), "{err}");
        }
    }

    #[test]
    fn a_region_the_mesh_does_not_have_is_refused() {
        let mesh = triangle();
        let face = BoundaryRegion::Face {
            axis: 0,
            side: FaceSide::Lower,
        };
        for region in [face, BoundaryRegion::Group(1)] {
            assert!(matches!(
                mesh.boundary_nodes(&region),
                Err(OxiflowError::PreconditionFailed { .. })
            ));
        }
        assert!(mesh.boundary_neighbours(&BoundaryRegion::Group(0)).is_err());
    }
}
