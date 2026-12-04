//! Setfl (eam/alloy) EAM of one or more atom types, with a periodic
//! orthorhombic box and an immutable set of movable atom IDs. Energies use all
//! atoms. Forces are reported only for the movable atoms. Positions and
//! lengths use Å, and energies use eV.

use std::{panic::catch_unwind, panic::AssertUnwindSafe, ptr, slice, sync::Arc};

mod parallel;
use parallel::ForcePool;

type Vec3 = [f64; 3];
const NEEDS_REBUILD: i32 = 1;
// Misuse: a null or misaligned pointer, a bad length, a panic, a lost worker.
const INVALID: i32 = 2;
// The geometry gives no finite answer: a non-finite position, two atoms at one
// point, or a non-finite energy or force. The caller ends that one search.
const NON_FINITE: i32 = 3;
// No coordinate may lie farther than this many box lengths (per axis) from
// the origin: beyond it the minimum image of a step loses whole box lengths to
// rounding, and a moved atom can look unmoved. Such a geometry is NON_FINITE.
// Within it every step since a build is under 2e6 box lengths, where
// minimum_image is exact to rounding.
const COORDINATE_BOUND: f64 = 1e6;
// What eam_abi_version returns: bumped when an exported signature changes, so
// the adapter refuses a library built from another revision. 2: per-type tables.
const ABI_VERSION: u32 = 2;

#[derive(Clone)]
struct Table {
    intervals: Vec<[f64; 7]>,
    inv_spacing: f64,
    max_x: f64,
}

impl Table {
    // Cubic Hermite interpolation with the knot derivatives and endpoint
    // conventions used by the LAMMPS setfl reader (PairEAM::interpolate).
    fn new(values: &[f64], spacing: f64) -> Option<Self> {
        let n = values.len();
        if n < 4 || !positive(spacing) || !values.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut slope = vec![0.0; n];
        slope[0] = values[1] - values[0];
        slope[1] = 0.5 * (values[2] - values[0]);
        for i in 2..n - 2 {
            slope[i] =
                ((values[i - 2] - values[i + 2]) + 8.0 * (values[i + 1] - values[i - 1])) / 12.0;
        }
        slope[n - 2] = 0.5 * (values[n - 1] - values[n - 3]);
        slope[n - 1] = values[n - 1] - values[n - 2];
        let mut intervals = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let difference = values[i + 1] - values[i];
            let quadratic = 3.0 * difference - 2.0 * slope[i] - slope[i + 1];
            let cubic = slope[i] + slope[i + 1] - 2.0 * difference;
            intervals.push([
                3.0 * cubic / spacing,
                2.0 * quadratic / spacing,
                slope[i] / spacing,
                cubic,
                quadratic,
                slope[i],
                values[i],
            ]);
        }
        Some(Self {
            intervals,
            inv_spacing: 1.0 / spacing,
            max_x: (n - 1) as f64 * spacing,
        })
    }

    #[inline]
    fn interval(&self, x: f64) -> (usize, f64) {
        let p = x * self.inv_spacing + 1.0;
        let m = (p as usize).clamp(1, self.intervals.len());
        (m - 1, (p - m as f64).min(1.0))
    }

    #[inline]
    fn sample(&self, index: usize, p: f64) -> (f64, f64) {
        let c = &self.intervals[index];
        let value = ((c[3] * p + c[4]) * p + c[5]) * p + c[6];
        let derivative = (c[0] * p + c[1]) * p + c[2];
        (value, derivative)
    }

    fn embedding(&self, rho: f64) -> (f64, f64) {
        let (i, p) = self.interval(rho);
        let (mut energy, derivative) = self.sample(i, p);
        if rho > self.max_x {
            energy += (rho - self.max_x) * derivative;
        }
        (energy, derivative)
    }
}

/// The handle's immutable atom types and per-type tables, as LAMMPS
/// pair_style eam/alloy maps a setfl file onto types: each type's embedding
/// F_t(rho) and density rho_t(r), and r*phi_ab(r) for each unordered type pair.
/// The density and r*phi tables share one r grid.
struct Model {
    types: Vec<usize>,
    embedding: Vec<Table>,
    density: Vec<Table>,
    // Pair (a, b), a >= b, at a * (a + 1) / 2 + b: setfl's own order.
    rphi: Vec<Table>,
}

impl Model {
    #[inline]
    fn rphi(&self, a: usize, b: usize) -> &Table {
        let (high, low) = if a >= b { (a, b) } else { (b, a) };
        &self.rphi[high * (high + 1) / 2 + low]
    }

    #[inline]
    fn embedding(&self, atom: usize, rho: f64) -> (f64, f64) {
        self.embedding[self.types[atom]].embedding(rho)
    }

    // The density each atom of pair (i, j) gets from the other, and the pair
    // energy, at r: rho_{type j} at i, rho_{type i} at j, phi_{type i, type j}.
    #[inline]
    fn background(&self, i: usize, j: usize, r: f64) -> (f64, f64, f64) {
        let (ti, tj) = (self.types[i], self.types[j]);
        let (index, p) = self.density[tj].interval(r);
        let rho_i = self.density[tj].sample(index, p).0;
        let rho_j = if ti == tj {
            rho_i
        } else {
            self.density[ti].sample(index, p).0
        };
        (rho_i, rho_j, self.rphi(ti, tj).sample(index, p).0 / r)
    }
}

/// One listed pair within the cutoff: what it adds to each atom's density and
/// to the energy, and its force terms, in LAMMPS PairEAM::compute's order.
pub(crate) struct Value {
    pub i: usize,
    pub j: usize,
    pub vector: Vec3, // direction from j to i; the force on i once forces are made
    pub rho_i: f64,   // rho_{type j}(r), added to atom i's density
    pub rho_j: f64,   // rho_{type i}(r), added to atom j's density
    pub phi: f64,
    density_derivative_i: f64, // of rho_i
    density_derivative_j: f64, // of rho_j
    pair_derivative: f64,
}

impl Value {
    // -dE/dr along the pair: F'_i rho'_{type j} + F'_j rho'_{type i} + phi'.
    #[inline]
    pub fn multiplier(&self, embedding_derivative: &[f64]) -> f64 {
        -(embedding_derivative[self.i] * self.density_derivative_i
            + embedding_derivative[self.j] * self.density_derivative_j
            + self.pair_derivative)
    }
}

/// Sample a listed pair displaced by `displacement` since the list was made:
/// None beyond the cutoff, NON_FINITE for two atoms at one point.
#[inline]
fn sample_pair(
    pair: &Pair,
    displacement: &[Vec3],
    cutoff_sq: f64,
    model: &Model,
) -> Result<Option<Value>, i32> {
    let (i, j) = (pair.i, pair.j);
    let dd = subtract(displacement[i], displacement[j]);
    let d: Vec3 = std::array::from_fn(|k| pair.initial_separation[k] + dd[k]);
    let rsq = norm_sq(d);
    if rsq >= cutoff_sq {
        return Ok(None);
    }
    if !positive(rsq) {
        return Err(NON_FINITE);
    }
    let r = rsq.sqrt();
    let inverse = 1.0 / r;
    let (ti, tj) = (model.types[i], model.types[j]);
    let (index, p) = model.density[tj].interval(r);
    let (rho_i, density_derivative_i) = model.density[tj].sample(index, p);
    // Two atoms of one type get the same density from each other: one sample.
    let (rho_j, density_derivative_j) = if ti == tj {
        (rho_i, density_derivative_i)
    } else {
        model.density[ti].sample(index, p)
    };
    let (rphi, rphi_derivative) = model.rphi(ti, tj).sample(index, p);
    let phi = rphi * inverse;
    Ok(Some(Value {
        i,
        j,
        vector: d.map(|x| x * inverse),
        rho_i,
        rho_j,
        phi,
        density_derivative_i,
        density_derivative_j,
        pair_derivative: rphi_derivative * inverse - phi * inverse,
    }))
}

fn positive(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

// False for a NaN coordinate too.
fn within_bound(position: Vec3, lengths: Vec3) -> bool {
    (0..3).all(|k| position[k].abs() <= COORDINATE_BOUND * lengths[k])
}

fn subtract(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn minimum_image(mut d: Vec3, lengths: Vec3) -> Vec3 {
    for k in 0..3 {
        if d[k].abs() > 0.5 * lengths[k] {
            d[k] -= lengths[k] * (d[k] / lengths[k]).round();
        }
    }
    d
}

fn norm_sq(v: Vec3) -> f64 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

#[derive(Clone, Copy)]
struct Pair {
    i: usize,
    j: usize,
    initial_separation: Vec3,
}

impl Pair {
    // None only for bad IDs (misuse). Two atoms at one point (rsq = 0) are a
    // geometry, not misuse: the pair is kept and evaluation reports NON_FINITE.
    fn from_ids(ids: [i32; 2], xyz: &[Vec3], lengths: Vec3) -> Option<(Self, f64)> {
        let [i, j] = ids.map(|id| id as usize);
        if i == j || i >= xyz.len() || j >= xyz.len() {
            return None;
        }
        let initial_separation = minimum_image(subtract(xyz[i], xyz[j]), lengths);
        let rsq = norm_sq(initial_separation);
        Some((
            Self {
                i,
                j,
                initial_separation,
            },
            rsq,
        ))
    }
}

/// Opaque, exclusively called evaluator. Each handle can own an independent force pool.
pub struct Eam {
    model: Arc<Model>,
    lengths: Vec3,
    cutoff_sq: f64,
    max_step_sq: f64,
    initial: Vec<Vec3>,
    movable: Vec<u8>,
    moving_ids: Vec<usize>,
    affected: Vec<usize>,
    pairs: Arc<Vec<Pair>>,
    constant_energy: f64,
    // Two background atoms at one point: no finite energy until a rebuild.
    coincident_background: bool,
    fixed_pair_energy: f64,
    fixed_embedding: Vec<f64>,
    fixed_density: Vec<f64>,
    displacement: Arc<Vec<Vec3>>,
    rho: Vec<f64>,
    embedding_derivative: Arc<Vec<f64>>,
    interactions: Vec<Value>,
    pool: Option<ForcePool>,
    requested_threads: usize,
    last_serial_pairs: usize,
}

impl Eam {
    #[allow(clippy::too_many_arguments)]
    fn new(
        initial: &[Vec3],
        lengths: Vec3,
        movable: &[u8],
        neighbors: &[[i32; 2]],
        model: Model,
        cutoff: f64,
        skin: f64,
    ) -> Option<Self> {
        let n = initial.len();
        let ntypes = model.embedding.len();
        if n == 0
            || n > i32::MAX as usize
            || movable.len() != n
            || model.types.len() != n
            || ntypes == 0
            || model.density.len() != ntypes
            || model.rphi.len() != ntypes * (ntypes + 1) / 2
            || model.types.iter().any(|&t| t >= ntypes)
            || model.density.iter().chain(&model.rphi).any(|table| {
                (table.inv_spacing, table.intervals.len())
                    != (
                        model.density[0].inv_spacing,
                        model.density[0].intervals.len(),
                    )
            })
            || !positive(cutoff)
            || !positive(cutoff * cutoff)
            || !positive(skin)
            || !lengths
                .iter()
                .all(|&v| v.is_finite() && v > 2.0 * (cutoff + skin))
            || !initial.iter().flatten().all(|v| v.is_finite())
            || movable.iter().any(|&m| m > 1)
        {
            return None;
        }
        let moving_ids = (0..n).filter(|&i| movable[i] != 0).collect::<Vec<_>>();
        let mut affected_mask = movable.to_vec();
        let mut pairs = Vec::new();
        let mut fixed_density = vec![0.0; n];
        let mut fixed_pair_energy = 0.0;
        let mut coincident_background = false;
        let cutoff_sq = cutoff * cutoff;
        for &ids in neighbors {
            let (pair, rsq) = Pair::from_ids(ids, initial, lengths)?;
            let (i, j) = (pair.i, pair.j);
            if movable[i] != 0 || movable[j] != 0 {
                // A coincident pair here is caught when it is evaluated.
                affected_mask[i] = 1;
                affected_mask[j] = 1;
                pairs.push(pair);
            } else if !positive(rsq) {
                coincident_background = true;
            } else if rsq < cutoff_sq {
                let (rho_i, rho_j, phi) = model.background(i, j, rsq.sqrt());
                fixed_density[i] += rho_i;
                fixed_density[j] += rho_j;
                fixed_pair_energy += phi;
            }
        }
        let fixed_embedding = fixed_density
            .iter()
            .enumerate()
            .map(|(i, &rho)| model.embedding(i, rho).0)
            .collect::<Vec<_>>();
        let (affected, constant_energy) =
            background_energy(&affected_mask, fixed_pair_energy, &fixed_embedding);
        let interactions = Vec::with_capacity(pairs.len());
        Some(Self {
            model: Arc::new(model),
            lengths,
            cutoff_sq,
            max_step_sq: (skin * 0.5).powi(2),
            initial: initial.to_vec(),
            movable: movable.to_vec(),
            moving_ids,
            affected,
            pairs: Arc::new(pairs),
            constant_energy,
            coincident_background,
            fixed_pair_energy,
            fixed_embedding,
            fixed_density,
            displacement: Arc::new(vec![[0.0; 3]; n]),
            rho: vec![0.0; n],
            embedding_derivative: Arc::new(vec![0.0; n]),
            interactions,
            pool: None,
            requested_threads: 1,
            last_serial_pairs: 0,
        })
    }

    fn refresh_mobile(&mut self, xyz: &[Vec3], neighbors: &[[i32; 2]]) -> Result<(), i32> {
        if xyz.len() != self.initial.len() {
            return Err(INVALID);
        }
        for (i, &position) in xyz.iter().enumerate() {
            if !position.iter().all(|x| x.is_finite()) {
                return Err(INVALID);
            }
            if self.movable[i] == 0
                && position != self.initial[i]
                && minimum_image(subtract(position, self.initial[i]), self.lengths) != [0.0; 3]
            {
                return Err(NEEDS_REBUILD);
            }
        }
        let mut affected_mask = self.movable.clone();
        let mut pairs = Vec::with_capacity(neighbors.len());
        let mut seen = std::collections::HashSet::with_capacity(neighbors.len());
        for &ids in neighbors {
            let (pair, _) = Pair::from_ids(ids, xyz, self.lengths).ok_or(INVALID)?;
            if self.movable[pair.i] == 0 && self.movable[pair.j] == 0
                || !seen.insert((pair.i.min(pair.j), pair.i.max(pair.j)))
            {
                return Err(INVALID);
            }
            affected_mask[pair.i] = 1;
            affected_mask[pair.j] = 1;
            pairs.push(pair);
        }
        // An entering frozen neighbor becomes a variable embedding term, using its
        // cached frozen density as a base. A leaving one reverts to F(rho_frozen).
        let (affected, constant_energy) = background_energy(
            &affected_mask,
            self.fixed_pair_energy,
            &self.fixed_embedding,
        );
        self.resize_pool(self.requested_threads, pairs.len())?;
        self.affected = affected;
        self.constant_energy = constant_energy;
        self.pairs = Arc::new(pairs);
        for &i in &self.moving_ids {
            self.initial[i] = xyz[i];
        }
        Ok(())
    }

    fn evaluate(&mut self, xyz: &[Vec3], forces: &mut [Vec3]) -> Result<f64, i32> {
        let displacement = Arc::get_mut(&mut self.displacement).ok_or(INVALID)?;
        for (i, (&position, &reference)) in xyz.iter().zip(&self.initial).enumerate() {
            if !within_bound(position, self.lengths) {
                return Err(NON_FINITE);
            }
            if position == reference {
                if self.movable[i] != 0 {
                    displacement[i] = [0.0; 3];
                }
                continue;
            }
            if !position.iter().all(|v| v.is_finite()) {
                return Err(NON_FINITE);
            }
            let d = minimum_image(subtract(position, reference), self.lengths);
            if self.movable[i] == 0 && d != [0.0; 3] || norm_sq(d) > self.max_step_sq {
                return Err(NEEDS_REBUILD);
            }
            displacement[i] = d;
        }
        if self.coincident_background {
            return Err(NON_FINITE);
        }
        let mut energy = self.constant_energy;
        for &i in &self.affected {
            self.rho[i] = self.fixed_density[i];
        }
        if let Some(pool) = &mut self.pool {
            pool.sample(&self.pairs, &self.displacement)?;
            // Preserve the original pair and atom summation order, independent of scheduling.
            for pair in pool.values() {
                self.rho[pair.i] += pair.rho_i;
                self.rho[pair.j] += pair.rho_j;
                energy += pair.phi;
            }
            let derivatives = Arc::get_mut(&mut self.embedding_derivative).ok_or(INVALID)?;
            for &i in &self.affected {
                let (value, derivative) = self.model.embedding(i, self.rho[i]);
                energy += value;
                derivatives[i] = derivative;
            }
            pool.forces(&self.embedding_derivative)?;
            forces.fill([0.0; 3]);
            for pair in pool.values() {
                for k in 0..3 {
                    forces[pair.i][k] += pair.vector[k];
                    forces[pair.j][k] -= pair.vector[k];
                }
            }
            let energy = self.finish(energy, forces)?;
            // Only an accepted call changes what eam_worker_pairs reports.
            if let Some(pool) = &mut self.pool {
                pool.commit_counts();
            }
            return Ok(energy);
        }
        self.interactions.clear();
        for pair in self.pairs.iter() {
            let Some(value) = sample_pair(pair, displacement, self.cutoff_sq, &self.model)? else {
                continue;
            };
            self.rho[value.i] += value.rho_i;
            self.rho[value.j] += value.rho_j;
            energy += value.phi;
            self.interactions.push(value);
        }
        let derivatives = Arc::get_mut(&mut self.embedding_derivative).ok_or(INVALID)?;
        for &i in &self.affected {
            let (value, derivative) = self.model.embedding(i, self.rho[i]);
            energy += value;
            derivatives[i] = derivative;
        }
        forces.fill([0.0; 3]);
        for pair in &self.interactions {
            let (i, j) = (pair.i, pair.j);
            let multiplier = pair.multiplier(derivatives);
            // Accumulate both ends in one pass; constrained forces are masked below.
            for k in 0..3 {
                let force = multiplier * pair.vector[k];
                forces[i][k] += force;
                forces[j][k] -= force;
            }
        }
        let energy = self.finish(energy, forces)?;
        // Only an accepted call changes what eam_worker_pairs reports.
        self.last_serial_pairs = self.interactions.len();
        Ok(energy)
    }

    fn finish(&self, energy: f64, forces: &mut [Vec3]) -> Result<f64, i32> {
        for &i in &self.affected {
            if self.movable[i] == 0 {
                forces[i] = [0.0; 3];
            }
        }
        if !energy.is_finite()
            || self
                .moving_ids
                .iter()
                .any(|&i| !forces[i].iter().all(|v| v.is_finite()))
        {
            return Err(NON_FINITE);
        }
        Ok(energy)
    }

    fn set_threads(&mut self, count: usize) -> Result<(), i32> {
        if count == 0 {
            return Err(INVALID);
        }
        self.resize_pool(count, self.pairs.len())?;
        self.requested_threads = count;
        Ok(())
    }

    fn resize_pool(&mut self, requested: usize, pair_count: usize) -> Result<(), i32> {
        let available = requested.min(pair_count).max(1);
        if available == self.pool.as_ref().map_or(1, ForcePool::len) {
            return Ok(());
        }
        self.pool = if available > 1 {
            Some(ForcePool::new(
                available,
                pair_count,
                self.cutoff_sq,
                &self.model,
            )?)
        } else {
            None
        };
        Ok(())
    }
}

fn background_energy(
    affected_mask: &[u8],
    fixed_pair_energy: f64,
    fixed_embedding: &[f64],
) -> (Vec<usize>, f64) {
    let mut affected = Vec::new();
    let mut energy = fixed_pair_energy;
    for (i, &active) in affected_mask.iter().enumerate() {
        if active != 0 {
            affected.push(i);
        } else {
            energy += fixed_embedding[i];
        }
    }
    (affected, energy)
}

// FFI arrays must point to aligned allocations valid for the specified sizes,
// and outputs must be disjoint from all other arguments. Reject null pointers
// and lengths which cannot be represented by a Rust slice before using them.
unsafe fn input<'a, T>(p: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        return Some(&[]);
    }
    if p.is_null()
        || (p as usize) % std::mem::align_of::<T>() != 0
        || len > isize::MAX as usize / std::mem::size_of::<T>()
    {
        return None;
    }
    Some(slice::from_raw_parts(p, len))
}

// `count` tables of `points` raw knots each, laid end to end at `values`.
unsafe fn tables(
    values: *const f64,
    count: usize,
    points: usize,
    spacing: f64,
) -> Option<Vec<Table>> {
    let all = input(values, count.checked_mul(points)?)?;
    if points == 0 {
        return None;
    }
    all.chunks_exact(points)
        .map(|knots| Table::new(knots, spacing))
        .collect()
}

/// Return ABI_VERSION, which changes whenever an exported signature does.
#[no_mangle]
pub extern "C" fn eam_abi_version() -> u32 {
    ABI_VERSION
}

/// Create the evaluator from a complete unique, unordered neighbor-pair list
/// through cutoff + skin. IDs are zero-based. `types` gives each atom's type,
/// zero-based and under `ntypes`. Tables contain raw setfl knots, laid end to
/// end: `ntypes` embedding tables F_t(rho) of `nrho` knots, `ntypes` density
/// tables rho_t(r) of `nr` knots, and ntypes * (ntypes + 1) / 2 tables
/// r*phi_ab(r) of `nr` knots, pair (a, b) with a >= b at a * (a + 1) / 2 + b
/// (setfl's order). Atom i gets rho_{type j} from atom j, and adds
/// F_{type i}(rho_i) to the energy, as LAMMPS pair_style eam/alloy computes.
/// Returns null on invalid inputs (a bad pointer, length, ID, type, table or
/// box, a cutoff whose square is not positive and finite, or a non-finite
/// position). Two atoms at one point, or a coordinate beyond COORDINATE_BOUND
/// box lengths, are not invalid input: the handle is created and eam_eval
/// returns 3 (NON_FINITE). No caller-owned arrays are retained.
///
/// # Safety
/// The contiguous arrays must have the sizes documented by the arguments.
#[no_mangle]
pub unsafe extern "C" fn eam_create(
    n: usize,
    xyz: *const f64,
    lengths: *const f64,
    movable: *const u8,
    types: *const i32,
    ntypes: usize,
    npairs: usize,
    pairs: *const i32,
    nrho: usize,
    drho: f64,
    embedding: *const f64,
    nr: usize,
    dr: f64,
    density: *const f64,
    rphi: *const f64,
    cutoff: f64,
    skin: f64,
) -> *mut Eam {
    let result = catch_unwind(|| {
        let lengths: Vec3 = input(lengths, 3)?.try_into().ok()?;
        let types = input(types, n)?
            .iter()
            .map(|&t| usize::try_from(t).ok())
            .collect::<Option<Vec<_>>>()?;
        let model = Model {
            types,
            embedding: tables(embedding, ntypes, nrho, drho)?,
            density: tables(density, ntypes, nr, dr)?,
            rphi: tables(
                rphi,
                ntypes.checked_mul(ntypes.checked_add(1)?)? / 2,
                nr,
                dr,
            )?,
        };
        Eam::new(
            input(xyz.cast::<Vec3>(), n)?,
            lengths,
            input(movable, n)?,
            input(pairs.cast::<[i32; 2]>(), npairs)?,
            model,
            cutoff,
            skin,
        )
    });
    match result {
        Ok(Some(engine)) => Box::into_raw(Box::new(engine)),
        _ => ptr::null_mut(),
    }
}

/// Return 0 for success, 1 if the caller must rebuild at this geometry, 2 for
/// misuse it can detect (a null handle; a null or misaligned xyz, energy or
/// forces pointer; a panic; a lost force worker), and 3 if the geometry gives
/// no finite answer (a non-finite position, a coordinate farther than
/// COORDINATE_BOUND box lengths from the origin, two atoms at one point, a
/// non-finite energy or force). The handle itself is only checked for null: a
/// dangling or misaligned handle is undefined behaviour, not status 2. Discard
/// outputs when status is nonzero. A change of
/// cell, species, potential, or mobile mask requires a new handle.
///
/// # Safety
/// The handle must be null or a live handle from eam_create, used exclusively
/// during this call. xyz and forces must have 3*n doubles and energy must have
/// one, all in disjoint allocations.
#[no_mangle]
pub unsafe extern "C" fn eam_eval(
    handle: *mut Eam,
    xyz: *const f64,
    energy: *mut f64,
    forces: *mut f64,
) -> i32 {
    if handle.is_null()
        || energy.is_null()
        || forces.is_null()
        || (energy as usize) % std::mem::align_of::<f64>() != 0
        || (forces as usize) % std::mem::align_of::<f64>() != 0
    {
        return INVALID;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let engine = &mut *handle;
        let n = engine.initial.len();
        let Some(x) = input(xyz.cast::<Vec3>(), n) else {
            return INVALID;
        };
        let f = slice::from_raw_parts_mut(forces.cast::<Vec3>(), n);
        match engine.evaluate(x, f) {
            Ok(value) => {
                *energy = value;
                0
            }
            Err(code) => code,
        }
    }))
    .unwrap_or(INVALID)
}

/// # Safety
/// Accepts null or a handle returned by eam_create that has not been destroyed.
#[no_mangle]
pub unsafe extern "C" fn eam_destroy(handle: *mut Eam) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Install a new Verlet list containing exactly the unique zero-based unordered
/// pairs through cutoff + skin that touch at least one mobile atom at xyz.
/// Atom types, mask, box and potential belong to the original handle. Zero
/// means refreshed, one means a fixed coordinate changed (rebuild the full
/// handle), and two means invalid input. Errors leave the old geometry usable.
/// A pair of atoms at one point is not invalid input: it is listed, and
/// eam_eval returns 3 (NON_FINITE) while the atoms coincide.
///
/// # Safety
/// The handle must be live and used exclusively. xyz holds 3*n doubles.
/// pairs holds 2*npairs int32 values and may be null for an empty list.
#[no_mangle]
pub unsafe extern "C" fn eam_refresh_mobile(
    handle: *mut Eam,
    xyz: *const f64,
    npairs: usize,
    pairs: *const i32,
) -> i32 {
    let Some(eam) = handle.as_mut() else {
        return INVALID;
    };
    catch_unwind(AssertUnwindSafe(|| {
        let x = input(xyz.cast::<Vec3>(), eam.initial.len()).ok_or(INVALID)?;
        let list = input(pairs.cast::<[i32; 2]>(), npairs).ok_or(INVALID)?;
        eam.refresh_mobile(x, list)
    }))
    .unwrap_or(Err(INVALID))
    .map_or_else(|code| code, |()| 0)
}

/// Set the number of native compute workers for this handle. One selects the scalar path.
/// Call before the first evaluation or between evaluations while the handle is idle.
///
/// # Safety
/// The live handle must be owned exclusively by the caller.
#[no_mangle]
pub unsafe extern "C" fn eam_set_threads(handle: *mut Eam, count: usize) -> i32 {
    let Some(eam) = handle.as_mut() else {
        return INVALID;
    };
    catch_unwind(AssertUnwindSafe(|| eam.set_threads(count)))
        .ok()
        .and_then(Result::ok)
        .map_or(INVALID, |()| 0)
}

/// Write the per-worker number of pairs actually evaluated within the force cutoff
/// on the last successful call. Returns the required output length; caller may pass
/// a null output to query it. Scalar evaluation counts as one worker.
///
/// # Safety
/// The handle must be live and idle. A nonnull output must hold capacity size_t values.
#[no_mangle]
pub unsafe extern "C" fn eam_worker_pairs(
    handle: *const Eam,
    output: *mut usize,
    capacity: usize,
) -> usize {
    let Some(eam) = handle.as_ref() else {
        return 0;
    };
    let n = eam.pool.as_ref().map_or(1, ForcePool::len);
    if !output.is_null() && capacity >= n {
        let counts = slice::from_raw_parts_mut(output, n);
        if let Some(pool) = &eam.pool {
            for (dst, count) in counts.iter_mut().zip(pool.counts()) {
                *dst = count;
            }
        } else {
            counts[0] = eam.last_serial_pairs;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    // A crosses a periodic boundary to interact with B. C lies beyond A's
    // cutoff and still contributes to B's embedding derivative.
    const XYZ: [Vec3; 4] = [
        [9.85, 5.0, 5.0],
        [0.9, 5.0, 5.0],
        [2.7, 5.0, 5.0],
        [6.2, 5.0, 5.0],
    ];
    const LENGTHS: Vec3 = [10.0; 3];
    const CUTOFF: f64 = 2.15;
    const SKIN: f64 = 0.8;

    fn engine<const N: usize>(mask: [u8; N], xyz: &[Vec3; N]) -> Eam {
        let mut pairs = Vec::new();
        for i in 0..N {
            for j in 0..i {
                if norm_sq(minimum_image(subtract(xyz[i], xyz[j]), LENGTHS))
                    <= (CUTOFF + SKIN).powi(2)
                {
                    pairs.push([i as i32, j as i32]);
                }
            }
        }
        let grid: Vec<f64> = (0..100).map(|i| i as f64 * 0.05).collect();
        let samples = |f: fn(f64) -> f64| {
            Table::new(&grid.iter().copied().map(f).collect::<Vec<_>>(), 0.05).unwrap()
        };
        Eam::new(
            xyz,
            LENGTHS,
            &mask,
            &pairs,
            one_type(
                N,
                samples(|rho| rho * rho),
                samples(|r| (-r).exp()),
                samples(|r| 0.3 * r * r),
            ),
            CUTOFF,
            SKIN,
        )
        .unwrap()
    }

    // Every one of n atoms of the one type these tables describe.
    fn one_type(n: usize, embedding: Table, density: Table, rphi: Table) -> Model {
        Model {
            types: vec![0; n],
            embedding: vec![embedding],
            density: vec![density],
            rphi: vec![rphi],
        }
    }

    #[test]
    fn frozen_density_contributes_to_energy_and_force() {
        let mut local = engine([1, 0, 0, 0], &XYZ);
        let mut full = engine([1, 1, 1, 1], &XYZ);
        let mut xyz = XYZ;
        xyz[0][0] = 0.09;
        let mut local_forces = [[0.0; 3]; 4];
        let mut full_forces = [[0.0; 3]; 4];
        let elocal = local.evaluate(&xyz, &mut local_forces).unwrap();
        let efull = full.evaluate(&xyz, &mut full_forces).unwrap();
        assert!((elocal - efull).abs() < 1e-13);
        assert!((local_forces[0][0] - full_forces[0][0]).abs() < 1e-13);
        assert!(local_forces[1..].iter().all(|&f| f == [0.0; 3]));
        let h = 1e-6;
        xyz[0][0] += h;
        let upper = local.evaluate(&xyz, &mut full_forces).unwrap();
        xyz[0][0] -= 2.0 * h;
        let lower = local.evaluate(&xyz, &mut full_forces).unwrap();
        assert!((local_forces[0][0] + (upper - lower) / (2.0 * h)).abs() < 1e-9);
    }

    #[test]
    fn rebuild_guard_and_periodic_equivalence() {
        let mut local = engine([1, 0, 0, 0], &XYZ);
        let mut xyz = XYZ;
        let mut forces = [[0.0; 3]; 4];
        let reference = local.evaluate(&xyz, &mut forces).unwrap();
        xyz[1][1] += LENGTHS[1];
        assert_eq!(reference, local.evaluate(&xyz, &mut forces).unwrap());
        xyz[1][1] += 0.01;
        assert_eq!(Err(NEEDS_REBUILD), local.evaluate(&xyz, &mut forces));
        xyz = XYZ;
        xyz[0][1] += SKIN * 0.51;
        assert_eq!(Err(NEEDS_REBUILD), local.evaluate(&xyz, &mut forces));
        xyz[0][1] = f64::NAN;
        assert_eq!(Err(NON_FINITE), local.evaluate(&xyz, &mut forces));
        assert_eq!(reference, local.evaluate(&XYZ, &mut forces).unwrap());
    }

    #[test]
    fn every_thread_evaluates_pairs_and_reproduces_serial_results() {
        let xyz: [Vec3; 12] = std::array::from_fn(|i| {
            [
                3.0 + (i % 3) as f64 * 0.73,
                3.0 + (i / 3 % 2) as f64 * 0.68,
                5.0 + (i / 6) as f64 * 0.74,
            ]
        });
        let mask = std::array::from_fn(|i| u8::from(i % 3 == 0));
        let mut serial = engine(mask, &xyz);
        let mut parallel = engine(mask, &xyz);
        for threads in [2, 4, 8, 1] {
            parallel.set_threads(threads).unwrap();
            for iteration in 0..5 {
                let mut trial = xyz;
                trial[0][1] += 0.06 * iteration as f64;
                let mut f_serial = [[0.0; 3]; 12];
                let mut f_pool = [[0.0; 3]; 12];
                let expected = serial.evaluate(&trial, &mut f_serial).unwrap();
                assert_eq!(expected, parallel.evaluate(&trial, &mut f_pool).unwrap());
                assert_eq!(f_serial, f_pool);
                let mut counts = [0; 8];
                let n = unsafe { eam_worker_pairs(&parallel, counts.as_mut_ptr(), counts.len()) };
                assert_eq!(n, threads);
                assert!(counts[..n].iter().all(|&n| n > 0));
                assert_eq!(counts[..n].iter().sum::<usize>(), serial.last_serial_pairs);
            }
        }
        assert!(parallel.set_threads(0).is_err());
    }

    #[test]
    fn coordinates_beyond_the_bound_are_non_finite() {
        let mut eam = engine([1, 0, 0, 0], &XYZ);
        let mut forces = [[0.0; 3]; 4];
        let reference = eam.evaluate(&XYZ, &mut forces).unwrap();
        let far = 1.0000000000000016e308;
        let beyond = COORDINATE_BOUND * LENGTHS[0] * (1.0 + 1e-12);
        // A movable atom far away, onto its own wrapped image, or just past
        // the bound; a frozen atom moved far away (it must not look unmoved).
        for (atom, x) in [(0, far), (0, -far), (0, far % LENGTHS[0]), (0, beyond), (2, far)] {
            let mut moved = XYZ;
            moved[atom][0] = x;
            if atom == 0 && x == far % LENGTHS[0] {
                moved[1][0] = far; // two atoms at one point, one far beyond
            }
            assert_eq!(eam.evaluate(&moved, &mut forces), Err(NON_FINITE), "{atom} {x}");
        }
        assert_eq!(eam.evaluate(&XYZ, &mut forces).unwrap(), reference);
    }

    #[test]
    fn a_cutoff_whose_square_underflows_is_refused() {
        let grid: Vec<f64> = (0..100).map(|i| i as f64 * 0.05).collect();
        let table = || Table::new(&grid, 0.05).unwrap();
        let build = |cutoff: f64| {
            let model = one_type(4, table(), table(), table());
            Eam::new(&XYZ, LENGTHS, &[1, 0, 0, 0], &[], model, cutoff, SKIN)
        };
        assert!(build(1e-200).is_none());
        assert!(build(CUTOFF).is_some());
    }

    #[test]
    fn finite_tables_with_a_non_finite_sum_are_non_finite_and_keep_worker_counts() {
        // r*phi = A r, so every pair within the cutoff adds A to the energy:
        // two pairs are finite, three overflow. The frozen pair 1-2 is one;
        // atom 0 starts within the list but beyond the cutoff of atoms 1 and
        // 2, then steps inside both.
        const A: f64 = 6e307;
        let grid: Vec<f64> = (0..51).map(|i| i as f64 * 0.05).collect();
        let samples = |f: &dyn Fn(f64) -> f64| {
            Table::new(&grid.iter().map(|&x| f(x)).collect::<Vec<_>>(), 0.05).unwrap()
        };
        let start: [Vec3; 4] = [[1.8, 7.0, 5.0], [0.9, 5.0, 5.0], [2.7, 5.0, 5.0], [6.2, 5.0, 5.0]];
        let mut inside = start;
        inside[0][1] = 6.7;
        let mask = [1, 0, 0, 0];
        for threads in [1, 2] {
            let mut eam = Eam::new(
                &start,
                LENGTHS,
                &mask,
                &mobile_list(&start, &[1; 4]),
                one_type(
                    4,
                    samples(&|rho| rho * rho),
                    samples(&|r| (-r).exp()),
                    samples(&|r| A * r),
                ),
                CUTOFF,
                SKIN,
            )
            .unwrap();
            eam.set_threads(threads).unwrap();
            let mut forces = [[0.0; 3]; 4];
            let accepted = eam.evaluate(&start, &mut forces).unwrap();
            assert!(accepted.is_finite());
            let counts = |eam: &Eam| {
                let mut out = [usize::MAX; 2];
                let n = unsafe { eam_worker_pairs(eam, out.as_mut_ptr(), out.len()) };
                out[..n].to_vec()
            };
            let before = counts(&eam);
            assert_eq!(eam.evaluate(&inside, &mut forces), Err(NON_FINITE));
            assert_eq!(counts(&eam), before, "a rejected call changed the counts");
            assert_eq!(eam.evaluate(&start, &mut forces).unwrap(), accepted);
        }
    }

    #[test]
    fn coincident_atoms_give_non_finite_on_create_rebuild_and_refresh() {
        let grid: Vec<f64> = (0..100).map(|i| i as f64 * 0.05).collect();
        let table = |f: fn(f64) -> f64| grid.iter().copied().map(f).collect::<Vec<_>>();
        let (embedding, density, rphi) = (
            table(|rho| rho * rho),
            table(|r| (-r).exp()),
            table(|r| 0.3 * r * r),
        );
        let create = |xyz: &[Vec3; 4], mask: [u8; 4]| {
            let mut pairs = Vec::new();
            for i in 0..4 {
                for j in 0..i {
                    if norm_sq(minimum_image(subtract(xyz[i], xyz[j]), LENGTHS))
                        <= (CUTOFF + SKIN).powi(2)
                    {
                        pairs.extend([i as i32, j as i32]);
                    }
                }
            }
            unsafe {
                eam_create(
                    4,
                    xyz.as_ptr().cast(),
                    LENGTHS.as_ptr(),
                    mask.as_ptr(),
                    [0; 4].as_ptr(),
                    1,
                    pairs.len() / 2,
                    pairs.as_ptr(),
                    embedding.len(),
                    0.05,
                    embedding.as_ptr(),
                    density.len(),
                    0.05,
                    density.as_ptr(),
                    rphi.as_ptr(),
                    CUTOFF,
                    SKIN,
                )
            }
        };
        let eval = |handle: *mut Eam, xyz: &[Vec3; 4]| {
            let (mut energy, mut forces) = (0.0, [[0.0; 3]; 4]);
            let (x, f) = (xyz.as_ptr().cast(), forces.as_mut_ptr().cast());
            unsafe { eam_eval(handle, x, &mut energy, f) }
        };
        let mut mobile_on_mobile = XYZ;
        mobile_on_mobile[1] = XYZ[0];
        let mut frozen_on_frozen = XYZ;
        frozen_on_frozen[2] = XYZ[1];
        // First call, and a full rebuild, at a coincident geometry: a handle,
        // then NON_FINITE, never null or INVALID.
        for (xyz, mask) in [
            (mobile_on_mobile, [1, 1, 0, 0]),
            (mobile_on_mobile, [1, 0, 0, 0]),
            (frozen_on_frozen, [1, 0, 0, 0]),
        ] {
            let handle = create(&xyz, mask);
            assert!(!handle.is_null());
            assert_eq!(eval(handle, &xyz), NON_FINITE);
            unsafe { eam_destroy(handle) };
        }
        // A mobile refresh onto a coincident geometry: refreshed, then
        // NON_FINITE; refreshed back, finite again.
        let mask = [1, 1, 0, 0];
        let mut eam = engine(mask, &XYZ);
        let mut forces = [[0.0; 3]; 4];
        let reference = eam.evaluate(&XYZ, &mut forces).unwrap();
        let mut onto = XYZ;
        onto[1] = [XYZ[0][0] + 0.4, XYZ[0][1], XYZ[0][2]];
        onto[0][0] += 0.4;
        eam.refresh_mobile(&onto, &mobile_list(&onto, &mask)).unwrap();
        onto[1] = onto[0];
        eam.refresh_mobile(&onto, &mobile_list(&onto, &mask)).unwrap();
        assert_eq!(eam.evaluate(&onto, &mut forces), Err(NON_FINITE));
        eam.refresh_mobile(&XYZ, &mobile_list(&XYZ, &mask)).unwrap();
        assert_eq!(eam.evaluate(&XYZ, &mut forces).unwrap(), reference);
    }

    #[test]
    fn eval_status_separates_misuse_from_a_geometry_without_finite_forces() {
        // Atom 0 moves onto atom 1, within half the skin: no list rebuild first.
        let xyz: [Vec3; 4] = [
            [5.0, 5.0, 5.0],
            [5.25, 5.0, 5.0],
            [2.0, 5.0, 5.0],
            [8.0, 5.0, 5.0],
        ];
        let mut onto = xyz;
        onto[0][0] = 5.25;
        let mut nan = xyz;
        nan[0][1] = f64::NAN;
        for threads in [1, 2] {
            let mut eam = engine([1, 1, 0, 0], &xyz);
            eam.set_threads(threads).unwrap();
            let handle = Box::into_raw(Box::new(eam));
            let mut energy = 0.0;
            let mut forces = [[0.0; 3]; 4];
            let eval = |x: &[Vec3; 4], e: *mut f64, f: &mut [Vec3; 4]| unsafe {
                eam_eval(handle, x.as_ptr().cast(), e, f.as_mut_ptr().cast())
            };
            assert_eq!(eval(&xyz, &mut energy, &mut forces), 0);
            assert_eq!(eval(&onto, &mut energy, &mut forces), NON_FINITE);
            assert_eq!(eval(&nan, &mut energy, &mut forces), NON_FINITE);
            assert_eq!(eval(&xyz, ptr::null_mut(), &mut forces), INVALID);
            let null = unsafe {
                eam_eval(
                    ptr::null_mut(),
                    xyz.as_ptr().cast(),
                    &mut energy,
                    forces.as_mut_ptr().cast(),
                )
            };
            assert_eq!(null, INVALID);
            assert_eq!(eval(&xyz, &mut energy, &mut forces), 0);
            unsafe { eam_destroy(handle) };
        }
    }

    fn mobile_list<const N: usize>(xyz: &[Vec3; N], mask: &[u8; N]) -> Vec<[i32; 2]> {
        let mut pairs = Vec::new();
        for i in 0..N {
            for j in 0..i {
                if (mask[i] != 0 || mask[j] != 0)
                    && norm_sq(minimum_image(subtract(xyz[i], xyz[j]), LENGTHS))
                        <= (CUTOFF + SKIN).powi(2)
                {
                    pairs.push([i as i32, j as i32]);
                }
            }
        }
        pairs
    }

    #[test]
    fn refresh_changes_embedding_neighbors_and_matches_ordered_full_rebuild() {
        // Four mobile atoms shuttle between two fixed clusters across the periodic face.
        let initial: [Vec3; 20] = std::array::from_fn(|i| {
            if i < 4 {
                [
                    0.15 + (i % 2) as f64 * 0.42,
                    4.0 + (i / 2) as f64 * 0.62,
                    4.81,
                ]
            } else {
                let j = (i - 4) % 8;
                [
                    0.8 + (j % 2) as f64 * 0.55 + ((i - 4) / 8) as f64 * 4.4,
                    4.2 + (j / 2 % 2) as f64 * 0.71,
                    4.5 + (j / 4) as f64 * 0.76,
                ]
            }
        });
        let mask = std::array::from_fn(|i| u8::from(i < 4));
        for threads in [1, 2, 4, 8] {
            let mut cache = engine(mask, &initial);
            cache.set_threads(threads).unwrap();
            let rho_base = cache.fixed_density.as_ptr();
            let pair_base = cache.fixed_pair_energy;
            let mut trial = initial;
            for shift in [4.4, 9.8, 0.0] {
                for i in 0..4 {
                    trial[i][0] = (initial[i][0] + shift) % LENGTHS[0];
                }
                let list = mobile_list(&trial, &mask);
                let rc = unsafe {
                    eam_refresh_mobile(
                        &mut cache,
                        trial.as_ptr().cast(),
                        list.len(),
                        list.as_ptr().cast(),
                    )
                };
                assert_eq!(rc, 0);
                assert_eq!(cache.fixed_density.as_ptr(), rho_base);
                assert_eq!(cache.fixed_pair_energy, pair_base);
                if shift == 4.4 {
                    assert!(!cache.affected.contains(&4));
                    assert!(cache.affected.contains(&12));
                }
                let mut fresh = engine(mask, &trial);
                let mut fresh_f = [[0.0; 3]; 20];
                let mut cached_f = [[0.0; 3]; 20];
                for probe in [0.0, 0.02] {
                    let mut x = trial;
                    x[0][2] += probe;
                    let expected = fresh.evaluate(&x, &mut fresh_f).unwrap();
                    assert_eq!(cache.evaluate(&x, &mut cached_f).unwrap(), expected);
                    assert_eq!(cached_f, fresh_f);
                }
                let mut counts = [0; 8];
                let workers =
                    unsafe { eam_worker_pairs(&cache, counts.as_mut_ptr(), counts.len()) };
                assert_eq!(workers, threads);
                assert!(counts[..workers].iter().all(|&n| n > 0));
            }
        }
    }

    // Two types with different tables, and a cross pair unlike either pure one.
    fn two_types(types: Vec<usize>) -> Model {
        let grid: Vec<f64> = (0..100).map(|i| i as f64 * 0.05).collect();
        let samples = |f: &dyn Fn(f64) -> f64| {
            Table::new(&grid.iter().map(|&x| f(x)).collect::<Vec<_>>(), 0.05).unwrap()
        };
        Model {
            types,
            embedding: vec![
                samples(&|rho| rho * rho),
                samples(&|rho| -(rho + 0.1).sqrt()),
            ],
            density: vec![
                samples(&|r| (-r).exp()),
                samples(&|r| 2.0 * (-1.5 * r).exp()),
            ],
            // (0, 0), (1, 0), (1, 1)
            rphi: vec![
                samples(&|r| 0.3 * r * r),
                samples(&|r| 0.5 * (r - 1.0).powi(2)),
                samples(&|r| 0.1 * r),
            ],
        }
    }

    fn mixed_cluster() -> ([Vec3; 12], Vec<usize>) {
        let xyz = std::array::from_fn(|i| {
            [
                9.4 + (i % 3) as f64 * 0.73 + 0.031 * (i * i % 5) as f64,
                3.0 + (i / 3 % 2) as f64 * 0.68 - 0.027 * (i % 4) as f64,
                5.0 + (i / 6) as f64 * 0.74 + 0.019 * (i % 3) as f64,
            ]
        });
        (xyz, (0..12).map(|i| usize::from(i % 3 == 1)).collect())
    }

    // E = sum over pairs of phi_{ti tj} + sum over atoms of F_{ti}(sum_j rho_{tj}).
    fn direct_energy(model: &Model, xyz: &[Vec3]) -> f64 {
        let mut rho = vec![0.0; xyz.len()];
        let mut energy = 0.0;
        for i in 0..xyz.len() {
            for j in 0..i {
                let r = norm_sq(minimum_image(subtract(xyz[i], xyz[j]), LENGTHS)).sqrt();
                if r < CUTOFF {
                    let (ti, tj) = (model.types[i], model.types[j]);
                    let (m, p) = model.density[0].interval(r);
                    rho[i] += model.density[tj].sample(m, p).0;
                    rho[j] += model.density[ti].sample(m, p).0;
                    energy += model.rphi(ti, tj).sample(m, p).0 / r;
                }
            }
        }
        energy
            + (0..xyz.len())
                .map(|i| model.embedding(i, rho[i]).0)
                .sum::<f64>()
    }

    #[test]
    fn two_types_give_the_direct_sum_and_its_gradient_on_every_thread_count() {
        let (xyz, types) = mixed_cluster();
        let mask: [u8; 12] = std::array::from_fn(|i| u8::from(i % 2 == 0));
        let pairs = mobile_list(&xyz, &[1; 12]);
        let make = || {
            Eam::new(
                &xyz,
                LENGTHS,
                &mask,
                &pairs,
                two_types(types.clone()),
                CUTOFF,
                SKIN,
            )
            .unwrap()
        };
        let reference = two_types(types.clone());
        let mut serial = make();
        let mut forces = [[0.0; 3]; 12];
        let energy = serial.evaluate(&xyz, &mut forces).unwrap();
        let expected = direct_energy(&reference, &xyz);
        assert!(
            (energy - expected).abs() < 1e-12 * expected.abs().max(1.0),
            "{energy} {expected}"
        );
        let h = 1e-6;
        for i in 0..12 {
            for k in 0..3 {
                if mask[i] == 0 {
                    assert_eq!(forces[i][k], 0.0);
                    continue;
                }
                let mut x = xyz;
                x[i][k] += h;
                let upper = direct_energy(&reference, &x);
                x[i][k] -= 2.0 * h;
                let lower = direct_energy(&reference, &x);
                let gradient = (upper - lower) / (2.0 * h);
                assert!((forces[i][k] + gradient).abs() < 1e-7, "{i} {k}");
            }
        }
        for threads in [2, 4, 8] {
            let mut pooled = make();
            pooled.set_threads(threads).unwrap();
            let mut pooled_forces = [[0.0; 3]; 12];
            assert_eq!(pooled.evaluate(&xyz, &mut pooled_forces).unwrap(), energy);
            assert_eq!(pooled_forces, forces);
        }
    }

    #[test]
    fn one_types_tables_under_two_types_give_the_one_type_numbers() {
        let (xyz, types) = mixed_cluster();
        let mask: [u8; 12] = std::array::from_fn(|i| u8::from(i < 5));
        let pairs = mobile_list(&xyz, &[1; 12]);
        let one = two_types(vec![0; 12]);
        // Type 1 is type 0 again: its own tables, and type 0's for every pair.
        let twice = Model {
            types,
            embedding: vec![one.embedding[0].clone(), one.embedding[0].clone()],
            density: vec![one.density[0].clone(), one.density[0].clone()],
            rphi: vec![
                one.rphi[0].clone(),
                one.rphi[0].clone(),
                one.rphi[0].clone(),
            ],
        };
        let mut single = Eam::new(&xyz, LENGTHS, &mask, &pairs, one, CUTOFF, SKIN).unwrap();
        let mut double = Eam::new(&xyz, LENGTHS, &mask, &pairs, twice, CUTOFF, SKIN).unwrap();
        let (mut f_single, mut f_double) = ([[0.0; 3]; 12], [[0.0; 3]; 12]);
        let mut x = xyz;
        x[0][1] += 0.05;
        assert_eq!(
            single.evaluate(&x, &mut f_single).unwrap(),
            double.evaluate(&x, &mut f_double).unwrap()
        );
        assert_eq!(f_single, f_double);
    }

    #[test]
    fn create_refuses_a_type_outside_the_tables() {
        let grid: Vec<f64> = (0..100).map(|i| i as f64 * 0.05).collect();
        let (embedding, density) = (
            [grid.clone(), grid.clone()].concat(),
            [grid.clone(), grid.clone()].concat(),
        );
        let rphi = [grid.clone(), grid.clone(), grid.clone()].concat();
        let mask = [1u8, 0, 0, 0];
        for (types, ntypes, created) in [
            ([0, 1, 1, 0], 2, true),
            ([0, 2, 1, 0], 2, false),
            ([0, -1, 1, 0], 2, false),
            ([0, 0, 0, 0], 0, false),
        ] {
            let handle = unsafe {
                eam_create(
                    4,
                    XYZ.as_ptr().cast(),
                    LENGTHS.as_ptr(),
                    mask.as_ptr(),
                    types.as_ptr(),
                    ntypes,
                    0,
                    ptr::null(),
                    grid.len(),
                    0.05,
                    embedding.as_ptr(),
                    grid.len(),
                    0.05,
                    density.as_ptr(),
                    rphi.as_ptr(),
                    CUTOFF,
                    SKIN,
                )
            };
            assert_eq!(!handle.is_null(), created, "{types:?} {ntypes}");
            unsafe { eam_destroy(handle) };
        }
        assert_eq!(eam_abi_version(), ABI_VERSION);
    }

    #[test]
    fn refresh_rejects_fixed_motion_and_bad_lists_without_mutating_geometry() {
        let mask = [1, 0, 0, 0];
        let mut cache = engine(mask, &XYZ);
        let mut f = [[0.0; 3]; 4];
        let e = cache.evaluate(&XYZ, &mut f).unwrap();
        let list = mobile_list(&XYZ, &mask);
        let mut x = XYZ;
        x[1][2] += 0.1;
        assert_eq!(cache.refresh_mobile(&x, &list), Err(NEEDS_REBUILD));
        for bad in [
            vec![[0, 1], [1, 0]],
            vec![[1, 2]],
            vec![[-1, 0]],
            vec![[0, 0]],
        ] {
            assert_eq!(cache.refresh_mobile(&XYZ, &bad), Err(INVALID));
        }
        assert_eq!(cache.evaluate(&XYZ, &mut f).unwrap(), e);
        x = XYZ;
        x[1][2] += LENGTHS[2];
        cache.refresh_mobile(&x, &list).unwrap();
        assert_eq!(cache.evaluate(&x, &mut f).unwrap(), e);
    }
}
