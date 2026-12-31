use super::*;
use highs::{HighsModelStatus, RowProblem, Sense};
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub treated: usize,
    pub control: usize,
    pub cost: f64,
}
#[derive(Clone, Copy)]
pub enum Metric {
    Euclidean,
    Mahalanobis,
    Propensity,
}
#[derive(Default)]
pub struct Restrictions<'a> {
    pub strata: Option<&'a [usize]>,
    /// Scores and optional inclusive caliper on their supplied scale.
    pub scores: Option<(&'a [f64], Option<f64>)>,
}
/// Whiten once using the sample covariance pseudoinverse.
pub fn candidates(d: Design, t: &[usize], metric: Metric, r: Restrictions) -> Result<Vec<Edge>> {
    d.binary(t)?;
    if r.strata.is_some_and(|s| s.len() != d.n) {
        return Err("invalid strata");
    }
    let (s, h) = r.scores.unwrap_or((&[], None));
    if (r.scores.is_some() || matches!(metric, Metric::Propensity))
        && (s.len() != d.n
            || s.iter().any(|x| !x.is_finite())
            || h.is_some_and(|x| x < 0. || !x.is_finite()))
    {
        return Err("invalid scores or caliper");
    }
    let white;
    let x = if matches!(metric, Metric::Mahalanobis) {
        let mut a = DMatrix::from_row_slice(d.n, d.p, d.x);
        for mut c in a.column_iter_mut() {
            let origin = c[0];
            c.add_scalar_mut(-origin);
            let m = c.mean();
            c.add_scalar_mut(-m);
        }
        if !a.iter().all(|v| v.is_finite()) {
            return Err("invalid centered design");
        }
        let svd = a.svd(true, false);
        let cutoff = svd.singular_values.max() * 1e-12;
        let mut z = svd.u.ok_or("whitening failed")?;
        for (mut col, &v) in z.column_iter_mut().zip(svd.singular_values.iter()) {
            col.scale_mut(if v > cutoff {
                ((d.n - 1) as f64).sqrt()
            } else {
                0.
            });
        }
        white = z.transpose();
        Design::new(white.as_slice(), white.nrows())?
    } else {
        d
    };
    let key = |i: usize| r.strata.map_or(0, |g| g[i]);
    let score = |i: usize| s.get(i).copied().unwrap_or_default();
    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    for (i, &a) in t.iter().enumerate() {
        if a == 0 {
            groups.entry(key(i)).or_default().push(i)
        }
    }
    if h.is_some() {
        for v in groups.values_mut() {
            v.sort_unstable_by(|&i, &j| score(i).total_cmp(&score(j)))
        }
    }
    let mut out = vec![];
    for (i, &a) in t.iter().enumerate() {
        if a == 0 {
            continue;
        }
        let Some(v) = groups.get(&key(i)) else {
            continue;
        };
        let start = h.map_or(0, |b| v.partition_point(|&j| score(i) - score(j) > b));
        for &j in &v[start..] {
            if h.is_some_and(|b| score(j) - score(i) > b) {
                break;
            }
            let cost = if matches!(metric, Metric::Propensity) {
                (score(i) - score(j)).abs()
            } else {
                distance(x.row(i), x.row(j))
            };
            if !cost.is_finite() {
                return Err("distance overflow");
            }
            out.push(Edge {
                treated: i,
                control: j,
                cost,
            })
        }
    }
    Ok(out)
}
fn solve(pb: RowProblem, sense: Sense) -> Result<Vec<f64>> {
    let mut m = pb
        .try_optimise(sense)
        .map_err(|_| "invalid optimization model")?;
    m.make_quiet();
    m.set_option("mip_rel_gap", 0.0);
    m.set_option("mip_abs_gap", 0.0);
    m.set_option("solver", "choose");
    let sol = m.try_solve().map_err(|_| "solver error")?;
    if sol.status() != HighsModelStatus::Optimal {
        return Err("no proven optimum");
    }
    let result = sol.get_solution().columns().to_vec();
    if result
        .iter()
        .any(|v| !v.is_finite() || v.abs().min((1. - v).abs()) > 1e-6)
    {
        return Err("nonbinary solution");
    }
    Ok(result)
}
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Pair,
    Full,
}
/// Bipartite min-cost flow. Pair maximizes flow first. Full enforces
/// unit lower bounds at every vertex and removes redundant zero-cost arcs.
pub fn optimal(t: &[usize], edges: &[Edge], mode: Mode) -> Result<Vec<Edge>> {
    if edges.is_empty()
        || t.iter().any(|&a| a > 1)
        || edges.iter().any(|e| {
            t.get(e.treated) != Some(&1)
                || t.get(e.control) != Some(&0)
                || !e.cost.is_finite()
                || e.cost < 0.
        })
    {
        return Err("invalid or empty network");
    }
    let network = |maximize: bool, flow: Option<f64>| {
        let mut pb = RowProblem::default();
        let mut arcs = vec![vec![]; t.len()];
        let mut all = Vec::with_capacity(edges.len());
        for e in edges {
            let col = pb.add_column(if maximize { 1. } else { e.cost }, 0..=1);
            arcs[e.treated].push((col, 1.));
            arcs[e.control].push((col, -1.));
            all.push((col, 1.));
        }
        for (a, v) in t.iter().zip(arcs) {
            if mode == Mode::Full {
                if v.is_empty() {
                    return Err("isolated full-match vertex");
                }
                if *a == 1 {
                    pb.add_row(1.., v);
                } else {
                    pb.add_row(..=-1, v);
                }
            } else if *a == 1 {
                pb.add_row(..=1, v);
            } else {
                pb.add_row(-1.., v);
            }
        }
        if let Some(f) = flow {
            pb.add_row(f..=f, all);
        }
        solve(
            pb,
            if maximize {
                Sense::Maximise
            } else {
                Sense::Minimise
            },
        )
    };
    let f = if mode == Mode::Pair {
        Some(network(true, None)?.iter().sum::<f64>().round())
    } else {
        None
    };
    let y = network(false, f)?;

    let mut deg = vec![0; t.len()];
    let mut out: Vec<_> = edges
        .iter()
        .zip(y)
        .filter_map(|(&e, v)| {
            if v > 0.5 {
                deg[e.treated] += 1;
                deg[e.control] += 1;
                Some(e)
            } else {
                None
            }
        })
        .collect();
    if f.is_some_and(|size| out.len() != size as usize || deg.iter().any(|&v| v > 1))
        || mode == Mode::Full && deg.contains(&0)
    {
        return Err("infeasible network solution");
    }
    out.retain(|e| {
        if deg[e.treated] > 1 && deg[e.control] > 1 {
            deg[e.treated] -= 1;
            deg[e.control] -= 1;
            false
        } else {
            true
        }
    });
    Ok(out)
}
/// Largest equal-size samples with absolute mean differences bounded by tol.
pub fn cardinality(d: Design, t: &[usize], tol: &[f64]) -> Result<Vec<usize>> {
    d.binary(t)?;
    if tol.len() != d.p || tol.iter().any(|v| !v.is_finite() || *v < 0.) {
        return Err("invalid tolerances");
    }
    let mut pb = RowProblem::default();
    let cols: Vec<_> = t
        .iter()
        .map(|&a| (pb.add_integer_column(1., 0..=1), 2. * a as f64 - 1.))
        .collect();
    pb.add_row(0..=0, &cols);
    for (j, &b) in tol.iter().enumerate() {
        let scale = (0..d.n)
            .map(|i| (d.row(i)[j] - d.row(0)[j]).abs())
            .fold(b, f64::max);
        if !scale.is_finite() {
            return Err("constraint overflow");
        }
        if scale == 0. {
            continue;
        }
        for sign in [-1., 1.] {
            pb.add_row(
                ..=0,
                cols.iter().enumerate().map(|(i, &(c, a))| {
                    (
                        c,
                        sign * a * ((d.row(i)[j] - d.row(0)[j]) / scale) - (b / scale) / 2.,
                    )
                }),
            );
        }
    }
    let y = solve(pb, Sense::Maximise)?;
    let keep: Vec<_> = (0..d.n).filter(|&i| y[i] > 0.5).collect();
    if keep.is_empty() {
        return Err("no feasible nonempty sample");
    }
    if keep.iter().map(|&i| t[i]).sum::<usize>() * 2 != keep.len() {
        return Err("unequal sample sizes");
    }
    for (j, &bound) in tol.iter().enumerate() {
        let mut sum = 0.;
        let mut magnitude = 0.;
        for &i in &keep {
            let v = d.row(i)[j] - d.row(keep[0])[j];
            sum += v * (2. * t[i] as f64 - 1.);
            magnitude += v.abs();
        }
        if !sum.is_finite()
            || sum.abs()
                > bound * (keep.len() / 2) as f64 + f64::EPSILON * keep.len() as f64 * magnitude
        {
            return Err("solver exceeded balance tolerance");
        }
    }
    Ok(keep)
}
#[derive(Debug)]
pub struct Cem {
    pub strata: Vec<Option<usize>>,
    pub weights: Vec<f64>,
}
/// Left-closed bins. Controls receive ATT frequency weights.
pub fn cem(d: Design, t: &[usize], cuts: &[Vec<f64>]) -> Result<Cem> {
    d.binary(t)?;
    if cuts.len() != d.p
        || cuts
            .iter()
            .any(|c| c.iter().any(|a| !a.is_finite()) || c.windows(2).any(|w| w[0] >= w[1]))
    {
        return Err("invalid cutpoints");
    }
    let mut weights = vec![0.; d.n];
    let mut strata = vec![None; d.n];
    let size = cuts
        .iter()
        .try_fold(1usize, |n, c| n.checked_mul(c.len() + 1));
    if let Some(size) = size.filter(|&k| k <= 262144) {
        let mut counts = vec![[0usize; 2]; size];
        for (i, id) in strata.iter_mut().enumerate() {
            let cell = cuts.iter().zip(d.row(i)).fold(0, |key, (c, x)| {
                key * (c.len() + 1) + c.partition_point(|b| b <= x)
            });
            counts[cell][t[i]] += 1;
            *id = Some(cell);
        }
        let mut next = 0;
        let ids: Vec<_> = counts
            .iter()
            .map(|c| {
                let id = next;
                next += usize::from(*c != [0, 0]);
                id
            })
            .collect();
        for (i, id) in strata.iter_mut().enumerate() {
            let k = id.unwrap();
            let [a, b] = counts[k];
            *id = (a > 0 && b > 0).then_some(ids[k]);
            if id.is_some() {
                weights[i] = if t[i] == 1 { 1. } else { b as f64 / a as f64 };
            }
        }
    } else {
        let mut map = BTreeMap::<Vec<usize>, Vec<usize>>::new();
        let mut key = vec![0; d.p];
        for i in 0..d.n {
            for ((bin, c), x) in key.iter_mut().zip(cuts).zip(d.row(i)) {
                *bin = c.partition_point(|b| b <= x);
            }
            if let Some(group) = map.get_mut(&key) {
                group.push(i);
            } else {
                map.insert(key.clone(), vec![i]);
            }
        }
        for (id, g) in map.values().enumerate() {
            let n: usize = g.iter().map(|&i| t[i]).sum();
            if n == 0 || n == g.len() {
                continue;
            }
            for &i in g {
                strata[i] = Some(id);
                weights[i] = if t[i] == 1 {
                    1.
                } else {
                    n as f64 / (g.len() - n) as f64
                };
            }
        }
    }
    Ok(Cem { strata, weights })
}

struct Histogram {
    counts: [usize; 256],
    sums: [[f64; 4]; 256],
}

/// Reusable columnar workspace for two-variable CEM cut searches.
pub struct CemGrid<'a> {
    x: &'a [i32],
    y: &'a [i32],
    arm: &'a [u8],
    codes: Vec<u8>,
    weights: Vec<f64>,
    work: Vec<Histogram>,
    pool: Option<rayon::ThreadPool>,
}
impl<'a> CemGrid<'a> {
    pub fn new(x: &'a [i32], y: &'a [i32], arm: &'a [u8]) -> Result<Self> {
        let n = x.len();
        if n != y.len()
            || n != arm.len()
            || !arm.contains(&1)
            || !arm.contains(&0)
            || arm.iter().any(|&t| t > 1)
        {
            return Err("expected two integer columns and binary arms");
        }
        Ok(Self {
            x,
            y,
            arm,
            codes: vec![0; n],
            weights: vec![0.; n],
            pool: if n >= 131072 {
                Some(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(4)
                        .build()
                        .map_err(|_| "CEM worker initialization failed")?,
                )
            } else {
                None
            },
            work: (0..if n >= 131072 { 4 } else { 1 })
                .map(|_| Histogram {
                    counts: [0; 256],
                    sums: [[0.; 4]; 256],
                })
                .collect(),
        })
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    /// Up to 128 cells. Codes interleave controls and treated within cells.
    pub fn fit<const P: usize, const Q: usize>(
        &mut self,
        a: [i32; P],
        b: [i32; Q],
    ) -> Result<&[f64]> {
        self.compute::<P, Q, false>(a, b)?;
        Ok(&self.weights)
    }

    /// Fit and report control and treated ESS, followed by the SMD and
    /// variance ratio of each original (unbinned) column.
    pub fn fit_audited<const P: usize, const Q: usize>(
        &mut self,
        a: [i32; P],
        b: [i32; Q],
    ) -> Result<[f64; 6]> {
        self.compute::<P, Q, true>(a, b)
    }

    fn compute<const P: usize, const Q: usize, const AUDIT: bool>(
        &mut self,
        a: [i32; P],
        b: [i32; Q],
    ) -> Result<[f64; 6]> {
        if (P + 1) * (Q + 1) > 128 || a.windows(2).chain(b.windows(2)).any(|v| v[0] >= v[1]) {
            return Err("invalid CEM grid");
        }
        let cells = 2 * (P + 1) * (Q + 1);
        let encode = |offset: usize, codes: &mut [u8], h: &mut Histogram| {
            let n = codes.len();
            let x = &self.x[offset..offset + n];
            let y = &self.y[offset..offset + n];
            let t = &self.arm[offset..offset + n];
            let mut counts = [[0usize; 256]; 4];
            if AUDIT {
                h.sums[..cells].fill([0.; 4]);
            }
            for start in (0..n).step_by(2048) {
                let end = (start + 2048).min(n);
                for i in start..end {
                    let u = a.iter().map(|&v| u8::from(x[i] >= v)).sum::<u8>();
                    let v = b.iter().map(|&v| u8::from(y[i] >= v)).sum::<u8>();
                    codes[i] = 2 * (u * (Q + 1) as u8 + v) + t[i];
                }
                if AUDIT {
                    for i in start..end {
                        let id = codes[i] as usize;
                        let u = x[i] as f64 - self.x[0] as f64;
                        let v = y[i] as f64 - self.y[0] as f64;
                        let bin = &mut h.sums[id];
                        bin[0] += u;
                        bin[1] += v;
                        bin[2] += u * u;
                        bin[3] += v * v;
                        counts[i % 4][id] += 1;
                    }
                } else {
                    let (blocks, tail) = codes[start..end].as_chunks::<4>();
                    for ids in blocks {
                        for lane in 0..4 {
                            counts[lane][ids[lane] as usize] += 1;
                        }
                    }
                    for &id in tail {
                        counts[0][id as usize] += 1;
                    }
                }
            }
            for k in 0..cells {
                h.counts[k] = counts.iter().map(|lane| lane[k]).sum();
            }
        };
        let block = self.x.len().div_ceil(self.work.len());
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.codes
                    .par_chunks_mut(block)
                    .zip(self.work.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (part, h))| encode(i * block, part, h))
            });
        } else {
            encode(0, &mut self.codes, &mut self.work[0]);
        }
        let (base, others) = self.work.split_first_mut().unwrap();
        for local in others {
            for k in 0..cells {
                base.counts[k] += local.counts[k];
                if AUDIT {
                    for l in 0..4 {
                        base.sums[k][l] += local.sums[k][l];
                    }
                }
            }
        }
        let mut lut = [0.; 256];
        for k in (0..cells).step_by(2) {
            if base.counts[k] > 0 && base.counts[k + 1] > 0 {
                lut[k] = base.counts[k + 1] as f64 / base.counts[k] as f64;
                lut[k + 1] = 1.;
            }
        }
        let assign = |(w, codes): (&mut [f64], &[u8])| {
            let (rows, tail) = w.as_chunks_mut::<8>();
            let (ids, rest) = codes.as_chunks::<8>();
            for (row, key) in rows.iter_mut().zip(ids) {
                *row = key.map(|id| lut[id as usize]);
            }
            for (v, &id) in tail.iter_mut().zip(rest) {
                *v = lut[id as usize];
            }
        };
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.weights
                    .par_chunks_mut(block)
                    .zip(self.codes.par_chunks(block))
                    .for_each(assign)
            });
        } else {
            assign((&mut self.weights, &self.codes));
        }
        if !AUDIT {
            return Ok([0.; 6]);
        }
        let mut raw = [[0.; 5]; 2];
        let mut adj = [[0.; 6]; 2];
        for (i, row) in base.sums[..cells].iter().enumerate() {
            let n = base.counts[i] as f64;
            let w = lut[i];
            let (a, b) = (&mut raw[i % 2], &mut adj[i % 2]);
            for l in 0..4 {
                a[l] += row[l];
                b[l] += row[l] * w;
            }
            a[4] += n;
            b[4] += n * w;
            b[5] += n * w * w;
        }
        let mut out = [0.; 6];
        for a in 0..2 {
            let [_, _, _, _, s, q] = adj[a];
            if s <= 0. {
                return Err("no shared CEM cells");
            }
            out[a] = s * s / q;
        }
        for j in 0..2 {
            // A distant cell can make subtraction of raw moments unstable.
            if raw
                .iter()
                .any(|r| r[j + 2] - r[j] * r[j] / r[4] <= 1e-6 * r[j + 2])
                || adj.iter().any(|r| {
                    r[j + 2] - r[j] * r[j] / r[4] <= 1e-6 * r[j + 2]
                        || r[4] * r[4] <= r[5] * (1. + 1e-8)
                })
            {
                return self.centered_balance();
            }
            let var = raw.map(|r| (r[j + 2] - r[j] * r[j] / r[4]) / (r[4] - 1.));
            let mean = adj.map(|r| r[j] / r[4]);
            let weighted = adj.map(|r| (r[j + 2] - r[j] * r[j] / r[4]) / (r[4] - r[5] / r[4]));
            let sd = ((var[0] + var[1]) / 2.).sqrt();
            out[2 + 2 * j] = if sd == 0. && mean[1] == mean[0] {
                0.
            } else {
                (mean[1] - mean[0]) / sd
            };
            out[3 + 2 * j] = weighted[1] / weighted[0];
        }
        Ok(out)
    }
    #[cold]
    fn centered_balance(&self) -> Result<[f64; 6]> {
        let x: Vec<_> = self
            .x
            .iter()
            .zip(self.y)
            .flat_map(|(&u, &v)| [u as f64, v as f64])
            .collect();
        let t: Vec<_> = self.arm.iter().map(|&a| a as usize).collect();
        let stats = audit(Design::new(&x, 2)?, &t, &self.weights)?;
        Ok([
            stats[0].ess[1],
            stats[0].ess[0],
            stats[0].smd,
            stats[0].variance_ratio,
            stats[1].smd,
            stats[1].variance_ratio,
        ])
    }
}

#[derive(Debug)]
pub struct GeneticMatch {
    pub metric: Vec<f64>,
    pub pairs: Vec<Edge>,
    pub weights: Vec<f64>,
    pub imbalance: f64,
}

/// Evolve diagonal distances for one nearest control per treated observation,
/// with replacement. Minimize the worst absolute SMD or KS across covariates.
pub fn genetic(d: Design, t: &[usize], generations: usize, seed: u64) -> Result<GeneticMatch> {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    d.binary(t)?;
    let groups = arms(d.n, t)?;
    if groups.iter().any(|g| g.len() < 2) || generations == 0 {
        return Err("need two units per arm and positive generations");
    }
    let mut base = Vec::with_capacity(d.p);
    for j in 0..d.p {
        let origin = d.row(0)[j];
        let center = (0..d.n).map(|i| d.row(i)[j] - origin).sum::<f64>() / d.n as f64;
        let ss = (0..d.n)
            .map(|i| (d.row(i)[j] - origin - center).powi(2))
            .sum::<f64>();
        if !ss.is_finite() {
            return Err("invalid genetic distance scale");
        }
        base.push(if ss == 0. { 0. } else { (d.n - 1) as f64 / ss });
    }
    let evaluate = |genes: &[f64]| -> Result<GeneticMatch> {
        let metric: Vec<_> = base.iter().zip(genes).map(|(v, g)| v * g.exp()).collect();
        let mut pairs = Vec::with_capacity(groups[1].len());
        let mut weights = vec![0.; d.n];
        for &i in &groups[1] {
            let mut best = Edge {
                treated: i,
                control: 0,
                cost: f64::INFINITY,
            };
            for &j in &groups[0] {
                let ss = d
                    .row(i)
                    .iter()
                    .zip(d.row(j))
                    .zip(&metric)
                    .map(|((x, y), v)| (x - y).powi(2) * v)
                    .sum::<f64>();
                if ss < best.cost {
                    best.control = j;
                    best.cost = ss;
                }
            }
            if !best.cost.is_finite() {
                return Err("genetic distance overflow");
            }
            best.cost = best.cost.sqrt();
            weights[i] = 1.;
            weights[best.control] += 1.;
            pairs.push(best);
        }
        let imbalance = audit(d, t, &weights)?
            .iter()
            .map(|b| b.smd.abs().max(b.ks))
            .fold(0., f64::max);
        Ok(GeneticMatch {
            metric,
            pairs,
            weights,
            imbalance,
        })
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let mut elite = vec![(vec![0.; d.p], 0.)];
    let mut best = evaluate(&elite[0].0)?;
    elite[0].1 = best.imbalance;
    for _ in 0..generations {
        let parents = elite.len();
        for _ in 0..12 {
            let mut child = elite[rng.random_range(0..parents)].0.clone();
            let other = &elite[rng.random_range(0..parents)].0;
            for (gene, &v) in child.iter_mut().zip(other) {
                if rng.random_bool(0.5) {
                    *gene = v;
                }
            }
            let j = rng.random_range(0..d.p);
            child[j] = (child[j] + rng.random_range(-2.0..2.0)).clamp(-8., 8.);
            let candidate = evaluate(&child)?;
            elite.push((child, candidate.imbalance));
            if candidate.imbalance < best.imbalance {
                best = candidate;
            }
        }
        elite.sort_by(|a, b| a.1.total_cmp(&b.1));
        elite.truncate(4);
        if best.imbalance == 0. {
            break;
        }
    }
    Ok(best)
}
