use super::*;
use highs::{HighsModelStatus, RowProblem, Sense};
use nalgebra::DMatrix;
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
            let m = c.mean();
            c.add_scalar_mut(-m);
        }
        let e = (a.transpose() * &a / (d.n - 1) as f64).symmetric_eigen();
        let eps = e.eigenvalues.max() * 1e-12;
        let mut z = a * e.eigenvectors;
        for (mut c, &v) in z.column_iter_mut().zip(e.eigenvalues.iter()) {
            c.scale_mut(if v > eps { 1. / v.sqrt() } else { 0. })
        }
        white = z.transpose();
        Design::new(white.as_slice(), d.p)?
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
    Ok(sol.get_solution().columns().to_vec())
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
    if y.iter().any(|x| (x - x.round()).abs() > 1e-6) {
        return Err("nonintegral network solution");
    }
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
        for sign in [-1., 1.] {
            pb.add_row(
                ..=0,
                cols.iter()
                    .enumerate()
                    .map(|(i, &(c, a))| (c, sign * a * (d.row(i)[j] - d.row(0)[j]) - b / 2.)),
            );
        }
    }
    let y = solve(pb, Sense::Maximise)?;
    let keep: Vec<_> = (0..d.n).filter(|&i| y[i] > 0.5).collect();
    if keep.is_empty() {
        return Err("no feasible nonempty sample");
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
    let mut map = BTreeMap::<Vec<usize>, Vec<usize>>::new();
    for i in 0..d.n {
        let key = cuts
            .iter()
            .zip(d.row(i))
            .map(|(c, x)| c.partition_point(|b| b <= x))
            .collect();
        map.entry(key).or_default().push(i)
    }
    let mut out = Cem {
        strata: vec![None; d.n],
        weights: vec![0.; d.n],
    };
    for (id, g) in map.values().enumerate() {
        let n: usize = g.iter().map(|&i| t[i]).sum();
        if n == 0 || n == g.len() {
            continue;
        }
        for &i in g {
            out.strata[i] = Some(id);
            out.weights[i] = if t[i] == 1 {
                1.
            } else {
                n as f64 / (g.len() - n) as f64
            }
        }
    }
    Ok(out)
}
