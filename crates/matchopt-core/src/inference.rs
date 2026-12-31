use super::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;

fn compensated(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0., 0.);
    for v in values {
        let x = v - correction;
        let next = sum + x;
        correction = (next - sum) - x;
        sum = next;
    }
    sum
}

pub enum Variance<'a> {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1(&'a [usize]),
    Crv2(&'a [usize]),
    Crv3(&'a [usize]),
    Hac(usize),
    Bootstrap { draws: usize, seed: u64 },
}
#[derive(Debug)]
pub struct Contrast {
    pub means: [f64; 2],
    pub difference: f64,
    pub se: f64,
}

/// Fixed-weight binary difference of means, conditional on the study design.
pub fn contrast(y: &[f64], t: &[usize], w: &[f64], method: Variance) -> Result<Contrast> {
    use Variance::*;
    if y.len() != w.len()
        || t.len() != y.len()
        || t.iter().any(|&v| v > 1)
        || w.iter().any(|&v| v < 0. || !v.is_finite())
        || y.iter().any(|v| !v.is_finite())
    {
        return Err("invalid contrast inputs");
    }
    let mut groups = [vec![], vec![]];
    let mut scale = [0f64; 2];
    for (i, &a) in t.iter().enumerate() {
        if w[i] > 0. {
            groups[a].push(i);
            scale[a] = scale[a].max(w[i]);
        }
    }
    if groups.iter().any(|g| g.len() < 2) {
        return Err("need two positive weights per arm");
    }
    let n = groups[0].len() + groups[1].len();
    let mut means = [0.; 2];
    let mut deltas = [0.; 2];
    let mut scores = vec![[0.; 2]; y.len()];
    for (a, g) in groups.iter().enumerate() {
        let total = compensated(g.iter().map(|&i| w[i] / scale[a]));
        let origin = y[g[0]];
        let delta = compensated(g.iter().map(|&i| (w[i] / scale[a]) * (y[i] - origin))) / total;
        deltas[a] = delta;
        means[a] = origin + delta;
        for &i in g {
            let h = (w[i] / scale[a]) / total;
            scores[i] = [h, (2. * a as f64 - 1.) * h * ((y[i] - origin) - delta)];
        }
    }
    let adjusted = |[h, s]: [f64; 2]| -> Result<f64> {
        match method {
            Hc2 | Crv2(_) | Hc3 | Crv3(_) if h >= 1. - f64::EPSILON => Err("unit leverage"),
            Hc2 | Crv2(_) => Ok(s / (1. - h).sqrt()),
            Hc3 | Crv3(_) => Ok(s / (1. - h)),
            _ => Ok(s),
        }
    };
    let variance = match method {
        Hc0 | Hc1 | Hc2 | Hc3 => {
            for s in &mut scores {
                s[1] = adjusted(*s)?;
            }
            let mut ss = compensated(scores.iter().map(|s| s[1] * s[1]));
            if matches!(method, Hc1) {
                ss *= n as f64 / (n - 2) as f64;
            }
            ss
        }
        Crv1(ids) | Crv2(ids) | Crv3(ids) => {
            if ids.len() != t.len() {
                return Err("invalid clusters");
            }
            let mut by_cluster = BTreeMap::new();
            for (i, &id) in ids.iter().enumerate() {
                if w[i] == 0. {
                    continue;
                }
                let cell = &mut by_cluster.entry(id).or_insert([[0.; 2]; 2])[t[i]];
                cell[0] += scores[i][0];
                cell[1] += scores[i][1];
            }
            let g = by_cluster.len() as f64;
            if !matches!(method, Crv1(_))
                && (0..2).any(|a| by_cluster.values().filter(|c| c[a][0] > 0.).count() < 2)
            {
                return Err("cluster contains an entire arm");
            }
            if g <= 1. {
                return Err("need multiple clusters");
            }
            let mut ss = 0.;
            for &[lo, hi] in by_cluster.values() {
                ss += (adjusted(lo)? + adjusted(hi)?).powi(2);
            }
            match method {
                Crv1(_) => ss * g / (g - 1.) * (n - 1) as f64 / (n - 2) as f64,
                Crv3(_) => ss * (g - 1.) / g,
                _ => ss,
            }
        }
        Hac(lags) => {
            if lags >= scores.len() {
                return Err("invalid HAC lag");
            }
            let mut ss = compensated(scores.iter().map(|s| s[1] * s[1]));
            for k in 1..=lags {
                let cross = compensated(scores[k..].iter().zip(&scores).map(|(a, b)| a[1] * b[1]));
                ss += 2. * (1. - k as f64 / (lags + 1) as f64) * cross;
            }
            ss
        }
        Bootstrap { draws, seed } => {
            if draws < 2 {
                return Err("need at least two bootstrap draws");
            }
            let mut rng = StdRng::seed_from_u64(seed);
            let (mut mean, mut ss) = (0., 0.);
            for draw in 1..=draws {
                let mut estimate = 0.;
                for (a, g) in groups.iter().enumerate() {
                    let (mut mass, mut sum) = (0., 0.);
                    for _ in 0..g.len() {
                        let i = g[rng.random_range(0..g.len())];
                        let weight = w[i] / scale[a];
                        mass += weight;
                        sum += weight * (y[i] - means[a]);
                    }
                    estimate += (2. * a as f64 - 1.) * sum / mass;
                }
                let delta = estimate - mean;
                mean += delta / draw as f64;
                ss += delta * (estimate - mean);
            }
            ss / (draws - 1) as f64
        }
    };
    let difference = (y[groups[1][0]] - y[groups[0][0]]) + (deltas[1] - deltas[0]);
    if !difference.is_finite() || !variance.is_finite() || variance < 0. {
        return Err("invalid contrast variance");
    }
    Ok(Contrast {
        means,
        difference,
        se: variance.sqrt(),
    })
}
