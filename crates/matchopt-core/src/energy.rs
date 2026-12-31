use super::*;
pub(crate) fn distance(a: &[f64], b: &[f64]) -> f64 {
    let ss = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>();
    if ss.is_normal() || (ss == 0. && a == b) {
        ss.sqrt()
    } else {
        a.iter().zip(b).fold(0f64, |norm, (x, y)| norm.hypot(x - y))
    }
}
/// Minimize energy distance to the pooled empirical distribution plus
/// ridge * ||w||² for each arm. Each arm has mass one.
pub fn energy(d: Design, t: &[usize], ridge: f64, tol: f64, max_iter: usize) -> Result<Vec<f64>> {
    let groups = arms(d.n, t)?;
    if !ridge.is_finite() || ridge < 0. || !tol.is_finite() || tol <= 0. {
        return Err("invalid energy settings");
    }
    let mut w = vec![0.; d.n];
    if d.p == 1 {
        let mut order: Vec<_> = (0..d.n).collect();
        order.sort_unstable_by(|&i, &j| d.x[i].total_cmp(&d.x[j]));
        for mut g in groups {
            g.sort_unstable_by(|&i, &j| d.x[i].total_cmp(&d.x[j]));
            let mut support = vec![0];
            for i in 1..g.len() {
                if d.x[g[i]] != d.x[g[i - 1]] {
                    support.push(i);
                }
            }
            support.push(g.len());
            let count = support.len() - 1;
            let mut upper = vec![0.; count];
            let mut cdf = vec![1.; count];
            let mut k = 0;
            // Minimize integrated squared CDF error with a first-difference
            // penalty on masses, divided equally among tied observations.
            for i in 0..count - 1 {
                let left = d.x[g[support[i]]];
                let right = d.x[g[support[i + 1]]];
                let width = right - left;
                while k < d.n && d.x[order[k]] <= left {
                    k += 1;
                }
                let mut average = k as f64;
                while k < d.n && d.x[order[k]] < right {
                    average += (right - d.x[order[k]]) / width;
                    k += 1;
                }
                average /= d.n as f64;
                let a = ridge / (support[i + 1] - support[i]) as f64;
                let b = ridge / (support[i + 2] - support[i + 1]) as f64;
                let mut pivot = 2. * width + a + b;
                let mut rhs = 2. * width * average;
                if i > 0 {
                    pivot -= a * upper[i - 1];
                    rhs += a * cdf[i - 1];
                }
                if !pivot.is_finite() || pivot <= 0. {
                    return Err("invalid energy pivot");
                }
                upper[i] = b / pivot;
                cdf[i] = rhs / pivot;
            }
            for i in (0..count - 1).rev() {
                cdf[i] += upper[i] * cdf[i + 1];
            }
            let mut prev = 0.;
            for (i, &value) in cdf.iter().enumerate() {
                if !value.is_finite() || value < prev - 1e-12 || value > 1. + 1e-12 {
                    return Err("invalid energy CDF");
                }
                let next = value.clamp(prev, 1.);
                let tied = &g[support[i]..support[i + 1]];
                for &j in tied {
                    w[j] = (next - prev) / tied.len() as f64;
                }
                prev = next;
            }
        }
        return Ok(w);
    }
    let mut grad = vec![0.; d.n];
    for g in &groups {
        for &i in g {
            w[i] = 1. / g.len() as f64;
            grad[i] = ridge * w[i];
        }
    }
    // Symmetric triangular sweep for smaller designs. Large designs split
    // contiguous rows across workers, keeping the accumulation order fixed.
    if d.n >= 2048 {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let block = d.n.div_ceil(threads);
        let weights = &w;
        std::thread::scope(|scope| {
            for (part, chunk) in grad.chunks_mut(block).enumerate() {
                scope.spawn(move || {
                    for (offset, v) in chunk.iter_mut().enumerate() {
                        let i = part * block + offset;
                        for (j, row) in d.x.chunks_exact(d.p).enumerate() {
                            *v += distance(d.row(i), row)
                                * (1. / d.n as f64 - if t[i] == t[j] { weights[i] } else { 0. });
                        }
                    }
                });
            }
        });
    } else {
        for i in 0..d.n {
            for j in 0..i {
                let v = distance(d.row(i), d.row(j))
                    * (1. / d.n as f64 - if t[i] == t[j] { w[i] } else { 0. });
                grad[i] += v;
                grad[j] += v;
            }
        }
    }
    for g in groups {
        let mut done = false;
        for _ in 0..max_iter {
            let (mut add, mut drop) = (g[0], g[0]);
            for &i in &g {
                if !grad[i].is_finite() {
                    return Err("energy overflow");
                }
                if grad[i] < grad[add] {
                    add = i
                }
                if w[i] > 0. && (w[drop] == 0. || grad[i] > grad[drop]) {
                    drop = i
                }
            }
            let gap = grad[drop] - grad[add];
            if gap <= tol {
                done = true;
                break;
            }
            let step = w[drop].min(gap / (2. * (distance(d.row(add), d.row(drop)) + ridge)));
            w[add] += step;
            w[drop] -= step;
            for &i in &g {
                grad[i] += step * (distance(d.row(i), d.row(drop)) - distance(d.row(i), d.row(add)))
            }
            grad[add] += step * ridge;
            grad[drop] -= step * ridge;
        }
        if !done {
            return Err("energy iteration limit");
        }
    }
    Ok(w)
}
