use super::*;
pub(crate) fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}
/// Minimize energy distance to the pooled empirical distribution plus
/// ridge * ||w||² for each arm. Each arm has mass one.
pub fn energy(d: Design, t: &[usize], ridge: f64, tol: f64, max_iter: usize) -> Result<Vec<f64>> {
    let groups = arms(d.n, t)?;
    if !ridge.is_finite() || ridge < 0. || !tol.is_finite() || tol <= 0. {
        return Err("invalid energy settings");
    }
    let mut w = vec![0.; d.n];
    let mut grad = vec![0.; d.n];
    for g in &groups {
        for &i in g {
            w[i] = 1. / g.len() as f64;
            grad[i] = ridge * w[i]
        }
    }
    if d.p == 1 {
        // Prefix sums of signed masses evaluate the initial distance product.
        let mut order: Vec<_> = (0..d.n).collect();
        order.sort_unstable_by(|&i, &j| d.x[i].total_cmp(&d.x[j]));
        if ridge == 0. {
            // Energy in one dimension is twice integrated squared CDF error.
            // The optimal CDF on each support interval is the pooled CDF's
            // interval average. These averages are already monotone.
            for mut g in groups {
                g.sort_unstable_by(|&i, &j| d.x[i].total_cmp(&d.x[j]));
                let (mut pos, mut k, mut previous) = (0, 0, 0.);
                while pos < g.len() {
                    let left = d.x[g[pos]];
                    let mut end = pos + 1;
                    while end < g.len() && d.x[g[end]] == left {
                        end += 1;
                    }
                    let next = if end == g.len() {
                        1.
                    } else {
                        let right = d.x[g[end]];
                        while k < d.n && d.x[order[k]] <= left {
                            k += 1
                        }
                        let mut mass = k as f64;
                        while k < d.n && d.x[order[k]] < right {
                            mass += (right - d.x[order[k]]) / (right - left);
                            k += 1;
                        }
                        mass / d.n as f64
                    };
                    if !next.is_finite() {
                        return Err("energy overflow");
                    }
                    for &i in &g[pos..end] {
                        w[i] = (next - previous) / (end - pos) as f64;
                    }
                    previous = next;
                    pos = end;
                }
            }
            return Ok(w);
        }
        for reverse in [false, true] {
            if reverse {
                order.reverse()
            }
            let mut accum = vec![(0., 0.); groups.len()];
            let (mut mass, mut sum) = (0., 0.);
            for &i in &order {
                let x = d.x[i];
                let (m, s) = &mut accum[t[i]];
                grad[i] += if reverse { -1. } else { 1. }
                    * ((mass * x - sum) / d.n as f64 - (*m * x - *s));
                mass += 1.;
                sum += x;
                *m += w[i];
                *s += w[i] * x;
            }
        }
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
