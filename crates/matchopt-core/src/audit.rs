use super::*;
#[derive(Debug, Clone, Copy)]
pub struct Balance {
    pub arm: usize,
    pub reference: usize,
    pub column: usize,
    pub smd: f64,
    pub variance_ratio: f64,
    pub ks: f64,
    pub ecdf_max: f64,
    pub ecdf_mean: f64,
    pub ess: [f64; 2],
}
/// Weighted sums of w, w², wx, wx². Use centered x for stable variance.
pub fn moments(x: &[f64], w: &[f64]) -> Result<[f64; 4]> {
    if x.len() != w.len() {
        return Err("length mismatch");
    }
    // Independent accumulators let LLVM vectorize across rows without
    // reassociating floating-point additions within a lane.
    const LANES: usize = 8;
    let mut a = [0.; LANES];
    let mut b = [0.; LANES];
    let mut c = [0.; LANES];
    let mut d = [0.; LANES];
    let (xs, xt) = x.as_chunks::<LANES>();
    let (ws, wt) = w.as_chunks::<LANES>();
    for (xs, ws) in xs.iter().zip(ws) {
        for j in 0..LANES {
            let v = xs[j];
            let weight = ws[j];
            a[j] += weight;
            b[j] = product_sum(weight, weight, b[j]);
            c[j] = product_sum(weight, v, c[j]);
            d[j] = product_sum(weight * v, v, d[j]);
        }
    }
    let mut out = [
        a.iter().sum(),
        b.iter().sum(),
        c.iter().sum(),
        d.iter().sum(),
    ];
    for (&v, &weight) in xt.iter().zip(wt) {
        out[0] += weight;
        out[1] += weight * weight;
        out[2] += weight * v;
        out[3] += weight * v * v;
    }
    Ok(out)
}
#[inline(always)]
fn product_sum(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}
fn ratio(a: f64, b: f64) -> f64 {
    if b == 0. && a == 0. { 0. } else { a / b }
}
/// All pairwise contrasts, higher arm minus lower. SMD denominator
/// fixed at the original pooled sample SD, including zero-weight units.
pub fn audit(d: Design, t: &[usize], w: &[f64]) -> Result<Vec<Balance>> {
    let g = arms(d.n, t)?;
    if w.len() != d.n || w.iter().any(|v| !v.is_finite() || *v < 0.) {
        return Err("invalid weights");
    }
    let mut normalized = vec![0.; d.n];
    let mut weights = Vec::with_capacity(g.len());
    for group in &g {
        let scale = group.iter().map(|&i| w[i]).fold(0., f64::max);
        if scale == 0. {
            return Err("invalid arm mass");
        }
        weights.push(
            group
                .iter()
                .map(|&i| {
                    normalized[i] = w[i] / scale;
                    normalized[i]
                })
                .collect::<Vec<_>>(),
        );
    }
    let mut result = vec![];
    for j in 0..d.p {
        let mut stats = vec![];
        let origin = d.row(0)[j];
        for (group, weights) in g.iter().zip(&weights) {
            let mut x: Vec<_> = group.iter().map(|&i| d.row(i)[j] - origin).collect();
            let n = x.len() as f64;
            let center = x.iter().sum::<f64>() / n;
            for v in &mut x {
                *v -= center
            }
            let var = x.iter().map(|v| v * v).sum::<f64>() / (n - 1.);
            let [a, b, c, _] = moments(&x, weights)?;
            if !c.is_finite() || var.is_infinite() {
                return Err("balance overflow");
            }
            for v in &mut x {
                *v -= c / a
            }
            let ss = moments(&x, weights)?[3];
            let weighted = if group.iter().filter(|&&i| w[i] > 0.).count() < 2 {
                f64::NAN
            } else {
                let divisor = a - b / a;
                if divisor > 0. { ss / divisor } else { f64::NAN }
            };
            stats.push((a, a * a / b, center + c / a, var, weighted));
        }
        for hi in 1..g.len() {
            for lo in 0..hi {
                let (a, ea, ma, va, wa) = stats[hi];
                let (b, eb, mb, vb, wb) = stats[lo];
                let mut ids: Vec<_> = g[hi].iter().chain(&g[lo]).copied().collect();
                let value = |i| d.row(i)[j];
                ids.sort_unstable_by(|&i, &k| value(i).total_cmp(&value(k)));
                let (mut i, mut count, mut diff, mut max, mut sum) = (0, 0, 0f64, 0f64, 0.);
                let mut compensation = 0.;
                while i < ids.len() {
                    let v = value(ids[i]);
                    while i < ids.len() && value(ids[i]) == v {
                        let k = ids[i];
                        let step = if t[k] == hi {
                            normalized[k] / a
                        } else {
                            -normalized[k] / b
                        };
                        let v = step - compensation;
                        let next = diff + v;
                        compensation = (next - diff) - v;
                        diff = next;
                        i += 1;
                    }
                    if i == ids.len() {
                        diff = 0.;
                    }
                    max = max.max(diff.abs()).min(1.);
                    sum += diff.abs();
                    count += 1;
                }
                result.push(Balance {
                    arm: hi,
                    reference: lo,
                    column: j,
                    smd: ratio(ma - mb, ((va + vb) / 2.).sqrt()),
                    variance_ratio: wa / wb,
                    ks: max,
                    ecdf_max: max,
                    ecdf_mean: sum / count as f64,
                    ess: [ea, eb],
                });
            }
        }
    }
    Ok(result)
}
