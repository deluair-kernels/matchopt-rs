use super::*;
use nalgebra::{DMatrix as Mat, DVector as VecD};
#[derive(Clone, Copy, PartialEq)]
pub enum Identification {
    Exact,
    Over,
}
pub enum Treatment<'a> {
    Discrete(&'a [usize]),
    Continuous(&'a [f64]),
}
#[derive(Debug)]
pub struct Fit {
    /// Original zero-based covariate indices retained after pivoting.
    pub columns: Vec<usize>,
    pub coefficients: Vec<f64>,
    pub weights: Vec<f64>,
    pub moments: Vec<f64>,
    pub iterations: usize,
}
struct Model<'a> {
    x: Vec<f64>,
    p: usize,
    k: usize,
    t: Treatment<'a>,
    q: usize,
    n: usize,
}
impl Model<'_> {
    fn evaluate(
        &self,
        b: &VecD<f64>,
        m: usize,
        mut derivative: Option<&mut Mat<f64>>,
        mut cov: Option<&mut Mat<f64>>,
        mut weights: Option<&mut [f64]>,
    ) -> Result<VecD<f64>> {
        let mut mean = VecD::zeros(m);
        let mut row = VecD::zeros(m);
        let mut correction = VecD::<f64>::zeros(m);
        let mut prob = vec![0.; self.k];
        for (i, x) in self.x.chunks_exact(self.p).enumerate() {
            let dot = |coef: &[f64]| x.iter().zip(coef).map(|(v, c)| v * c).sum::<f64>();
            let weight = match self.t {
                Treatment::Discrete(t) => {
                    let a = t[i];
                    let mut largest = 0f64;
                    for (j, v) in prob.iter_mut().enumerate().skip(1) {
                        *v = dot(&b.as_slice()[(j - 1) * self.p..]);
                        largest = largest.max(*v)
                    }
                    prob[0] = 0.;
                    let mut total = 0.;
                    for v in &mut prob {
                        *v = (*v - largest).exp();
                        total += *v;
                    }
                    for v in &mut prob {
                        *v /= total;
                        if !v.is_finite() || *v < 1e-14 {
                            return Err("insufficient propensity overlap");
                        }
                    }
                    let w = 1. / prob[a];
                    for (j, &pr) in prob.iter().enumerate().skip(1) {
                        let contrast = if a == j {
                            w
                        } else if a == 0 {
                            -w
                        } else {
                            0.
                        };
                        let start = (j - 1) * self.p;
                        for (l, &v) in x.iter().enumerate() {
                            row[start + l] = contrast * v;
                            if m > self.q {
                                row[self.q + start + l] = ((a == j) as u8 as f64 - pr) * v
                            }
                        }
                    }
                    if let Some(ref mut jac) = derivative {
                        for (h, &ph) in prob.iter().enumerate().skip(1) {
                            for (l, &xl) in x.iter().enumerate() {
                                let col = (h - 1) * self.p + l;
                                let scale = xl * (ph - f64::from(a == h));
                                for r in 0..self.q {
                                    jac[(r, col)] += row[r] * scale;
                                    if m > self.q {
                                        let j = r / self.p + 1;
                                        jac[(self.q + r, col)] +=
                                            xl * x[r % self.p] * prob[j] * (ph - f64::from(j == h));
                                    }
                                }
                            }
                        }
                    }
                    w
                }
                Treatment::Continuous(t) => {
                    let y = t[i];
                    let r = y - dot(b.as_slice());
                    let log_sd = b[self.p];
                    let z = r * (-log_sd).exp();
                    let w = (log_sd + 0.5 * (z * z - y * y)).exp();
                    if !w.is_finite() || w <= 0. {
                        return Err("unstable density ratio");
                    }
                    row[0] = r;
                    row[self.p] = z * z - 1.;
                    for j in 1..self.p {
                        row[j] = w * y * x[j];
                        if m > self.q {
                            row[self.q + j - 1] = r * x[j]
                        }
                    }
                    if let Some(ref mut jac) = derivative {
                        for (l, &xl) in x.iter().enumerate() {
                            let scale = -xl * z * (-log_sd).exp();
                            jac[(0, l)] -= xl;
                            jac[(self.p, l)] += 2. * scale;
                            for j in 1..self.p {
                                jac[(j, l)] += row[j] * scale;
                                if m > self.q {
                                    jac[(self.q + j - 1, l)] -= xl * x[j];
                                }
                            }
                        }
                        for j in 1..self.p {
                            jac[(j, self.p)] += row[j] * (1. - z * z);
                        }
                        jac[(self.p, self.p)] -= 2. * z * z;
                    }
                    w
                }
            };
            if let Some(ref mut out) = weights {
                out[i] = weight
            }
            for l in 0..m {
                let v = row[l] - correction[l];
                let next = mean[l] + v;
                correction[l] = (next - mean[l]) - v;
                mean[l] = next;
            }
            if let Some(ref mut a) = cov {
                a.ger(1. / self.n as f64, &row, &row, 1.);
            }
        }
        mean /= self.n as f64;
        if !mean.iter().all(|v: &f64| v.is_finite()) {
            return Err("nonfinite moments");
        }
        if let Some(jac) = derivative {
            *jac /= self.n as f64;
            if !jac.iter().all(|v| v.is_finite()) {
                return Err("nonfinite Jacobian");
            }
        }
        Ok(mean)
    }
    fn refine(
        &self,
        m: usize,
        w: &Mat<f64>,
        b: &mut VecD<f64>,
        gradient: &VecD<f64>,
        loss: f64,
    ) -> Result<bool> {
        let score = |coef: &VecD<f64>| -> Result<_> {
            let mut jac = Mat::zeros(m, self.q);
            let r = w * self.evaluate(coef, m, Some(&mut jac), None, None)?;
            Ok(((w * jac).transpose() * &r, r.norm_squared()))
        };
        let mut curvature = Mat::zeros(self.q, self.q);
        let mut trial = b.clone();
        for l in 0..self.q {
            let h = 1e-5 * (1. + b[l].abs());
            trial[l] = b[l] + h;
            let Ok((plus, _)) = score(&trial) else {
                return Ok(false);
            };
            trial[l] = b[l] - h;
            let Ok((minus, _)) = score(&trial) else {
                return Ok(false);
            };
            trial[l] = b[l];
            curvature.set_column(l, &((plus - minus) / (2. * h)));
        }
        if let Some(chol) = curvature.cholesky() {
            let next = &*b - chol.solve(gradient);
            if let Ok((g, v)) = score(&next)
                && v <= loss + 1e-13 * (1. + loss)
                && g.amax() < gradient.amax()
            {
                *b = next;
                return Ok(true);
            }
        }
        Ok(false)
    }
    fn fit(&self, m: usize, w: &Mat<f64>, b: &mut VecD<f64>) -> Result<usize> {
        let mut lambda = 1e-6;
        let mut jac = Mat::zeros(m, self.q);
        let mut system = Mat::zeros(m + self.q, self.q);
        let mut rhs = VecD::zeros(m + self.q);
        for it in 0..200 {
            jac.fill(0.);
            let g = self.evaluate(b, m, Some(&mut jac), None, None)?;
            if g.amax() < 1e-12 {
                return Ok(it);
            }
            let residual = w * g;
            let loss = residual.norm_squared();
            let j = w * &jac;
            if m > self.q {
                let gradient = j.transpose() * &residual;
                if gradient.amax() < 1e-13 * (1. + loss) {
                    return Ok(it);
                }
                // Near a nonzero minimum, loss differences vanish before the
                // score does. Refine the stationary point using its curvature.
                if gradient.amax() < 1e-6 && self.refine(m, w, b, &gradient, loss)? {
                    continue;
                }
            }
            system.rows_mut(0, m).copy_from(&j);
            rhs.rows_mut(0, m).copy_from(&residual);
            let mut accepted = false;
            for _ in 0..20 {
                for l in 0..self.q {
                    system[(m + l, l)] = (lambda * (1. + j.column(l).norm_squared())).sqrt();
                }
                let svd = system.clone().svd(true, true);
                let cutoff = svd.singular_values.max() * f64::EPSILON;
                let step = svd.solve(&rhs, cutoff)?;
                let trial = &*b - step;
                if let Ok(v) = self.evaluate(&trial, m, None, None, None)
                    && (w * v).norm_squared() < loss
                {
                    *b = trial;
                    lambda = (lambda * 0.25).max(1e-14);
                    accepted = true;
                    break;
                }
                lambda *= 10.;
            }
            if !accepted {
                if m > self.q && (j.transpose() * &residual).amax() < 1e-8 * (1. + loss) {
                    return Ok(it);
                }
                break;
            }
        }
        Err("CBPS failed to converge")
    }
}
/// ATE inverse probabilities or stabilized Gaussian density ratios.
/// Parameters refer to standardized inputs with an intercept first.
pub fn cbps(d: Design, t: Treatment, id: Identification) -> Result<Fit> {
    let standardize = |v: &mut [f64]| -> Result<bool> {
        if v.iter().any(|x| !x.is_finite()) {
            return Err("invalid scale");
        }
        let scale = v.iter().map(|x| x.abs()).fold(0., f64::max);
        if scale > 0. && !(1e-100..=1e100).contains(&scale) {
            for x in &mut *v {
                *x /= scale;
            }
        }
        let origin = v[0];
        for x in &mut *v {
            *x -= origin;
        }
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        if !sd.is_finite() {
            return Err("invalid scale");
        }
        if sd == 0. {
            return Ok(false);
        }
        for x in v {
            *x = (*x - mean) / sd;
        }
        Ok(true)
    };
    let mut scaled = Mat::from_row_slice(d.n, d.p, d.x);
    for mut col in scaled.column_iter_mut() {
        standardize(col.as_mut_slice())?;
    }
    let qr = scaled.clone().col_piv_qr();
    let mut order = VecD::from_iterator(d.p, 0..d.p);
    qr.p().permute_rows(&mut order);
    let diag = qr.r().diagonal();
    let cutoff = 1e-12 * diag.amax();
    let mut columns: Vec<_> = order
        .iter()
        .zip(diag.iter())
        .filter_map(|(&j, &v)| (v.abs() > cutoff).then_some(j))
        .collect();
    columns.sort_unstable();
    let p = columns.len() + 1;
    let mut x = vec![1.; d.n * p];
    for (i, row) in x.chunks_exact_mut(p).enumerate() {
        for (dest, &j) in row[1..].iter_mut().zip(&columns) {
            *dest = scaled[(i, j)];
        }
    }
    let mut y;
    let (k, q, extra, t) = match t {
        Treatment::Discrete(a) => {
            let k = arms(d.n, a)?.len();
            (k, p * (k - 1), p * (k - 1), Treatment::Discrete(a))
        }
        Treatment::Continuous(a) => {
            if a.len() != d.n {
                return Err("invalid exposure length");
            }
            y = a.to_vec();
            if !standardize(&mut y)? {
                return Err("constant exposure");
            }
            (0, p + 1, p - 1, Treatment::Continuous(&y))
        }
    };
    if d.n <= q {
        return Err("too few observations");
    }
    let model = Model {
        x,
        p,
        k,
        t,
        q,
        n: d.n,
    };
    let m = if id == Identification::Exact {
        q
    } else {
        q + extra
    };
    let mut b = VecD::zeros(q);
    let mut iterations = model.fit(m, &Mat::identity(m, m), &mut b)?;
    if id == Identification::Over && m > q {
        let mut cov = Mat::zeros(m, m);
        model.evaluate(&b, m, None, Some(&mut cov), None)?;
        let ridge = 1e-8 * cov.trace() / m as f64;
        for j in 0..m {
            cov[(j, j)] += ridge
        }
        if !cov.iter().all(|v| v.is_finite()) {
            return Err("invalid GMM covariance");
        }
        let w = cov
            .cholesky()
            .ok_or("singular GMM weighting matrix")?
            .l()
            .solve_lower_triangular(&Mat::identity(m, m))
            .ok_or("invalid GMM factor")?;
        iterations += model.fit(m, &w, &mut b)?;
    }
    let mut weights = vec![0.; d.n];
    let g = model.evaluate(&b, m, None, None, Some(&mut weights))?;
    Ok(Fit {
        columns,
        coefficients: b.as_slice().to_vec(),
        weights,
        moments: g.as_slice().to_vec(),
        iterations,
    })
}
