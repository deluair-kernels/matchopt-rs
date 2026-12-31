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
        mut cov: Option<&mut Mat<f64>>,
        mut weights: Option<&mut [f64]>,
    ) -> Result<VecD<f64>> {
        let mut mean = VecD::zeros(m);
        let mut row = VecD::zeros(m);
        let mut prob = vec![0.; self.k];
        for (i, x) in self.x.chunks_exact(self.p).enumerate() {
            let dot = |coef: &[f64]| x.iter().zip(coef).map(|(v, c)| v * c).sum::<f64>();
            let weight = match self.t {
                Treatment::Discrete(t) => {
                    let a = t[i];
                    let mut total = 1.;
                    for (j, v) in prob.iter_mut().enumerate().skip(1) {
                        *v = dot(&b.as_slice()[(j - 1) * self.p..]).exp();
                        total += *v
                    }
                    prob[0] = 1.;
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
                    w
                }
            };
            if let Some(ref mut out) = weights {
                out[i] = weight
            }
            mean += &row;
            if let Some(ref mut a) = cov {
                a.ger(1. / self.n as f64, &row, &row, 1.);
            }
        }
        mean /= self.n as f64;
        if !mean.iter().all(|v: &f64| v.is_finite()) {
            return Err("nonfinite moments");
        }
        Ok(mean)
    }
    fn fit(&self, m: usize, w: &Mat<f64>, b: &mut VecD<f64>) -> Result<usize> {
        let eval = |b: &VecD<f64>| self.evaluate(b, m, None, None);
        let mut lambda = 1e-6;
        let mut jac = Mat::zeros(m, self.q);
        for it in 0..200 {
            let g = eval(b)?;
            if g.amax() < 1e-9 {
                return Ok(it);
            }
            let loss = g.dot(&(w * &g));
            for j in 0..self.q {
                let mut trial = b.clone();
                let h = 1e-5 * (1. + trial[j].abs());
                trial[j] += h;
                let plus = eval(&trial)?;
                trial[j] -= 2. * h;
                jac.set_column(j, &((plus - eval(&trial)?) / (2. * h)));
            }
            let jt = jac.transpose() * w;
            let grad = &jt * &g;
            if m > self.q && grad.amax() < 1e-8 * (1. + loss) {
                return Ok(it);
            }
            let hess = jt * &jac;
            let mut accepted = false;
            for _ in 0..20 {
                let mut h = hess.clone();
                for j in 0..self.q {
                    h[(j, j)] += lambda * (1. + hess[(j, j)])
                }
                if let Some(step) = h.lu().solve(&grad) {
                    let trial = &*b - step;
                    if let Ok(v) = eval(&trial)
                        && v.dot(&(w * &v)) < loss
                    {
                        *b = trial;
                        lambda = (lambda * 0.25).max(1e-12);
                        accepted = true;
                        break;
                    }
                }
                lambda *= 10.;
            }
            if !accepted {
                break;
            }
        }
        Err("CBPS failed to converge")
    }
}
/// ATE inverse probabilities or stabilized Gaussian density ratios.
/// Parameters refer to standardized inputs with an intercept first.
pub fn cbps(d: Design, t: Treatment, id: Identification) -> Result<Fit> {
    let standardize = |v: &mut [f64]| -> Result<()> {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        if sd == 0. || !sd.is_finite() {
            return Err("constant or invalid column");
        }
        for x in v {
            *x = (*x - mean) / sd
        }
        Ok(())
    };
    let p = d.p + 1;
    let mut x = vec![1.; d.n * p];
    for j in 0..d.p {
        let mut v: Vec<_> = (0..d.n).map(|i| d.row(i)[j]).collect();
        standardize(&mut v)?;
        for (i, a) in v.into_iter().enumerate() {
            x[i * p + j + 1] = a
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
            standardize(&mut y)?;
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
    if id == Identification::Over {
        let mut cov = Mat::zeros(m, m);
        model.evaluate(&b, m, Some(&mut cov), None)?;
        let ridge = 1e-8 * cov.trace() / m as f64;
        for j in 0..m {
            cov[(j, j)] += ridge
        }
        let w = cov.try_inverse().ok_or("singular GMM weighting matrix")?;
        iterations += model.fit(m, &w, &mut b)?;
    }
    let mut weights = vec![0.; d.n];
    let g = model.evaluate(&b, m, None, Some(&mut weights))?;
    Ok(Fit {
        coefficients: b.as_slice().to_vec(),
        weights,
        moments: g.as_slice().to_vec(),
        iterations,
    })
}
