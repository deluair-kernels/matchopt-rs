#![forbid(unsafe_code)]
//! Row-major study designs. All returned indices are zero based.
mod audit;
mod cbps;
mod energy;
mod inference;
mod matching;
pub use audit::*;
pub use cbps::*;
pub use energy::*;
pub use inference::*;
pub use matching::*;
pub type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Copy, Debug)]
pub struct Design<'a> {
    x: &'a [f64],
    p: usize,
    n: usize,
}
impl<'a> Design<'a> {
    pub fn new(x: &'a [f64], p: usize) -> Result<Self> {
        if p == 0 || x.is_empty() || !x.len().is_multiple_of(p) || !x.iter().all(|a| a.is_finite())
        {
            return Err("expected a finite rectangular design");
        }
        Ok(Self {
            x,
            p,
            n: x.len() / p,
        })
    }
    pub fn rows(self) -> usize {
        self.n
    }
    pub fn cols(self) -> usize {
        self.p
    }
    pub fn row(self, i: usize) -> &'a [f64] {
        &self.x[i * self.p..][..self.p]
    }
    fn binary(self, t: &[usize]) -> Result<()> {
        if t.len() != self.n || !t.contains(&0) || !t.contains(&1) || t.iter().any(|&a| a > 1) {
            Err("expected both binary arms")
        } else {
            Ok(())
        }
    }
}
fn arms(n: usize, t: &[usize]) -> Result<Vec<Vec<usize>>> {
    let k = *t.iter().max().ok_or("empty treatment")?;
    if t.len() != n || k == 0 || k >= n {
        return Err("expected contiguous arms from zero");
    }
    let mut g = vec![vec![]; k + 1];
    for (i, &a) in t.iter().enumerate() {
        g[a].push(i)
    }
    if g.iter().any(Vec::is_empty) {
        return Err("missing arm");
    }
    Ok(g)
}
