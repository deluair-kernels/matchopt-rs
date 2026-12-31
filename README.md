# matchopt-rs

Matching, balancing weights and covariate diagnostics for observational studies. The Rust library borrows a row-major design matrix. The CLI reads numeric CSV from standard input. Both use zero-based row and column indices.

## Build and run

Use a current stable Rust toolchain, CMake, a C++ compiler and libclang for the bundled HiGHS build. Local verification also needs Clang, curl, Python 3, NumPy and SciPy with `optimize.milp`.

```sh
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
matchopt pair mahalanobis 0.05 < scored.csv > pairs.csv
matchopt cardinality 0.1,0.2 < study.csv > selected.csv
matchopt cem '30,50,70;0,10' < study.csv > cem.csv
matchopt cbps over < study.csv > weights.csv
matchopt continuous exact < exposure.csv > ratios.csv
matchopt energy 0.01 < study.csv > energy.csv
matchopt audit < weighted.csv > balance.csv
```

Inputs have no header. Use `treatment,x1,x2,...`, insert a score after treatment for propensity distance or a caliper, and insert a weight there for audit. Discrete arms are consecutive integers from zero. Continuous exposure replaces treatment for `continuous`. Pair and full matching emit treated/control edges with costs. Audit emits one record per column and arm contrast. Other commands emit one weight per input row, including zeros for exclusions. Outputs include headers.

Add `matchopt-core` as a path or Git dependency. For exact subgroup matching, supply one stratum ID per observation.

```rust
use matchopt_core::{Design, Edge, Metric, Mode, Restrictions, Result, candidates, optimal};

fn match_study(x: &[f64], p: usize, arm: &[usize], site: &[usize],
               score: &[f64]) -> Result<Vec<Edge>> {
    let design = Design::new(x, p)?;
    let rules = Restrictions { strata: Some(site), scores: Some((score, Some(0.05))) };
    let edges = candidates(design, arm, Metric::Mahalanobis, rules)?;
    optimal(arm, &edges, Mode::Full)
}
```

## Estimators

- **Pair and full matching.** Build unit-capacity bipartite arcs with Euclidean, Mahalanobis or absolute propensity distance. Whitening uses a sample covariance pseudoinverse with relative eigenvalue cutoff 1e-12. A sorted range search applies inclusive score calipers. HiGHS solves the min-cost network LP with source and sink arcs eliminated. Pair matching fixes maximum flow before minimizing cost. Full matching requires degree at least one on both sides and removes redundant edges, yielding stars. Isolated vertices fail full matching.
- **Cardinality and CEM.** The binary MILP maximizes selected count subject to equal arm sizes and `|Σ (2tᵢ−1)xᵢⱼ zᵢ| ≤ tolⱼ Σ zᵢ / 2`. Tolerances are in original units. CEM uses left-closed intervals, discards single-arm cells and assigns treated weight one and control weight `n₁/n₀` within each retained cell.
- **CBPS.** For each nonbaseline arm, solve `mean[X (Iₖ/pₖ − I₀/p₀)] = 0` with multinomial logits, intercept and standardized predictors. Return observed-arm inverse probabilities. Continuous CBPS uses standardized exposure T, residual r and Gaussian ratio `w = σ exp(((r/σ)² − T²)/2)`. Exact moments are `r`, `(r/σ)²−1` and `w T x` for centered, scaled covariates x. Overidentification adds discrete logit scores or continuous residual products `r x`. Damped Gauss–Newton fits identity-weighted GMM then refits with the inverse empirical second-moment matrix, regularized by 1e-8 times its average diagonal.
- **Energy.** Each arm minimizes `2wᵀd − wᵀDw + λ‖w‖²` on the unit simplex. D contains within-arm Euclidean distances and d contains mean distances to the pooled sample. Two-coordinate transfers use exact line search and a gradient-gap stopping rule. In one dimension with zero ridge, integrate the pooled CDF over consecutive support intervals and difference the interval averages to recover masses.
- **Audit.** SMD uses the original unweighted root mean of the two sample variances as its denominator. Variance ratios use weighted variances with divisor `Σw − Σw²/Σw`. KS equals the largest absolute weighted CDF gap. The mean gap averages over distinct pooled values after ties. ESS is `(Σw)²/Σw²`. Undefined ratios can be NaN or infinite.

## Measurement

Run `scripts/verify.sh` to build, test, verify parity and regenerate [benchmarks/results.json](benchmarks/results.json). The first run caches the [ggplot2 diamonds data](https://vincentarelbundock.github.io/Rdatasets/csv/ggplot2/diamonds.csv) under `target/` and verifies its SHA-256. The benchmark computes sums of w, w², wx and wx² for 53,940 prices with carat hundredths as integer weights. All four checksums must agree exactly. Each process warms up three times and reports nine samples of 300 in-process calls, excluding loading and process startup.

| Apple M4 | Median per call | Rust speedup |
|---|---:|---:|
| Rust release | 20.19 µs | 1.00× |
| Apple Clang 21 -O3 | 25.20 µs | 1.25× |
| NumPy 1.26.4 | 87.03 µs | 4.31× |

These timings cover the weighted-moment kernel only. SciPy supplies independent numerical checks for the estimators. See the [verification ledger](docs/CODEBASE_LEDGER.md).

## Limits

Pair, full, cardinality and CEM require binary treatment. Unrestricted candidate generation stores all cross-arm edges. Use strata, calipers or custom sparse edges for large studies. MILP runtime is instance-dependent. Multivariate energy uses linear working memory but quadratic initialization time. CBPS uses numerical Jacobians and can fail under separation, poor overlap or ill-conditioning. The Gaussian exposure model needs substantive justification. The package does not estimate treatment effects or survey-design standard errors.

MIT licensed. All verification runs locally.
