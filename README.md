# matchopt-rs

Rust library and CLI for matching, balancing weights, distributional diagnostics and fixed-weight binary outcome contrasts. The [empirical inputs](data/MANIFEST.md) and [benchmark receipt](benchmarks/results.json) are in the repository.

## What changed in the 401(k) sample?

The 1991 SIPP research extract contains 3,682 eligible and 6,233 ineligible households. Eligibility (`e401`) defines the arms. CEM uses age cutpoints of 35, 45 and 55 and income cutpoints of 20,000, 40,000 and 60,000. All 16 cells contain both arms. Exact binary CBPS uses age, income and education. Neither method uses net financial assets to choose weights.

| Design | Age SMD | Income SMD | Education SMD | Income variance ratio | Income KS | Eligible ESS | Ineligible ESS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unweighted | 0.0657 | 0.6369 | 0.3206 | 1.3732 | 0.3053 | 3,682.0 | 6,233.0 |
| CEM | 0.0132 | 0.0408 | 0.0618 | 0.9510 | 0.0487 | 3,682.0 | 4,084.3 |
| Exact CBPS | 0.0000 | 0.0000 | 0.0000 | 0.4551 | 0.1260 | 3,346.5 | 4,862.0 |

Exact CBPS balances the three means to numerical precision. The income distributions still differ, with a variance ratio of 0.4551 and a maximum CDF gap of 0.1260. CEM targets the eligible population and CBPS uses inverse probabilities for both arms, so these diagnostics describe different weighting targets.

The CEM-weighted mean of net total financial assets (`net_tfa`) is 30,347.39 for eligible households and 19,577.49 for ineligible households, in the file's original monetary units. The difference is **10,769.89** with a fixed-weight HC3 standard error of **1,909.23**. This is a descriptive contrast. Unobserved differences between households can still affect the comparison.

## Reproduce the analysis

Build with stable Rust, CMake, a C++ compiler and libclang for HiGHS.

```sh
cargo build --locked --release
export PATH="$PWD/target/release:$PATH"
study=data/sipp1991_401k.csv
matchopt cem '35,45,55;20000,40000,60000' --input "$study" \
  --columns e401,age,inc > target/att.csv
matchopt audit --input "$study" --columns e401,age,inc,educ --weights target/att.csv
matchopt effect hc3 --input "$study" --columns e401,net_tfa --weights target/att.csv
matchopt cbps exact --input "$study" --columns e401,age,inc,educ > target/ipw.csv
matchopt audit --input "$study" --columns e401,age,inc,educ --weights target/ipw.csv
```

Use `--input` and `--columns` together for headered CSV or a `.json` array of objects. The first selected field is the arm or continuous exposure. For score matching and calipers the next field is the supplied score. For audit and effect the next field is the weight unless supplied by `--weights`. The remaining fields are covariates or one outcome. Use numeric fields and consecutive integer arms starting at zero.

Empty fields, absent JSON keys, nulls, `.`, `NA`, `N/A` and `NaN` fail by default. `--drop-missing` deletes incomplete records and reports the count. Named weight output is `row,weight`. Row IDs start at zero before deletions. Reuse the same file and record order for `--weights`. An ID mismatch fails. Headerless CSV on stdin still works and returns a single weight column unless deletion is enabled.

| Command | Specification |
|---|---|
| `pair` or `full` | Optional `euclidean`, `mahalanobis` (default) or `propensity`, then an optional inclusive score caliper. Add `--strata FIELD` for exact numeric subgroups. Output is treated ID, control ID and distance. |
| `cardinality 0.1,0.2` | One absolute mean-difference bound per covariate, in its original units. Returns inclusion weights. |
| `cem '35,45;12,16'` | One ordered cut list per covariate. Values on a cut enter the upper bin. Unshared cells get zero. |
| `genetic 20:401` | Generations and random seed. Selects one nearest control per treated unit with replacement. Returns control reuse counts and treated weights of one. |
| `cbps exact`, `cbps over` | Binary or multi-arm treatment. Returns observed-arm inverse probabilities. |
| `continuous exact`, `continuous over` | Gaussian continuous exposure. Returns stabilized density ratios. |
| `energy 0.01` | Nonnegative ridge, default zero. Returns simplex weights separately by arm. |
| `audit` | Each covariate and pair of arms, higher minus lower. Columns are zero-based in the selected design. |
| `effect` | `hc0`–`hc3` (default `hc3`), `crv1`–`crv3` with `--cluster FIELD`, `hac:LAGS` or `bootstrap:DRAWS:SEED`. Returns two arm means, their difference and its standard error. |

### Library

Add `crates/matchopt-core` as a path dependency. `Design` borrows row-major numeric storage. For repeated two-column integer CEM with at most 128 cells, `CemGrid` reuses columnar buffers and exposes weights through `weights()`.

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

## Same-host performance

The 2026-12-31 run used an Apple M5 Max with 18 logical CPUs, rustc 1.98.1 with native code generation, Apple Clang 21.0.0 with `-O3 -mcpu=native`, Python 3.12.14 and NumPy 2.6.0.

| Workload | Rows | Rust ms | Clang ms | NumPy ms | Clang / Rust | NumPy / Rust | Max Δ vs Clang | Max Δ vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SIPP | 9,915 | 0.005112 | 0.005462 | 0.042368 | 1.068× | 8.29× | 0 | 0 |
| FF49 | 330,554 | 0.064378 | 0.073948 | 1.386030 | 1.149× | 21.53× | 0 | 0 |
| SIPP + audit | 9,915 | 0.011743 | 0.013029 | 0.114978 | 1.109× | 9.79× | 1.78e-15 | 0 |
| FF49 + audit | 330,554 | 0.153877 | 0.169979 | 3.684811 | 1.105× | 23.95× | 2.91e-11 | 0 |

The timed kernel bins two integer columns, counts the 4 × 4 cells and writes all ATT weights. The audited variant also reports both effective sample sizes, both original-column SMDs and both variance ratios. All output weights agree byte for byte. Errors are maximum absolute differences across weights and any diagnostics, relative to Rust. A speed ratio above one favors Rust.

SIPP uses the survey cutpoints above. FF49 uses two daily return lags per industry, in basis points, with cuts at −100, 0 and 100. The arm indicates a positive current return. Each industry loses its first two dates. The panel measures scaling only.

The SIPP speedups over NumPy fall short of 10×. The larger FF49 runs exceed 20×. Each engine loads the same columnar input before three warm-up batches and nine measured batches. Reported times are medians per call. SIPP uses one native partition. FF49 uses four, with Rayon in Rust and Grand Central Dispatch in Apple Clang C. NumPy uses vectorized search and indexed counts. Parsing, process startup and serialization are excluded. Full CDF sorting, flow, MILP, CBPS and energy are verified separately and have no speed claim here. Rscript was absent on this host. The optional base R comparison runs when available. No CRAN package timings were measured.

## Estimator conventions and limits

- **Matching.** Pair, full, cardinality, genetic and CEM require binary arms. The HiGHS network LP fixes maximum pair count before minimizing cost. Full matching covers every vertex and prunes redundant arcs into stars. An isolated vertex fails full matching. Mahalanobis whitening retains singular values above 1e-12 times the largest centered-design singular value. Strata and calipers limit candidate storage, which can otherwise grow quadratically.
- **Subset selection.** The cardinality MILP maximizes the selected count under equal group sizes and absolute mean bounds. Runtime depends on the instance. CEM assigns treated weight one and control weight treated count divided by control count per retained cell. Genetic search evolves diagonal metric weights to minimize the worst absolute SMD or KS. It is a heuristic with input-order tie breaking and no guarantee of reproducing GenMatch.
- **CBPS.** Use an intercept and standardized covariates, with pivoted QR for redundant columns. `Fit.columns` lists retained original predictors. Discrete balance moments compare each inverse-weighted arm with arm zero. Continuous moments are the residual r, squared standardized residual minus one and weighted exposure-covariate products. Overidentification adds logit scores or residual-covariate products and a second GMM step using the regularized second-moment matrix. Fits can fail under separation or poor overlap. The Gaussian model requires substantive justification.
- **Energy.** Each arm minimizes `2 wᵀd − wᵀDw + λ ‖w‖²`. D holds within-arm Euclidean distances conceptually and d contains mean distances to the pooled sample. In one dimension, solve for interval CDF values and split masses equally across ties. Multivariate fits use coordinate transfers and linear working storage with quadratic initialization.
- **Balance.** SMD divides the weighted mean difference by the original root mean of the two sample variances. Weighted variance uses divisor `Σw − Σw²/Σw`. ESS is `(Σw)²/Σw²`. KS equals the maximum absolute weighted CDF difference. Mean eCDF distance averages over distinct pooled values after ties. Undefined ratios may be infinite or NaN.
- **Inference.** The binary contrast holds weights fixed and needs two positive-weight units per arm. HC methods use individual leverage. Cluster methods use one grouping variable and [CRV1–CRV3 corrections](https://arxiv.org/abs/2205.03285) on the weighted design. Bartlett HAC uses input order, retaining zero-weight positions. The bootstrap resamples positive-weight rows within each arm. None of these procedures refits the matching design or supplies complex-survey inference.

## Local verification

Run `./scripts/verify.sh` with Clang, rustfmt, Clippy, Python 3.11+, NumPy, SciPy with MILP and statsmodels. Set `PYTHON` to choose the interpreter. The gate runs the locked release suite, checks the data hashes, compares against independent numerical references and regenerates [results.json](benchmarks/results.json). The [ledger](docs/CODEBASE_LEDGER.md) gives reference methods and tolerances. There are no hosted workflows.

The code is MIT licensed. See the [manifest](data/MANIFEST.md) for data sources.
