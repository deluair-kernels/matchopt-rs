# Codebase ledger

| Path | Responsibility | Checks |
|---|---|---|
| `crates/matchopt-core/src/lib.rs` | Borrowed row-major design, arm indexing | Reject ragged, nonfinite, empty or missing-arm inputs |
| `matching.rs` | Covariance whitening, score range search, bipartite flow LP, binary MILP and CEM | Sparse maximum cardinality, full coverage with excess edges, isolated vertices, singular covariance, caliper endpoints, ATT weights |
| `cbps.rs` | Standardization, multinomial and Gaussian moments, damped Gauss–Newton, two-step GMM | Six weight vectors checked against SciPy least squares |
| `energy.rs` | Integrated CDF projection and simplex two-coordinate descent | Ties, unit mass, symmetry, multivariate objective against SLSQP |
| `audit.rs` | Eight-lane moment reduction, weighted sample variance, tied CDF sweep | SMD, ESS, variance ratio, KS and mean CDF gap |
| `crates/matchopt-cli/src/main.rs` | Numeric CSV adapter | Subprocess comparisons in Python |
| `benchmarks/{kernel.rs,reference.c,check.py}` | In-process timing and independent references | Exact equality of all four reductions before writing JSON |

## Local receipt

Run `scripts/verify.sh` from a Git checkout. The release suite includes ten integration tests in `crates/matchopt-core/tests/study.rs`. The Python gate checks pair cost against linear assignment, full coverage and cost against linear programming, and cardinality against a separate SciPy MILP formulation. SciPy and the Rust binding both use HiGHS for LP/MILP. The energy objective tolerance is 1e-9, CBPS weight tolerances are 2e-5 relative and 1e-7 absolute, and exact balance residuals must be below 1e-8. Timing samples and compiler versions are in [results.json](../benchmarks/results.json).

The workflow guard rejects YAML files under `.github/workflows`. The tracked-file guard checks runner metadata and completion markers. No external CI is configured.
