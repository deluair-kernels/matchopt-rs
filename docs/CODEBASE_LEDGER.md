# Codebase ledger

## Verified 2026-12-31

The workspace builds `matchopt-core`, the `matchopt` CLI and the in-process `kernel` driver. The release profile already used optimization level 3, fat LTO and one codegen unit before this upgrade. Verification is local. [Data provenance](../data/MANIFEST.md) and [measured results](../benchmarks/results.json) are tracked with the code.

| Component | Invariant and change | Evidence |
|---|---|---|
| [Input](../crates/matchopt-cli/src/input.rs) | Named CSV or JSON records and legacy numeric stdin. Strict missingness by default. Complete cases keep zero-based input record IDs. A separate weight file must match those IDs in order. | SIPP CSV, JSON subset with missing fields, matching by exact age and attached CEM weights |
| [Matching](../crates/matchopt-core/src/matching.rs) | Centered SVD replaces covariance eigendecomposition. Pair fixes maximum flow, full enforces coverage, and both require binary arcs. MILP rows are scaled and selections rechecked in original units. | SciPy assignment including singular covariates, LP coverage and MILP count on 32 evenly spaced survey records. Both LP/MILP interfaces use HiGHS. |
| CEM and genetic matching | Dense mixed-radix grid up to 262,144 cells, ordered sparse fallback. Two-column integer cut searches reuse counts and output buffers. Genetic matching evolves diagonal distances with replacement. | Per-cell survey ATT ratios, seeded search versus initial metric, all-row kernel comparisons |
| [CBPS](../crates/matchopt-core/src/cbps.rs) | Rank reduction precedes the observation-count check. Pivoted QR selects standardized columns. Analytic derivatives, augmented damped SVD, Cholesky whitening and local score refinement replace parameter-wise moment differences and normal equations. | SciPy least squares with complex-step score refinement on 1,417 SIPP rows, every seventh starting at index 0. Binary eligibility, household size grouped as 1, 2, 3+, and asinh(income / 30,000) exposure. Age and education predictors. Six fitted vectors plus a redundant design. |
| [Energy](../crates/matchopt-core/src/energy.rs) | Sorted one-dimensional support and tridiagonal ridge solve avoid cancellation in raw prefix sums. Multivariate initialization splits rows with scoped threads from 2,048 rows. | SciPy SLSQP by arm, tied support, ridge stationarity before and after a 1e15 offset, full-sample income KKT check |
| [Audit](../crates/matchopt-core/src/audit.rs) | Rescale weights per arm before summing squares. Original pooled SD includes zero-weight observations. Tied CDF jumps use compensated accumulation. | NumPy weighted moments, effective sizes and empirical CDFs on all survey rows before weighting, after CEM and after CBPS |
| [Inference](../crates/matchopt-core/src/inference.rs) | Fixed-weight binary contrast. HC0–HC3, CRV1–CRV3, Bartlett HAC, seeded stratified bootstrap. | statsmodels QR WLS for HC, HAC and CRV1. Symmetric inverse square root of cluster residual blocks for CRV2. Direct delete-cluster mean contrasts for CRV3. Bootstrap repeatability only. |
| [Local gate](../scripts/verify.sh) | Reject workflow YAML and tracked runner debris. Check formatting, Clippy, locked release build, Rust tests, reference comparisons and whitespace. | [Python checks](../benchmarks/check.py), [timing harness](../benchmarks/measure.py), [Rust integration suite](../crates/matchopt-core/tests/study.rs) |

## Interpretation and remaining limits, 2026-12-31

- **High relevance to interpretation.** The benchmark replaces a diamonds four-sum timing. It measures CEM and optional ESS, SMD and variance ratios. The general sorted CDF audit, optimizers, inference, parsing and process startup are outside the timers. The stress split is descriptive.
- **Numerical scope.** The 1e-10 absolute gate covers every timed vector and the recorded reference discrepancies. Full-sample income energy uses a separate 1e-6 gradient-range check on the source scale. Iterative optimization has no universal 1e-10 accuracy guarantee.
- **Inference scope.** Age clusters and file-order HAC in verification exercise covariance formulas. They do not establish a sampling or temporal structure for the survey. Estimated weights stay fixed. No design-based survey variance, rematching bootstrap or causal identification guarantee.
- **Performance scope.** Candidate materialization can grow quadratically. Genetic search scans every cross-arm pair per candidate. The multivariate energy initializer still takes quadratic work. The optional R reference requires Rscript and has no measurement on this host.
