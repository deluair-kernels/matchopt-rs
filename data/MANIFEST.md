# Empirical data

Verified on 2026-12-31. Counts exclude the header. The two committed UTF-8 CSVs contain no missing fields. SHA-256 covers file bytes including line endings.

| File | Vintage | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| [sipp1991_401k.csv](sipp1991_401k.csv) | 1991 SIPP 401(k) extract | 9,915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| [ff49_bp.csv](ff49_bp.csv) | 2000-01-03 through 2026-10-30, October 2026 CRSP release | 6,748 | 50 | `f81805138dcd600bfdb8688c612a0ab7bd25f5b9462aac53076f3463f31fbc1e` |

## SIPP

Copied the staged `sipp1991_401k.csv` unchanged. Verified every column name and numeric value in row order against the [public DML replication extract](https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta) (SHA-256 `1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2`) with categorical conversion disabled. See [DoubleML's dataset references](https://docs.doubleml.org/stable/api/generated/doubleml.datasets.fetch_401K.html). The sample is the research extract of the Survey of Income and Program Participation.

The Stata variable labels distinguish eligibility (`e401`) from participation (`p401`). The study uses household head age (`age`), household income (`inc`), head's years of education (`educ`) and net total financial assets (`net_tfa`). Monetary values retain their original scale. No trimming, inflation adjustment or population expansion is applied.

## Daily industry returns

Source is the [Kenneth R. French Data Library, 49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip) (SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`). This rolling download may change. The archived member used for comparison was `49_Industry_Portfolios_Daily.csv`, first data block, “Average Value Weighted Returns -- Daily”. The provider credits Eugene F. Fama and Kenneth R. French. The repository's code license does not relicense third-party data.

Verified all dates, headers and values against the staged `ff49_daily_2000_2026.csv` (SHA-256 `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`). Source percentages divided by 100 agree with the staged fractional returns to within 1e-15. Neither source sentinel (−99.99 or −999 percent) occurs in the window. Retained YYYYMMDD and converted each fractional return to the nearest integer basis point. Dividing by 10,000 exactly reproduces the staged values.

For the stress workload, each industry on trading day t contributes one observation from its third available date onward. The indicator is 1 for a positive return on t and 0 otherwise. The two features are returns at t−1 and t−2 for that industry. Flattening in date-major order yields (6,748 − 2) × 49 = 330,554 records, with no padding or repeated sampling. The sign split is a computational balancing exercise with no causal interpretation.
