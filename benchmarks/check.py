"""Independent numerical references and same-host kernel timings."""

import io
import json
import subprocess as sp
from math import fsum
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from measure import benchmark, survey
from scipy import optimize as opt
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp

if not __debug__:
    raise RuntimeError("verification requires Python assertions")

X = survey[:, [3, 6]]
arm = survey[:, 10].astype(int)
income = survey[:, 4]
errors = {}
close = np.testing.assert_allclose


def run(args, a):
    buf = io.StringIO()
    np.savetxt(buf, a, delimiter=",", fmt="%.17g")
    result = sp.check_output(
        ["target/release/matchopt", *args.split()], input=buf.getvalue(), text=True
    )
    return np.loadtxt(io.StringIO(result), delimiter=",", skiprows=1, ndmin=2)


sample_ids = np.linspace(0, len(X) - 1, 32, dtype=int)
x, t = X[sample_ids], arm[sample_ids]
sample = np.c_[t, x]
a, b = x[t == 1], x[t == 0]
D = cdist(a, b)
ij = opt.linear_sum_assignment(D)
pairs = run("pair euclidean", sample)
assert len(pairs) == min(D.shape)
errors["pair_cost"] = float(abs(pairs[:, 2].sum() - D[ij].sum()))
A = np.vstack(
    [np.kron(np.eye(len(a)), np.ones(len(b))), np.tile(np.eye(len(b)), (1, len(a)))]
)
full = opt.linprog(D.ravel(), -A, -np.ones(len(t)), bounds=(0, 1))
assert full.success
edges = run("full euclidean", sample)
assert set(edges[:, :2].ravel()) == set(range(len(t)))
errors["full_cost"] = float(abs(edges[:, 2].sum() - full.fun))
# Redundant covariates must give the same pseudoinverse distances.
wide = np.column_stack([x, x[:, 1], x.sum(1)])
maha = cdist(
    wide[t == 1], wide[t == 0], metric="mahalanobis", VI=np.linalg.pinv(np.cov(wide.T))
)
sol = run("pair mahalanobis", np.c_[t, wide])
errors["singular_mahalanobis"] = float(
    abs(sol[:, 2].sum() - maha[opt.linear_sum_assignment(maha)].sum())
)

sign = 2 * t - 1
C = x.T * sign
constraints = np.vstack([sign, -sign, C - 0.05, -C - 0.05])
milp = opt.milp(
    -np.ones(len(t)),
    integrality=1,
    bounds=opt.Bounds(0, 1),
    constraints=opt.LinearConstraint(constraints, -np.inf, 0),
)
keep = run("cardinality 0.1,0.1", sample).ravel()
assert milp.success and np.max(constraints @ keep) < 1e-7
errors["cardinality"] = float(abs(keep.sum() + milp.fun))
w = run("energy 0.25", sample).ravel()
for label in [0, 1]:
    z = x[t == label]
    H = 0.25 * np.eye(len(z)) - cdist(z, z)
    q = cdist(z, x).mean(axis=1)

    def loss(v, H=H, q=q):
        return v @ H @ v + 2 * q @ v

    qp = opt.minimize(
        loss,
        np.ones(len(z)) / len(z),
        jac=lambda v, H=H, q=q: 2 * (H @ v + q),
        method="SLSQP",
        bounds=[(0, 1)] * len(z),
        constraints={"type": "eq", "fun": lambda v: v.sum() - 1},
        options={"ftol": 1e-12},
    )
    assert qp.success
    errors[f"energy_objective_{label}"] = float(abs(loss(w[t == label]) - qp.fun))
gw = run("genetic 8:401", sample).ravel()
assert np.array_equal(gw, run("genetic 8:401", sample).ravel())
assert np.all(gw[t == 1] == 1) and gw[t == 0].sum() == len(a)
baseline = np.ones(len(t))
baseline[t == 0] = np.bincount(
    cdist(a / x.std(0), b / x.std(0)).argmin(1), minlength=len(b)
)


def fitness(weights):
    diags = run("audit", np.c_[t, weights, x])
    return max(np.abs(diags[:, 3]).max(), diags[:, 5].max())


assert fitness(gw) <= fitness(baseline) + 1e-12

stats = run("audit", np.c_[t, np.ones(len(t)), x])
close(
    stats[:, 3],
    (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2),
)
close(stats[:, 4], a.var(0, ddof=1) / b.var(0, ddof=1))
close(stats[:, 5], [ks_2samp(ai, bi).statistic for ai, bi in zip(a.T, b.T)])
idx = np.arange(0, len(arm), 7)
z = X[idx]
z = (z - z.mean(0)) / z.std(0)
Z = np.c_[np.ones(len(z)), z]
multi = np.minimum(survey[idx, 5].astype(int) - 1, 2)


def reference_gmm(treatment, continuous, over):
    """Two-step GMM by SciPy trust-region least squares."""
    n, p = Z.shape
    if continuous:
        y = (treatment - treatment.mean()) / treatment.std()
        q = p + 1

        def contributions(b):
            residual = y - Z @ b[:p]
            sd = np.exp(b[-1])
            u = residual / sd
            w = sd * np.exp((u * u - y * y) / 2)
            g = np.c_[residual, (w * y)[:, None] * z, u * u - 1]
            if over:
                g = np.c_[g, residual[:, None] * z]
            return g, w
    else:
        indicator = np.eye(treatment.max() + 1)[treatment]
        q = (indicator.shape[1] - 1) * p

        def contributions(b):
            exp = np.exp(np.c_[np.zeros(n), Z @ b.reshape(-1, p).T])
            prob = exp / exp.sum(axis=1, keepdims=True)
            inverse = indicator / prob
            contrasts = inverse[:, 1:] - inverse[:, :1]
            if over:
                contrasts = np.c_[contrasts, (indicator - prob)[:, 1:]]
            return (contrasts[:, :, None] * Z[:, None, :]).reshape(n, -1), inverse.sum(
                axis=1
            )

    def solve(b, transform):
        result = opt.least_squares(
            lambda v: transform @ contributions(v)[0].mean(0),
            b,
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-12,
        )
        assert result.success

        def gradient(v):
            residual = transform @ contributions(v)[0].mean(0)
            jac = np.column_stack(
                [
                    transform
                    @ contributions(v + 1j * 1e-20 * delta)[0].mean(0).imag
                    / 1e-20
                    for delta in np.eye(len(v))
                ]
            )
            return jac.T @ residual

        polished = opt.root(gradient, result.x, tol=1e-12)
        assert np.linalg.norm(gradient(polished.x), np.inf) < 1e-11
        return polished.x

    start = np.zeros(q)
    beta = solve(start, np.eye(contributions(start)[0].shape[1]))
    if over:
        g = contributions(beta)[0]
        cov = g.T @ g / n
        cov += np.eye(len(cov)) * 1e-8 * np.trace(cov) / len(cov)
        beta = solve(beta, np.linalg.inv(np.linalg.cholesky(cov)))
    return contributions(beta)[1]


for treatment in [arm[idx], multi, np.arcsinh(income[idx] / 30000.0)]:
    continuous = treatment.dtype.kind == "f"
    cmd = "continuous" if continuous else "cbps"
    for mode in ["exact", "over"]:
        weights = run(cmd + " " + mode, np.c_[treatment, z]).ravel()
        assert np.isfinite(weights).all() and weights.min() > 0
        reference = reference_gmm(treatment, continuous, mode == "over")
        errors[
            f"{cmd}_{mode}_{len(np.unique(treatment)) if not continuous else 'gaussian'}"
        ] = float(np.max(np.abs(weights - reference)))
        close(weights, reference, rtol=0, atol=1e-10)
        if mode == "exact":
            if continuous:
                y = (treatment - treatment.mean()) / treatment.std()
                close(z.T @ (weights * y) / len(z), 0, atol=1e-10)
            else:
                sums = np.array(
                    [
                        Z[treatment == j].T @ weights[treatment == j]
                        for j in np.unique(treatment)
                    ]
                )
                close(np.diff(sums, axis=0) / len(z), 0, atol=1e-10)


# An independent KKT check on all observations via sorted distance sums.
def abs_product(x, weights):
    order = np.argsort(x)
    v, mass = x[order], weights[order]
    prefix = np.cumsum(mass)
    moment = np.cumsum(mass * v)
    out = np.empty_like(v)
    out[order] = v * (2 * prefix - prefix[-1]) + moment[-1] - 2 * moment
    return out


ew = run("energy", np.c_[arm, income]).ravel()
target = abs_product(income, np.full(len(income), 1 / len(income)))
for label in [0, 1]:
    mask = arm == label
    close(ew[mask].sum(), 1.0)
    assert ew[mask].min() >= 0
    gradient = target[mask] - abs_product(income[mask], ew[mask])
    assert np.ptp(gradient) < 1e-6


# Check the tridiagonal ridge solution independently on the original scale.
for shift in [0.0, 1e15]:
    values = x[:, 0] + shift
    mass = run("energy 0.7", np.c_[t, values]).ravel()
    for label in [0, 1]:
        v = values[t == label, None]
        r = mass[t == label]
        grad = cdist(v, values[:, None]).mean(1) - cdist(v, v) @ r + 0.7 * r
        errors[f"ridge_kkt_{int(shift)}_{label}"] = float(np.ptp(grad))
        assert r.min() >= 0
        close(r.sum(), 1.0, rtol=0, atol=1e-12)

binary = run("cbps exact", np.c_[arm[idx], z]).ravel()
redundant = run(
    "cbps exact", np.c_[arm[idx], z, z[:, 1], z.sum(1), np.ones(len(z))]
).ravel()
errors["redundant_predictors"] = float(np.max(abs(binary - redundant)))


def named(*args, path="data/sipp1991_401k.csv"):
    result = sp.check_output(
        ["target/release/matchopt", *args, "--input", path], text=True
    )
    return np.loadtxt(io.StringIO(result), delimiter=",", skiprows=1, ndmin=2)


# Incomplete JSON records are rejected unless deletion is explicit.
records = [
    {"t": int(arm[i]), "age": survey[i, 3], "educ": survey[i, 6]} for i in sample_ids
]
records[1]["age"] = None
records[7]["educ"] = "NaN"
json_file = Path("target/sipp_subset.json")
json_file.write_text(json.dumps(records))
args = ["cem", "35,45,55;12,16", "--columns", "t,age,educ"]
bad = sp.run(
    ["target/release/matchopt", *args, "--input", json_file],
    check=False,
    capture_output=True,
)
assert bad.returncode == 2 and b"missing value" in bad.stderr
complete = named(*args, "--drop-missing", path=json_file)
assert np.array_equal(complete[:, 0], np.delete(np.arange(len(t)), [1, 7]))
close(
    complete[:, 1],
    run("cem 35,45,55;12,16", np.delete(sample, [1, 7], axis=0)).ravel(),
    rtol=0,
    atol=0,
)

grouped = named(
    "pair",
    "euclidean",
    "--columns",
    "t,educ",
    "--strata",
    "age",
    "--drop-missing",
    path=json_file,
)
for i, j, cost in grouped:
    hi, lo = records[int(i)], records[int(j)]
    assert hi["t"] == 1 and lo["t"] == 0 and hi["age"] == lo["age"]
    assert cost == abs(hi["educ"] - lo["educ"])
studies = {"unweighted": np.ones(len(arm))}
data = survey[:, [3, 4, 6]]
cem = named("cem", "35,45,55;20000,40000,60000", "--columns", "e401,age,inc")
assert np.array_equal(cem[:, 0], np.arange(len(arm)))
studies["cem"] = cem[:, 1]
studies["exact_cbps"] = named("cbps", "exact", "--columns", "e401,age,inc,educ")[:, 1]
key = np.digitize(data[:, 0], [35, 45, 55]) * 4 + np.digitize(
    income, [20000, 40000, 60000]
)
for cell in np.unique(key):
    subset = key == cell
    n1 = arm[subset].sum()
    n0 = subset.sum() - n1
    assert n1 and n0
    close(cem[subset, 1], np.where(arm[subset], 1, n1 / n0), rtol=0, atol=0)


def reference_audit(x, w):
    parts = []
    vals, ix = np.unique(x, return_inverse=True)
    for a in [1, 0]:
        mask = arm == a
        v = x[mask]
        r = w[mask] / w[mask].sum()
        mu = r @ v
        cdf = np.cumsum(np.bincount(ix[mask], r, minlength=len(vals)))
        parts.append(
            (mu, v.var(ddof=1), r @ ((v - mu) ** 2) / (1 - r @ r), cdf, 1 / (r @ r))
        )
    hi, lo = parts
    gaps = np.abs(hi[3] - lo[3])
    return [
        (hi[0] - lo[0]) / np.sqrt((hi[1] + lo[1]) / 2),
        hi[2] / lo[2],
        gaps.max(),
        gaps.max(),
        gaps.mean(),
        hi[4],
        lo[4],
    ]


empirical = {}
for name, w in studies.items():
    stats = run("audit", np.c_[arm, w, data])[:, 3:]
    ref = np.array([reference_audit(col, w) for col in data.T])
    errors[f"{name}_audit"] = float(np.abs(stats - ref).max())
    empirical[name] = {
        "ess": stats[0, -2:].tolist(),
        "smd": stats[:, 0].tolist(),
        "variance_ratio": stats[:, 1].tolist(),
        "ks": stats[:, 2].tolist(),
        "ecdf_mean": stats[:, 4].tolist(),
        "positive": int((w > 0).sum()),
    }

weight_file = Path("target/sipp_weights.csv")
np.savetxt(
    weight_file,
    cem,
    delimiter=",",
    header="row,weight",
    fmt=["%d", "%.17g"],
    comments="",
)
w = studies["cem"]
y = survey[:, 1]
model = sm.WLS(y, sm.add_constant(arm), weights=w).fit(method="qr")


def effect(option):
    args = ["effect", option, "--columns", "e401,net_tfa", "--weights", weight_file]
    if option.startswith("crv"):
        args += ["--cluster", "age"]
    return named(*args)[0]


refs = {
    f"hc{i}": model.get_robustcov_results(cov_type=f"HC{i}").bse[1] for i in range(4)
}
refs["hac:4"] = model.get_robustcov_results(
    cov_type="HAC", maxlags=4, use_correction=False
).bse[1]
ids = survey[:, 3]
refs["crv1"] = model.get_robustcov_results(cov_type="cluster", groups=ids).bse[1]
# Independent cluster-block leverage matrices on the whitened design.
wx = model.model.wexog
bread = np.linalg.inv(wx.T @ wx)


def difference(excluded):
    def mean(mask):
        return fsum(w[mask] * y[mask]) / fsum(w[mask])

    return mean((arm == 1) & ~excluded) - mean((arm == 0) & ~excluded)


full_diff = difference(np.zeros(len(arm), dtype=bool))
q2 = q3 = 0.0
for g in np.unique(ids):
    rows = ids == g
    block = wx[rows]
    val, vec = np.linalg.eigh(np.eye(rows.sum()) - block @ bread @ block.T)
    adj = vec @ ((vec.T @ model.wresid[rows]) / np.sqrt(val))
    q2 += (bread @ block.T @ adj)[1] ** 2
    q3 += (difference(rows) - full_diff) ** 2
refs["crv2"] = np.sqrt(q2)
refs["crv3"] = np.sqrt(q3 * (1 - 1 / len(np.unique(ids))))
for method, expected in refs.items():
    actual = effect(method)
    errors[method] = float(abs(actual[3] - expected))
    close(actual[2], model.params[1], rtol=1e-12)
empirical["contrast"] = effect("hc3").tolist()
boot = effect("bootstrap:199:401")
assert boot[-1] > 0 and np.array_equal(boot, effect("bootstrap:199:401"))
empirical["bootstrap_se"] = float(boot[-1])
print("Maximum reference discrepancy", max(errors.items(), key=lambda p: p[1]))
assert all(v <= 1e-10 for v in errors.values()), errors
benchmark(empirical, errors)
