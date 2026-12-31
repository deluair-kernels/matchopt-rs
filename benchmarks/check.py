"""Independent numerical references and same-host kernel timings."""
import csv
import hashlib
import io
import json
import platform
import statistics
import subprocess as sp
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize as opt
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp

data = Path("target/diamonds.csv")
digest = hashlib.sha256(data.read_bytes()).hexdigest()
if digest != "974c2ce1c1ce245508bd357ca11a7fba2b37813ecf0f1158808a9249ebff67a1":
    raise ValueError("diamonds.csv changed")
with data.open() as f:
    rows = list(csv.DictReader(f))
price = np.array([float(r["price"]) for r in rows])
carat = np.array([round(float(r["carat"])*100) for r in rows], dtype=float)
X = np.array([[float(r["depth"]), float(r["table"])] for r in rows])
arm = np.array([int(r["cut"] == "Ideal") for r in rows])
close = np.testing.assert_allclose


def run(args, a):
    buf = io.StringIO()
    np.savetxt(buf, a, delimiter=",", fmt="%.17g")
    result = sp.check_output(["target/release/matchopt", *args.split()], input=buf.getvalue(), text=True)
    return np.loadtxt(io.StringIO(result), delimiter=",", skiprows=1, ndmin=2)


x, t = X[:32], arm[:32]
sample = np.c_[t, x]
a, b = x[t == 1], x[t == 0]
D = cdist(a, b)
ij = opt.linear_sum_assignment(D)
pairs = run("pair euclidean", sample)
assert len(pairs) == min(D.shape)
close(pairs[:, 2].sum(), D[ij].sum())
A = np.vstack([np.kron(np.eye(len(a)), np.ones(len(b))),
               np.tile(np.eye(len(b)), (1, len(a)))])
full = opt.linprog(D.ravel(), -A, -np.ones(len(t)), bounds=(0, 1))
assert full.success
edges = run("full euclidean", sample)
assert set(edges[:, :2].ravel()) == set(range(len(t)))
close(edges[:, 2].sum(), full.fun)
sign = 2*t-1
C = x.T*sign
constraints = np.vstack([sign, -sign, C-.05, -C-.05])
milp = opt.milp(-np.ones(len(t)), integrality=1, bounds=opt.Bounds(0, 1),
                constraints=opt.LinearConstraint(constraints, -np.inf, 0))
keep = run("cardinality 0.1,0.1", sample).ravel()
assert milp.success and np.max(constraints @ keep) < 1e-7
close(keep.sum(), -milp.fun)
w = run("energy 0.25", sample).ravel()
for label in [0, 1]:
    z = x[t == label]
    H = .25*np.eye(len(z))-cdist(z, z)
    q = cdist(z, x).mean(axis=1)
    def loss(v):
        return v @ H @ v + 2*q @ v
    qp = opt.minimize(loss, np.ones(len(z))/len(z), jac=lambda v: 2*(H@v+q),
                      method="SLSQP", bounds=[(0, 1)]*len(z),
                      constraints=dict(type="eq", fun=lambda v: v.sum()-1),
                      options=dict(ftol=1e-12))
    assert qp.success
    close(loss(w[t == label]), qp.fun, atol=1e-9, rtol=0)
stats = run("audit", np.c_[t, np.ones(len(t)), x])
close(stats[:, 3], (a.mean(0)-b.mean(0))/np.sqrt((a.var(0, ddof=1)+b.var(0, ddof=1))/2))
close(stats[:, 4], a.var(0, ddof=1)/b.var(0, ddof=1))
close(stats[:, 5], [ks_2samp(ai, bi).statistic for ai, bi in zip(a.T, b.T)])
idx = np.arange(0, len(rows), 41)
z = X[idx]
z = (z-z.mean(0))/z.std(0)
Z = np.c_[np.ones(len(z)), z]
multi = np.array([{"Ideal": 1, "Premium": 2}.get(rows[i]["cut"], 0) for i in idx])
def reference_gmm(treatment, continuous, over):
    """Two-step GMM by SciPy trust-region least squares."""
    n, p = Z.shape
    if continuous:
        y = (treatment-treatment.mean())/treatment.std()
        q = p+1
        def contributions(b):
            residual = y-Z@b[:p]
            sd = np.exp(b[-1])
            u = residual/sd
            w = sd*np.exp((u*u-y*y)/2)
            g = np.c_[residual, (w*y)[:, None]*z, u*u-1]
            if over:
                g = np.c_[g, residual[:, None]*z]
            return g, w
    else:
        indicator = np.eye(treatment.max()+1)[treatment]
        q = (indicator.shape[1]-1)*p
        def contributions(b):
            exp = np.exp(np.c_[np.zeros(n), Z@b.reshape(-1, p).T])
            prob = exp/exp.sum(axis=1, keepdims=True)
            inverse = indicator/prob
            contrasts = inverse[:, 1:]-inverse[:, :1]
            if over:
                contrasts = np.c_[contrasts, (indicator-prob)[:, 1:]]
            return (contrasts[:, :, None]*Z[:, None, :]).reshape(n, -1), inverse.sum(axis=1)
    def solve(b, transform):
        result = opt.least_squares(lambda v: transform @ contributions(v)[0].mean(0),
                                   b, ftol=1e-13, xtol=1e-13, gtol=1e-12)
        assert result.success
        return result.x
    start = np.zeros(q)
    beta = solve(start, np.eye(contributions(start)[0].shape[1]))
    if over:
        g = contributions(beta)[0]
        cov = g.T@g/n
        cov += np.eye(len(cov))*1e-8*np.trace(cov)/len(cov)
        beta = solve(beta, np.linalg.inv(np.linalg.cholesky(cov)))
    return contributions(beta)[1]


for treatment in [arm[idx], multi, np.log(price[idx])]:
    continuous = treatment.dtype.kind == "f"
    cmd = "continuous" if continuous else "cbps"
    for mode in ["exact", "over"]:
        weights = run(cmd+" "+mode, np.c_[treatment, z]).ravel()
        assert np.isfinite(weights).all() and weights.min() > 0
        close(weights, reference_gmm(treatment, continuous, mode == "over"), rtol=2e-5, atol=1e-7)
        if mode == "exact":
            if continuous:
                y = (treatment-treatment.mean())/treatment.std()
                close(z.T @ (weights*y)/len(z), 0, atol=1e-8)
            else:
                sums = np.array([Z[treatment == j].T @ weights[treatment == j]
                                 for j in np.unique(treatment)])
                close(np.diff(sums, axis=0)/len(z), 0, atol=1e-8)
# An independent KKT check on all observations via sorted distance sums.
def abs_product(x, weights):
    order = np.argsort(x)
    v, mass = x[order], weights[order]
    prefix = np.cumsum(mass)
    moment = np.cumsum(mass*v)
    out = np.empty_like(v)
    out[order] = v*(2*prefix-prefix[-1]) + moment[-1]-2*moment
    return out


ew = run("energy", np.c_[arm, price]).ravel()
target = abs_product(price, np.full(len(price), 1/len(price)))
for label in [0, 1]:
    mask = arm == label
    close(ew[mask].sum(), 1.)
    assert ew[mask].min() >= 0
    gradient = target[mask]-abs_product(price[mask], ew[mask])
    assert np.ptp(gradient) < 1e-6
print("SciPy parity passed")


def native(command):
    payload = price.astype("<f8").tobytes()+carat.astype("<f8").tobytes()
    lines = sp.check_output(command, input=payload).splitlines()
    return list(map(float, lines[:-1])), json.loads(lines[-1])


def numpy_moments(x, w):
    wx = w*x
    return w.sum(), (w*w).sum(), wx.sum(), (wx*x).sum()


runs, checks = {}, {}
for name, cmd in [("rust", ["target/release/kernel"]), ("clang", ["target/reference", str(len(price))])]:
    runs[name], checks[name] = native(cmd)
runs["numpy"] = []
for i in range(12):
    start = time.perf_counter_ns()
    for _ in range(300):
        result = numpy_moments(price, carat)
    elapsed = time.perf_counter_ns()-start
    if i >= 3:
        runs["numpy"].append(elapsed/300)
checks["numpy"] = list(result)
assert all(len(v) == 9 for v in runs.values())
assert checks["rust"] == checks["clang"] == checks["numpy"]
median = {k: statistics.median(v) for k, v in runs.items()}
speedup = {k: v/median["rust"] for k, v in median.items() if k != "rust"}
def version(*cmd):
    return sp.check_output(cmd, text=True).splitlines()[0]
report = dict(kernel="weighted moments", rows=len(rows), sha256=digest,
              host=platform.platform(), cpu=version("sysctl","-n","machdep.cpu.brand_string")
              if platform.system()=="Darwin" else platform.processor() or platform.machine(),
              rust=version("rustc","-V"), clang=version("clang","--version"), flags="-O3",
              python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
              warmups=3, calls_per_run=300, ns_per_call=runs, median_ns=median,
              speedup_vs=speedup, checksums=checks)
Path("benchmarks/results.json").write_text(json.dumps(report, indent=2)+"\n")
print(median, speedup)
