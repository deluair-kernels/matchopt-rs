"""Time two-column ATT CEM from contiguous arrays through all row weights."""

import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess as sp
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
import statsmodels


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(name, sha, shape):
    path = Path("data", name)
    assert digest(path.read_bytes()) == sha
    assert sha in Path("data/MANIFEST.md").read_text()
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    assert a.shape == shape and np.isfinite(a).all()
    return a, sha


survey, survey_sha = read(
    "sipp1991_401k.csv",
    "d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4",
    (9915, 14),
)
panel, panel_sha = read(
    "ff49_bp.csv",
    "f81805138dcd600bfdb8688c612a0ab7bd25f5b9462aac53076f3463f31fbc1e",
    (6748, 50),
)


def version(*cmd):
    return sp.check_output(cmd, text=True, stderr=sp.STDOUT).splitlines()[0]


def measure(x, y, t, cuts, reps, sha, audit):
    n = len(t)
    assert all(np.array_equal(a, np.asarray(a, dtype="<i4")) for a in (x, y, cuts))
    x, y, cuts = (np.ascontiguousarray(a, dtype="<i4") for a in (x, y, cuts))
    arm = np.ascontiguousarray(t, dtype=np.uint8)
    payload = cuts.tobytes() + x.tobytes() + y.tobytes() + arm.tobytes()
    samples, weights = {}, {}
    engines = {"rust": ["target/release/kernel"], "clang": ["target/reference"]}
    if shutil.which("Rscript"):
        engines["R"] = ["Rscript", "--vanilla", "benchmarks/reference.R"]
    for name, cmd in engines.items():
        cmd = cmd + [str(n), str(reps), "audit" if audit else "fit"]
        if name == "R":
            output = Path("target/weights.bin")
            sp.run(cmd + [str(output)], input=payload, check=True)
            result = output.read_bytes()
        else:
            result = sp.check_output(cmd, input=payload)
        data = np.frombuffer(result, dtype="<f8")
        assert data.shape == (n + 9 + 6 * audit,)
        samples[name] = data[:9].tolist()
        weights[name] = data[9:]

    def numpy_fit():
        key = np.searchsorted(cuts[:3], x, side="right")
        key *= 4
        key += np.searchsorted(cuts[3:], y, side="right")
        key *= 2
        key += arm
        counts = np.bincount(key, minlength=32).reshape(16, 2)
        lo, hi = counts.T
        lut = np.zeros(32)
        np.divide(hi, lo, out=lut[::2], where=lo > 0)
        lut[1::2] = (hi > 0) & (lo > 0)
        w = lut[key]
        if not audit:
            return w
        moments = []
        for col in (x, y):
            v = col.astype(float) - col[0]
            moments.extend(
                [
                    np.bincount(key, v, minlength=32),
                    np.bincount(key, v * v, minlength=32),
                ]
            )
        moments = np.array(moments).reshape(4, 16, 2)
        base = moments.sum(1)
        adj = (moments * lut.reshape(16, 2)).sum(1)
        mass = counts * lut.reshape(16, 2)
        sw = mass.sum(0)
        ss = (mass * lut.reshape(16, 2)).sum(0)
        num = counts.sum(0)
        var = (base[1::2] - base[::2] ** 2 / num) / (num - 1)
        weighted = (adj[1::2] - adj[::2] ** 2 / sw) / (sw - ss / sw)
        means = adj[::2] / sw
        smd = (means[:, 1] - means[:, 0]) / np.sqrt(var.mean(1))
        ratios = weighted[:, 1] / weighted[:, 0]
        return w, np.concatenate((sw**2 / ss, np.column_stack([smd, ratios]).ravel()))

    samples["numpy"] = []
    for i in range(12):
        start = time.perf_counter_ns()
        for _ in range(reps):
            result = numpy_fit()
        ms = (time.perf_counter_ns() - start) / 1e6 / reps
        if i >= 3:
            samples["numpy"].append(ms)
    if audit:
        result = np.concatenate(result)
    weights["numpy"] = result
    assert all(len(v) == 9 and min(v) > 0 for v in samples.values())
    med = {k: statistics.median(v) for k, v in samples.items()}
    errors = {k: float(np.max(np.abs(v - result))) for k, v in weights.items()}
    assert all(v <= 1e-10 for v in errors.values()), errors
    for values in weights.values():
        assert np.array_equal(values[:n], result[:n])
    differences = {
        k: float(np.abs(v - weights["rust"]).max()) for k, v in weights.items()
    }
    assert max(differences.values()) <= 1e-10
    return {
        "rows": n,
        "native_partitions": 4 if n >= 131072 else 1,
        "max_abs_error_vs_rust": differences,
        "data_sha256": sha,
        "input_sha256": digest(payload),
        "cuts": cuts.tolist(),
        "calls_per_run": reps,
        "samples_ms": samples,
        "median_ms": med,
        "rust_speedup": {k: v / med["rust"] for k, v in med.items()},
        "max_abs_error_vs_numpy": errors,
        "weights_sha256": {k: digest(v[:n].tobytes()) for k, v in weights.items()},
        "diagnostics": {k: v[n:].tolist() for k, v in weights.items()},
        "sums": {k: float(v[:n].sum()) for k, v in weights.items()},
    }


def benchmark(empirical, parity):
    ff = panel[:, 1:]
    results = {}
    for audit in [False, True]:
        suffix = " + audit" if audit else ""
        results["SIPP" + suffix] = measure(
            survey[:, 3],
            survey[:, 4],
            survey[:, 10],
            [35, 45, 55, 20000, 40000, 60000],
            3000,
            survey_sha,
            audit,
        )
        results["FF49" + suffix] = measure(
            ff[1:-1].ravel(),
            ff[:-2].ravel(),
            (ff[2:] > 0).ravel(),
            [-100, 0, 100] * 2,
            96,
            panel_sha,
            audit,
        )
    for name in ["SIPP", "FF49"]:
        assert (
            results[name]["weights_sha256"]
            == results[name + " + audit"]["weights_sha256"]
        )
    cem = empirical["cem"]
    expected = [
        *cem["ess"][::-1],
        cem["smd"][0],
        cem["variance_ratio"][0],
        cem["smd"][1],
        cem["variance_ratio"][1],
    ]
    np.testing.assert_allclose(
        results["SIPP + audit"]["diagnostics"]["rust"], expected, atol=1e-10, rtol=0
    )
    darwin = platform.system() == "Darwin"
    report = {
        "utc": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "cpu": version("sysctl", "-n", "machdep.cpu.brand_string")
        if darwin
        else platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": int(version("sysctl", "-n", "hw.memsize"))
        if darwin
        else os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "rust": version("rustc", "-V"),
        "rustflags": os.environ.get("RUSTFLAGS", ""),
        "clang": version("clang", "--version"),
        "clang_flags": os.environ["CFLAGS"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "R": version("Rscript", "--version") if shutil.which("Rscript") else None,
        "kernel": "two-column CEM, 4 x 4 bins, ATT weights",
        "profile": "release, opt-level=3, lto=fat, codegen-units=1",
        "diagnostic_order": [
            "ess_control",
            "ess_treated",
            "smd_x",
            "vr_x",
            "smd_y",
            "vr_y",
        ],
        "absolute_tolerance": 1e-10,
        "warmups": 3,
        "runs": 9,
        "workloads": results,
        "sipp": empirical,
        "reference_errors": parity,
    }
    for k, v in results.items():
        print(k, v["median_ms"], v["rust_speedup"], v["max_abs_error_vs_numpy"])
    Path("benchmarks/results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
