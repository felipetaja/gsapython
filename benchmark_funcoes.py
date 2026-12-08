"""Run gsapython on every function of funcoes.py and compare the options.

Usage:  python benchmark_funcoes.py   (writes benchmark_funcoes.md)
"""
import time
from multiprocessing import Pool

import numpy as np

import funcoes as fc
from gsapython import gsa

# name: (function, lim_min, lim_max, known minimum f*), domains and minima
# taken from the comments in funcoes.py
FUNCS = {
    "poli (4-D)":  (fc.poli, [-5] * 4, [5] * 4, 0.0),
    "rastrigin":   (fc.rastrigin, [-5.12] * 2, [5.12] * 2, 0.0),
    "auckley":     (fc.auckley, [-5] * 2, [5] * 2, 0.0),
    "sphere":      (fc.sphere, [-5] * 2, [5] * 2, 0.0),
    "rosenbrock":  (fc.rosenbrock, [-5] * 2, [5] * 2, 0.0),
    "beale":       (fc.beale, [-4.5] * 2, [4.5] * 2, 0.0),
    "gp":          (fc.gp, [-2] * 2, [2] * 2, 3.0),
    "booth":       (fc.booth, [-10] * 2, [10] * 2, 0.0),
    "bukin6":      (fc.bukin6, [-15, -3], [-5, 3], 0.0),
    "matyas":      (fc.matyas, [-10] * 2, [10] * 2, 0.0),
    "levi13":      (fc.levi13, [-10] * 2, [10] * 2, 0.0),
    "himmelblau":  (fc.himmelblau, [-5] * 2, [5] * 2, 0.0),
    "thc":         (fc.thc, [-5] * 2, [5] * 2, 0.0),
    "easom":       (fc.easom, [-100] * 2, [100] * 2, -1.0),
    "cit":         (fc.cit, [-10] * 2, [10] * 2, -2.06261),
    "eggholder":   (fc.eggholder, [-512] * 2, [512] * 2, -959.6407),
    "holdertable": (fc.holdertable, [-10] * 2, [10] * 2, -19.2085),
    "mccormick":   (fc.mccormick, [-1.5, -3], [4, 4], -1.9133),
    "schaffer2":   (fc.schaffer2, [-100] * 2, [100] * 2, 0.0),
    "schaffer4":   (fc.schaffer4, [-100] * 2, [100] * 2, 0.292579),
}

BASE = dict(qv=2.6, qa=-5.0, T0=100.0, NStopMax=5000)
CONFIGS = {
    "base": {},
    "scale": dict(scale=True),
    "local": dict(local_search=True),
    "scale+restart+local": dict(scale=True, restart_temp_ratio=2e-5, local_search=True),
}
SEEDS = range(10)
TOL = 1e-4     # success: f_min - f* < TOL * max(1, |f*|)


def job(args):
    name, cfg, seed = args
    f, lo, hi, fstar = FUNCS[name]
    D = len(lo)
    res = gsa(lambda x: f(x), lo, hi, NCycles=2 * D, seed=seed, **BASE, **CONFIGS[cfg])
    return name, cfg, res.f_min, res.X_min, res.nfev


def main():
    tasks = [(n, c, s) for n in FUNCS for c in CONFIGS for s in SEEDS]
    t0 = time.time()
    with Pool() as pool:
        out = pool.map(job, tasks)
    secs = time.time() - t0

    rows = {}
    for name, cfg, fmin, X, nfev in out:
        rows.setdefault((name, cfg), []).append((fmin, X, nfev))

    lines = [
        "# gsapython on funcoes.py",
        "",
        f"Settings: {BASE}, NCycles = 2·D, {len(SEEDS)} seeds per cell, "
        f"{secs:.0f} s in total.",
        f"Each cell: successes out of {len(SEEDS)} (f_min − f* < {TOL:g}·max(1, |f*|)) "
        "and median error f_min − f*.",
        "",
        "| function | f* | " + " | ".join(CONFIGS) + " |",
        "|---|---|" + "---|" * len(CONFIGS),
    ]
    worst = {}
    for name, (f, lo, hi, fstar) in FUNCS.items():
        cells = []
        for cfg in CONFIGS:
            r = rows[(name, cfg)]
            err = np.array([fm - fstar for fm, _, _ in r])
            ok = np.sum(err < TOL * max(1.0, abs(fstar)))
            cells.append(f"{ok}/{len(r)} ({np.median(err):.1e})")
            best = min(r, key=lambda t: t[0])
            if cfg == "scale+restart+local":
                worst[name] = (err.min(), best[1])
        lines.append(f"| {name} | {fstar:g} | " + " | ".join(cells) + " |")

    lines += ["", "Lowest value found with all options, and where:", ""]
    for name, (err, X) in worst.items():
        lines.append(f"- {name}: f_min − f* = {err:.2e} at x = {np.round(X, 4).tolist()}")
    lines += ["", "nfev per run (first seed): " + ", ".join(
        f"{c} {rows[('rastrigin', c)][0][2]}" for c in CONFIGS) + " (rastrigin)."]

    text = "\n".join(lines) + "\n"
    open("benchmark_funcoes.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
