# gsapython — Generalized Simulated Annealing in Python

A small, dependency-light implementation of **Generalized Simulated Annealing (GSA)**
(Tsallis & Stariolo, 1996) for the global minimization of functions of several
variables inside a box `[lim_min, lim_max]`.

GSA generalizes classical (Boltzmann) and fast (Cauchy) simulated annealing through
two parameters:

- `qv` controls the **visiting distribution** (how far new points jump) and the
  cooling schedule. `qv = 2` is Cauchy–Lorentz; larger values give heavier tails
  and longer jumps.
- `qa` controls the **acceptance probability** of uphill moves. `qa = 1` is the
  classical Metropolis/Boltzmann rule; negative values make acceptance stricter.

New points are drawn with the exact D-dimensional Tsallis random number generator
of Schanze (2006).

## Requirements

- Python 3.8 or newer
- NumPy
- SciPy, only for the optional final local search (`local_search=True`)

## Installation

```bash
pip install git+https://github.com/felipetaja/gsapython.git
```

With SciPy, for the optional local search:

```bash
pip install "gsapython[local] @ git+https://github.com/felipetaja/gsapython.git"
```

For development (editable install, changes to the code take effect at once):

```bash
git clone https://github.com/felipetaja/gsapython.git
cd gsapython
pip install -e ".[test]"
```

## Quick start

```python
import numpy as np
from gsapython import gsa

def rastrigin(x):
    return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

res = gsa(rastrigin, [-5.12] * 3, [5.12] * 3,
          qv=2.6, qa=-5.0, T0=100.0,
          NCycles=6, NStopMax=3000, seed=42)

print("x* =", res.X_min)        # close to [0, 0, 0]
print("f(x*) =", res.f_min)     # close to 0
print("evaluations:", res.nfev)
```

The result can also be unpacked as a tuple of five items:

```python
X_min, f_min, trace, counts, f_accepted = gsa(rastrigin, [-5.12] * 3, [5.12] * 3)
```

## Parameters

| Parameter  | Default  | Description |
|------------|----------|-------------|
| `func`     | —        | Objective function. Takes a 1-D NumPy array and returns a number. |
| `lim_min`  | —        | Lower bounds of the variables (sequence of length D). |
| `lim_max`  | —        | Upper bounds of the variables (sequence of length D). |
| `X_0`      | `None`   | Starting point. If `None`, drawn uniformly inside the bounds. |
| `qv`       | `2.0`    | Visiting parameter, must be in (1, 3). |
| `qa`       | `1.0`    | Acceptance parameter, any real value. |
| `T0`       | `100.0`  | Initial temperature. A value of at least twice the largest function value in the domain is recommended. |
| `NCycles`  | `1`      | Steps at constant temperature (Markov chain length). About twice the number of variables is recommended. |
| `NStopMax` | `10000`  | Number of temperature steps (Markov chains). |
| `cvg`      | `None`   | Stop early when the best value found falls below this number. |
| `seed`     | `None`   | Integer seed or `np.random.Generator`, for reproducible runs. `gsa` uses its own generator and does not change the global `np.random` state. |
| `verbose`  | `False`  | Print progress (every 1 %) and a message on convergence. |
| `scale`    | `False`  | Make each variable's jump proportional to its range (`lim_max − lim_min`), as if all variables were scaled to [0, 1]. Useful when the variables have very different scales. |
| `restart_temp_ratio` | `None` | When the temperature falls below `T0 · restart_temp_ratio`, reheat to `T0` and restart from the best point found. Must be in (0, 1), e.g. `2e-5`. |
| `local_search` | `False` | At the end, polish the best point with `scipy.optimize.minimize` (L-BFGS-B, within the bounds). Kept only if it improves the result. Needs SciPy. |
| `local_search_options` | `None` | Extra arguments for `scipy.optimize.minimize`, e.g. `{"method": "Powell"}`. |

Invalid parameters (for example `qv` outside (1, 3), `lim_min >= lim_max` or
`X_0` outside the bounds) raise `ValueError`.

### Choosing the options

- **`scale=True`** matters when the ranges differ by orders of magnitude. In a
  test with ranges from 10⁻⁴ to 10⁴ it found the global minimum in 6 of 6 runs,
  against 3 of 6 without it.
- **`local_search=True`** costs only a few extra evaluations and greatly improves
  the final precision on smooth functions (Rastrigin in 5-D: from about 10⁻⁹ to
  about 10⁻¹⁴).
- **`restart_temp_ratio`** makes the search more robust against getting stuck in
  a local minimum, at the cost of less time spent at low temperature. With
  `qv = 2` the temperature falls slowly (`T/T0 = 1/step`), so restarts happen
  only if `NStopMax` is larger than `1 / restart_temp_ratio`.

## Return value

`gsa` returns a `GSAResult`, a named tuple with five items:

| # | Name | Content |
|---|------|---------|
| 0 | `X_min` | Coordinates of the best point found. |
| 1 | `f_min` | Objective value at `X_min`. |
| 2 | `trace` | List of four arrays, one entry per step (the first is the starting point): step number, temperature, objective value at the visited point, best value found so far. |
| 3 | `counts` | `[downhill moves, accepted uphill moves, rejected uphill moves]`. |
| 4 | `f_accepted` | Objective value of the current (last accepted) point at each step. |

It also has three attributes that are not part of the tuple:

- `nfev`: total number of objective function evaluations;
- `nrestarts`: number of restarts;
- `local_result`: the `scipy.optimize.minimize` result, or `None`.

`trace` covers only the annealing. When the local search improves the result,
`f_min` is lower than the last value of `trace[3]`.

The convergence history can be plotted with, for example:

```python
import matplotlib.pyplot as plt
plt.semilogy(res.trace[0], res.trace[3])
plt.xlabel("step"); plt.ylabel("best value")
plt.show()
```

## How it works

For each temperature step `i = 1 … NStopMax`:

1. The visiting temperature is
   `T(k) = T0 · (2^(qv−1) − 1) / ((1 + k)^(qv−1) − 1)`, where `k = i` unless a
   restart has reset it to 1.
2. A Markov chain of `NCycles` trial points is run at that temperature. If
   `NCycles >= D`, the first D trials change one variable at a time and the
   following ones change all variables together.
3. Points that leave the box wrap around to the other side.
4. Downhill moves are always accepted. Uphill moves are accepted with the
   generalized probability
   `P = [1 + (qa − 1) · ΔE / T_a]^(1 / (1 − qa))`, with `T_a = T(k) / k`.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Repository layout

| Path                       | Content |
|----------------------------|---------|
| `gsapython/_gsa.py`        | Main loop, parameter checks, `GSAResult`. |
| `gsapython/temperature.py` | Cooling schedule. |
| `gsapython/visita.py`      | Tsallis visiting distribution (Schanze, 2006). |
| `gsapython/newcoord.py`    | Trial point generation and boundary wrapping. |
| `gsapython/acceptance.py`  | Generalized acceptance probability. |
| `tests/`                   | Automated tests (pytest). |

Docstrings and comments are in Portuguese.

## Changes in version 2026.12.07

- The same `seed` gives **different results** than older versions, because
  `gsa` now uses its own random generator (`np.random.default_rng`).
- Progress messages are off by default; use `verbose=True`.
- `X_0` outside the bounds and other invalid parameters raise `ValueError`.
- New options: `scale`, `restart_temp_ratio`, `local_search`,
  `local_search_options`.

## References

- Tsallis, C., & Stariolo, D. A. (1996). Generalized simulated annealing.
  *Physica A*, 233(1–2), 395–406.
  https://doi.org/10.1016/S0378-4371(96)00271-3
- Schanze, T. (2006). An exact D-dimensional Tsallis random number generator for
  generalized simulated annealing. *Computer Physics Communications*, 175(11–12),
  708–712. https://doi.org/10.1016/j.cpc.2006.07.012

## Author

Felipe Tajá
