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

- Python 3
- NumPy

## Installation

Clone the repository into the folder that holds your scripts, so that it can be
imported as the package `gsapython`:

```bash
git clone https://github.com/felipetaja/gsapython.git
```

```
your_project/
├── gsapython/        ← this repository
└── your_script.py    ← from gsapython import gsa
```

## Quick start

```python
import numpy as np
from gsapython import gsa

def rastrigin(x):
    return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

lim_min = [-5.12, -5.12, -5.12]
lim_max = [5.12, 5.12, 5.12]

X_min, f_min, trace, counts, f_accepted = gsa(
    rastrigin, lim_min, lim_max,
    qv=2.6, qa=-5.0, T0=100.0,
    NCycles=6, NStopMax=3000, seed=42,
)

print("x* =", X_min)        # close to [0, 0, 0]
print("f(x*) =", f_min)     # close to 0
print("downhill / uphill accepted / rejected:", counts)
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
| `seed`     | `None`   | Random seed, for reproducible runs. |
| `verbose`  | `False`  | Print progress (every 1 %) and a message on convergence. |

Invalid parameters (for example `qv` outside (1, 3), `lim_min >= lim_max` or
`X_0` outside the bounds) raise `ValueError`.

## Return values

`gsa` returns a tuple of five items:

1. `X_min` — coordinates of the best point found.
2. `f_min` — objective value at `X_min`.
3. `trace` — list of four arrays, one entry per step (the first is the starting
   point): step number, temperature, objective value at the visited point, and
   best value found so far.
4. `counts` — `[downhill moves, accepted uphill moves, rejected uphill moves]`.
5. `f_accepted` — objective value of the current (last accepted) point at each step.

The convergence history can be plotted with, for example:

```python
import matplotlib.pyplot as plt
plt.semilogy(trace[0], trace[3])
plt.xlabel("step"); plt.ylabel("best value")
plt.show()
```

## How it works

For each temperature step `i = 1 … NStopMax`:

1. The visiting temperature is
   `T(i) = T0 · (2^(qv−1) − 1) / ((1 + i)^(qv−1) − 1)`.
2. A Markov chain of `NCycles` trial points is run at that temperature. If
   `NCycles >= D`, the first D trials change one variable at a time and the
   following ones change all variables together.
3. Points that leave the box wrap around to the other side.
4. Downhill moves are always accepted. Uphill moves are accepted with the
   generalized probability
   `P = [1 + (qa − 1) · ΔE / T_a]^(1 / (1 − qa))`, with `T_a = T(i) / i`.

## Module layout

| File             | Content |
|------------------|---------|
| `_gsa.py`        | Main loop, parameter checks. |
| `temperature.py` | Cooling schedule. |
| `visita.py`      | Tsallis visiting distribution (Schanze, 2006). |
| `newcoord.py`    | Trial point generation and boundary wrapping. |
| `acceptance.py`  | Generalized acceptance probability. |

Docstrings and comments are in Portuguese.

## References

- Tsallis, C., & Stariolo, D. A. (1996). Generalized simulated annealing.
  *Physica A*, 233(1–2), 395–406.
  https://doi.org/10.1016/S0378-4371(96)00271-3
- Schanze, T. (2006). An exact D-dimensional Tsallis random number generator for
  generalized simulated annealing. *Computer Physics Communications*, 175(11–12),
  708–712. https://doi.org/10.1016/j.cpc.2006.07.012

## Author

Felipe Tajá
