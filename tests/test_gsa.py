import numpy as np
import pytest

import gsapython
from gsapython import gsa, GSAResult
from gsapython.acceptance import acceptance
from gsapython.temperature import temperature
from gsapython.visita import visita


def sphere(x):
    return np.sum(x**2)


def rastrigin(x):
    return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))


# ---------------------------------------------------------------- building blocks

def test_temperature_starts_at_T0_and_decreases():
    for qv in (1.0, 1.5, 2.0, 2.7):
        T = [temperature(50.0, qv, t) for t in range(1, 100)]
        assert T[0] == pytest.approx(50.0)
        assert all(a > b for a, b in zip(T, T[1:]))


def test_acceptance():
    assert acceptance(E_t=2.0, E_0=1.0, T=0.5, qa=1.0) == pytest.approx(np.exp(-2.0))
    # qa -> 1 tends to the Boltzmann rule
    assert acceptance(2.0, 1.0, 0.5, 1.0 + 1e-8) == pytest.approx(np.exp(-2.0), rel=1e-6)
    # negative base gives zero probability
    assert acceptance(E_t=10.0, E_0=0.0, T=1.0, qa=-5.0) == 0.0


def test_visita_qv2_is_cauchy():
    # For qv = 2 the 1-D visiting distribution is Cauchy with scale T,
    # so the median of |z| equals T.
    rng = np.random.default_rng(0)
    T = 3.0
    z = np.array([visita(2.0, T, 1, rng)[0] for _ in range(20000)])
    assert np.median(np.abs(z)) == pytest.approx(T, rel=0.05)


# ---------------------------------------------------------------- gsa

def test_sphere():
    res = gsa(sphere, [-5] * 3, [5] * 3, NCycles=6, NStopMax=2000, seed=1)
    assert res.f_min < 1e-3
    assert np.all(np.abs(res.X_min) < 0.05)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rastrigin_2d(seed):
    res = gsa(rastrigin, [-5.12] * 2, [5.12] * 2, qv=2.6, qa=-5.0,
              NCycles=4, NStopMax=3000, seed=seed)
    assert res.f_min < 1e-2


def test_result_is_named_and_unpackable():
    res = gsa(sphere, [-1, -1], [1, 1], NStopMax=20, seed=0)
    assert isinstance(res, GSAResult)
    X, f, trace, counts, f_acc = res
    assert X is res.X_min and f == res.f_min


def test_trace_sizes_and_counts():
    res = gsa(sphere, [-1, -1], [1, 1], NCycles=3, NStopMax=50, seed=0)
    steps = 3 * 50
    assert all(len(a) == steps + 1 for a in res.trace)
    assert len(res.f_accepted) == steps + 1
    assert sum(res.counts) == steps
    # best value never increases
    assert np.all(np.diff(res.trace[3]) <= 0)
    assert res.trace[3][-1] == res.f_min


def test_same_seed_same_result():
    a = gsa(rastrigin, [-5] * 3, [5] * 3, NCycles=6, NStopMax=200, seed=42)
    b = gsa(rastrigin, [-5] * 3, [5] * 3, NCycles=6, NStopMax=200, seed=42)
    c = gsa(rastrigin, [-5] * 3, [5] * 3, NCycles=6, NStopMax=200, seed=43)
    assert np.array_equal(a.X_min, b.X_min)
    assert np.array_equal(a.trace[2], b.trace[2])
    assert not np.array_equal(a.trace[2], c.trace[2])


def test_global_random_state_untouched():
    np.random.seed(123)
    expected = np.random.random(3)
    np.random.seed(123)
    gsa(sphere, [-1, -1], [1, 1], NStopMax=50, seed=7)
    assert np.array_equal(np.random.random(3), expected)


def test_seed_accepts_generator():
    a = gsa(sphere, [-1, -1], [1, 1], NStopMax=50, seed=np.random.default_rng(9))
    b = gsa(sphere, [-1, -1], [1, 1], NStopMax=50, seed=9)
    assert np.array_equal(a.trace[2], b.trace[2])


def test_points_stay_inside_bounds():
    lo, hi = np.array([-1.0, 10.0, -300.0]), np.array([0.5, 10.1, 200.0])
    seen = []

    def f(x):
        seen.append(x.copy())
        return sphere(x)

    gsa(f, lo, hi, NCycles=6, NStopMax=300, seed=5)
    seen = np.array(seen)
    assert np.all(seen >= lo) and np.all(seen <= hi)


def test_python_float_function_and_int_inputs():
    res = gsa(lambda x: float(x @ x), [-2, -2], [2, 2], X_0=[1, 0],
              NCycles=4, NStopMax=300, seed=0)
    assert res.X_min.dtype == float
    assert res.f_min < 1e-2


def test_cvg_stops_early():
    res = gsa(sphere, [-1, -1], [1, 1], NCycles=2, NStopMax=10000, cvg=0.1, seed=0)
    assert res.f_min < 0.1
    assert len(res.trace[0]) < 2 * 10000 + 1


def test_verbose(capsys):
    gsa(sphere, [-1, -1], [1, 1], NStopMax=1000, seed=0)
    assert capsys.readouterr().out == ""
    gsa(sphere, [-1, -1], [1, 1], NStopMax=1000, seed=0, verbose=True)
    assert capsys.readouterr().out.count("\n") == 101  # 0 % ... 100 %


@pytest.mark.parametrize("kw", [
    dict(qv=1.0), dict(qv=3.0), dict(lim_max=[1, -2]), dict(lim_min=[-1]),
    dict(lim_max=[1, np.inf]), dict(X_0=[5, 0]), dict(X_0=[0]),
    dict(T0=0), dict(NCycles=0), dict(NCycles=1.5), dict(NStopMax=0),
])
def test_invalid_parameters(kw):
    args = dict(lim_min=[-1, -1], lim_max=[1, 1])
    args.update(kw)
    with pytest.raises(ValueError):
        gsa(sphere, **args)


def test_version():
    assert isinstance(gsapython.__version__, str)


# ---------------------------------------------------------------- scale

def test_scale_on_unit_box_changes_nothing():
    a = gsa(rastrigin, [0, 0], [1, 1], NCycles=4, NStopMax=200, seed=3)
    b = gsa(rastrigin, [0, 0], [1, 1], NCycles=4, NStopMax=200, seed=3, scale=True)
    assert np.array_equal(a.trace[2], b.trace[2])


def test_scale_helps_mixed_scales():
    w = np.array([1e-4, 1.0, 1e2, 1e4])
    c = np.array([0.3, 0.7, 0.2, 0.9])

    def f(x):  # Rastrigin in normalized units, minimum 0 at x = c * w
        return rastrigin((x / w - c) * 10)

    for seed in (0, 1, 2):
        res = gsa(f, 0 * w, w, qv=2.6, qa=-5.0, NCycles=8, NStopMax=3000,
                  seed=seed, scale=True)
        assert res.f_min < 1e-3
        assert np.allclose(res.X_min / w, c, atol=1e-3)


# ---------------------------------------------------------------- restarts and local search

def test_extra_attributes():
    res = gsa(sphere, [-1, -1], [1, 1], NCycles=2, NStopMax=100, seed=0)
    assert res.nfev == 2 * 100 + 1
    assert res.nrestarts == 0
    assert res.local_result is None


def test_restarts_happen_and_keep_best():
    T0, qv, ratio = 100.0, 2.6, 1e-3
    res = gsa(rastrigin, [-5.12] * 2, [5.12] * 2, qv=qv, qa=-5.0, T0=T0,
              NCycles=4, NStopMax=2000, seed=0, restart_temp_ratio=ratio)
    assert res.nrestarts > 0
    temps = res.trace[1][1:]
    assert temps.min() >= T0 * ratio      # temperature never goes below the limit
    assert np.sum(temps == T0) == 4 * (res.nrestarts + 1)
    assert np.all(np.diff(res.trace[3]) <= 0)   # best value never gets worse


def test_local_search_improves_precision():
    kw = dict(qv=2.6, qa=-5.0, NCycles=4, NStopMax=500, seed=1)
    plain = gsa(rastrigin, [-5.12] * 2, [5.12] * 2, **kw)
    polished = gsa(rastrigin, [-5.12] * 2, [5.12] * 2, local_search=True, **kw)
    assert polished.local_result is not None
    assert polished.f_min <= plain.f_min
    assert polished.f_min < 1e-10
    assert polished.nfev > plain.nfev


def test_local_search_respects_bounds():
    # unconstrained minimum at (3, 3) is outside the box
    res = gsa(lambda x: np.sum((x - 3.0)**2), [-1, -1], [1, 1],
              NCycles=2, NStopMax=200, seed=0, local_search=True)
    assert np.allclose(res.X_min, [1, 1], atol=1e-6)


def test_local_search_options():
    res = gsa(sphere, [-1, -1], [1, 1], NStopMax=100, seed=0, local_search=True,
              local_search_options={"method": "Powell"})
    assert res.local_result is not None and res.f_min < 1e-8


@pytest.mark.parametrize("kw", [
    dict(restart_temp_ratio=0), dict(restart_temp_ratio=1.0),
    dict(local_search_options=["L-BFGS-B"]),
])
def test_invalid_new_parameters(kw):
    with pytest.raises(ValueError):
        gsa(sphere, [-1, -1], [1, 1], **kw)
