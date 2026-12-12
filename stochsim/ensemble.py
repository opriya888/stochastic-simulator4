"""Gridding of irregular trajectories and ensemble statistics."""
import contextlib
import contextvars

import numpy as np

from .gillespie import gillespie, make_rng

# Progress reporting. The hook lives in a ContextVar, so on a shared server (e.g.
# Streamlit Cloud) each user session only ever updates its own progress bar.
_progress = contextvars.ContextVar("stochsim_progress", default=None)


@contextlib.contextmanager
def progress_hook(fn):
    """Inside this block every finished simulation run calls fn(1)."""
    token = _progress.set(fn)
    try:
        yield
    finally:
        _progress.reset(token)


def tick(n=1):
    fn = _progress.get()
    if fn is not None:
        fn(n)


def make_grid(t_end, dt):
    if dt <= 0:
        raise ValueError("dt must be positive")
    m = int(np.floor(t_end / dt + 1e-9))
    return np.arange(m + 1) * dt


def to_grid(times, states, grid):
    """Step-function sampling: value at the last firing at or before each grid time."""
    idx = np.searchsorted(times, grid, side="right") - 1
    idx = np.clip(idx, 0, len(times) - 1)
    return states[idx]          # shape (M+1, S)


def run_ensemble(model, t_end, dt, n_runs, seed=None, keep_runs=False):
    """Run n_runs simulations. Each run gets its own seed derived from `seed`.

    Returns dict with grid, mean, sd (each (M+1, S)), and optionally runs
    (n_runs, M+1, S).
    """
    grid = make_grid(t_end, dt)
    seeds = np.random.SeedSequence(seed).spawn(n_runs)
    data = np.empty((n_runs, len(grid), len(model.species)))
    for i, ss in enumerate(seeds):
        t, x = gillespie(model, t_end, np.random.default_rng(ss))
        data[i] = to_grid(t, x, grid)
        tick()
    sd = data.std(axis=0, ddof=1) if n_runs > 1 else np.zeros(data.shape[1:])
    out = {"grid": grid, "mean": data.mean(axis=0), "sd": sd, "n": n_runs}
    if keep_runs:
        out["runs"] = data
    return out
