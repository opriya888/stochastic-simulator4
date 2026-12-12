"""Validation tests V1-V5 (usable from the app, from pytest, or the command line).

Every test takes the user's own settings (seed, number of runs, end time, grid
spacing and, where it makes sense, the model) so the Validation tab follows
whatever was chosen on the Simulate screen. All figures are small on purpose
(about 6 x 3.5 inches) so a result and its figure fit on one screen.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .parser import parse_model
from .gillespie import gillespie
from .ensemble import run_ensemble, make_grid, to_grid, tick
from .antimony import to_antimony

V1_MODEL = """\
-> A; k1
A -> ; k2
A = 0
k1 = 10
k2 = 0.1
"""

V2_MODEL = """\
J1: A + B -> C; k1
J2: C -> A + B; k2
J3: 2 A -> D; k3
J4: -> A; k4
J5: D -> ; k5
$X -> A; k6
A = 100
B = 50
C = 0
D = 0
X = 10
k1 = 0.001
k2 = 0.1
k3 = 0.0005
k4 = 2
k5 = 0.05
k6 = 0.2
"""

SAVED_TELLURIUM = os.path.join(os.path.dirname(__file__), "..", "data", "tellurium_v2.json")
SAVED_SETTINGS = {"n_runs": 500, "t_end": 50.0, "dt": 1.0}     # what the saved file holds

RC = {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
      "figure.dpi": 110}


def _same_model(a, b):
    norm = lambda t: [ln.split("#")[0].strip() for ln in t.splitlines() if ln.split("#")[0].strip()]
    return norm(a) == norm(b)


def _z_scores(mean1, sd1, n1, mean2, sd2, n2):
    """z for the difference of means and of SDs, at every grid point after t = 0."""
    sl = slice(1, None)
    se = np.sqrt(sd1[sl] ** 2 / n1 + sd2[sl] ** 2 / n2)
    sse = np.sqrt(sd1[sl] ** 2 / (2 * (n1 - 1)) + sd2[sl] ** 2 / (2 * (n2 - 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (mean1[sl] - mean2[sl]) / se, 0.0)
        zs = np.where(sse > 0, (sd1[sl] - sd2[sl]) / sse, 0.0)
    return z, zs


# =====================================================================
# V1  steady-state spread
# =====================================================================
def run_v1(n_runs=1000, t_end=100.0, seed=1):
    """Poisson steady state: variance/mean of the final A should be ~1."""
    m = parse_model(V1_MODEL)
    seeds = np.random.SeedSequence(seed).spawn(n_runs)
    finals = np.empty(n_runs)
    for i, ss in enumerate(seeds):
        t, x = gillespie(m, t_end, np.random.default_rng(ss))
        finals[i] = x[-1, 0]
        tick()
    mean, var = finals.mean(), finals.var(ddof=1)
    ratio = var / mean
    # sampling error of var/mean for Poisson data with n runs is about sqrt(2/(n-1))
    tol = max(0.10, 3 * np.sqrt(2.0 / (n_runs - 1)))
    passed = abs(ratio - 1) < tol and abs(mean - 100) < 3 * np.sqrt(100 / n_runs) + 1
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(5.8, 3.3))
        ax.hist(finals, bins=np.arange(finals.min() - 0.5, finals.max() + 1.5, 1),
                density=True, alpha=0.7, label="simulation")
        xs = np.arange(int(finals.min()), int(finals.max()) + 1)
        pois = [math.exp(-100 + k * math.log(100) - math.lgamma(k + 1)) for k in xs]
        ax.plot(xs, pois, "r-", lw=1.5, label="Poisson(100)")
        ax.set_xlabel("final A")
        ax.set_ylabel("density")
        ax.set_title(f"V1: mean = {mean:.1f}, variance/mean = {ratio:.3f}")
        ax.legend()
        fig.tight_layout()
    return {"passed": bool(passed), "mean": mean, "var": var, "ratio": ratio,
            "tolerance": tol, "fig": fig,
            "settings": {"runs": n_runs, "end time": t_end, "seed": seed, "model": "birth-death"},
            "message": f"mean {mean:.2f}, variance {var:.2f}, variance/mean {ratio:.3f} "
                       f"(expected 1 +/- {tol:.2f})"}


# =====================================================================
# V2  agreement with Tellurium
# =====================================================================
def tellurium_ensemble(model, t_end, dt, n_runs, seed=1000):
    """Run the exported Antimony in Tellurium. Returns (grid, mean, sd) or raises."""
    import tellurium as te
    r = te.loada(to_antimony(model))
    grid = make_grid(t_end, dt)
    species = model.species
    data = np.empty((n_runs, len(grid), len(species)))
    for i in range(n_runs):
        r.reset()
        r.setSeed(seed + i)
        res = r.gillespie(0, t_end, points=None, selections=["time"] + species)
        data[i] = to_grid(res[:, 0], res[:, 1:], grid)
        tick()
    return grid, data.mean(axis=0), data.std(axis=0, ddof=1)


def run_v2(model_text=None, n_runs=500, t_end=50.0, dt=1.0, seed=7, use_saved=None):
    """Compare our ensemble with Tellurium's (live if installed, else saved results).

    model_text=None means the Section 2 example. Saved Tellurium results exist only
    for the example at N = 500, T = 50, dt = 1, so a different model needs Tellurium.
    """
    is_example = model_text is None or _same_model(model_text, V2_MODEL)
    text = V2_MODEL if model_text is None else model_text
    m = parse_model(text)
    if len(m.reactions) < 3:
        return {"passed": None, "fig": None, "settings": {},
                "message": "V2 needs a model with at least three reactions."}
    if any(e.kind == "time" for e in m.events):
        return {"passed": None, "fig": None, "settings": {},
                "message": "Tellurium's Gillespie does not apply time-triggered events precisely, "
                           "so V2 cannot be used on this model. V4 and V5 test events instead."}

    tel, source = None, "live Tellurium"
    if use_saved is not True:
        try:
            g, mean, sd = tellurium_ensemble(m, t_end, dt, n_runs)
            tel = {"grid": g, "mean": mean, "sd": sd, "n": n_runs}
        except Exception:
            tel = None
    if tel is None:
        if not is_example or not os.path.exists(SAVED_TELLURIUM):
            return {"passed": None, "fig": None, "settings": {},
                    "message": "Tellurium is not installed, and saved Tellurium results exist only "
                               "for the Section 2 example model. Install it with "
                               "`pip install tellurium` to test your own model."}
        d = json.load(open(SAVED_TELLURIUM))
        tel = {"grid": np.array(d["grid"]), "mean": np.array(d["mean"]),
               "sd": np.array(d["sd"]), "n": d["n"]}
        source = "saved Tellurium results"
        n_runs, t_end, dt = SAVED_SETTINGS["n_runs"], SAVED_SETTINGS["t_end"], SAVED_SETTINGS["dt"]

    ours = run_ensemble(m, t_end, dt, n_runs, seed=seed)
    z, zs = _z_scores(ours["mean"], ours["sd"], ours["n"], tel["mean"], tel["sd"], tel["n"])
    frac_mean = float(np.mean(np.abs(z) < 3))
    frac_sd = float(np.mean(np.abs(zs) < 3))
    passed = frac_mean > 0.95 and frac_sd > 0.95

    show = [s for s in m.species if s not in m.boundary]
    ns = len(show)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, ns, figsize=(min(1.9 * ns + 0.4, 8.6), 3.6), sharex=True,
                                 squeeze=False)
        for c, s in enumerate(show):
            i = m.index[s]
            axes[0, c].plot(ours["grid"], ours["mean"][:, i], lw=1.4, label="ours")
            axes[0, c].plot(tel["grid"], tel["mean"][:, i], "--", lw=1.2, label="Tellurium")
            axes[0, c].set_title(f"{s} mean")
            axes[1, c].plot(ours["grid"], ours["sd"][:, i], lw=1.4)
            axes[1, c].plot(tel["grid"], tel["sd"][:, i], "--", lw=1.2)
            axes[1, c].set_title(f"{s} SD")
            axes[1, c].set_xlabel("time")
        axes[0, 0].legend()
        fig.tight_layout()
    return {"passed": bool(passed), "fig": fig, "source": source,
            "frac_mean_within_3se": frac_mean, "frac_sd_within_3se": frac_sd,
            "max_abs_z_mean": float(np.max(np.abs(z))),
            "settings": {"runs": n_runs, "end time": t_end, "dt": dt, "seed": seed,
                         "model": "example" if is_example else "your model",
                         "reference": source},
            "message": f"[{source}] {frac_mean:.0%} of mean points and {frac_sd:.0%} of SD points "
                       f"within 3 standard errors (largest mean deviation {np.max(np.abs(z)):.1f} SE)"}


# =====================================================================
# V3  seed test
# =====================================================================
def run_v3(seed=42, model_text=None, t_end=20.0):
    """Same seed -> identical output; different seeds -> different output."""
    m = parse_model(V2_MODEL if model_text is None else model_text)
    t1, x1 = gillespie(m, t_end, np.random.default_rng(seed))
    t2, x2 = gillespie(m, t_end, np.random.default_rng(seed))
    t3, x3 = gillespie(m, t_end, np.random.default_rng(seed + 1))
    same = len(t1) == len(t2) and np.array_equal(t1, t2) and np.array_equal(x1, x2)
    diff = not (len(t1) == len(t3) and np.array_equal(t1, t3) and np.array_equal(x1, x3))
    e1 = run_ensemble(m, t_end, 1.0, 20, seed=seed)
    e2 = run_ensemble(m, t_end, 1.0, 20, seed=seed)
    ens_same = np.array_equal(e1["mean"], e2["mean"]) and np.array_equal(e1["sd"], e2["sd"])
    passed = same and diff and ens_same

    show = [s for s in m.species if s not in m.boundary][:2]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
        for ax, (t, x, lab) in zip(axes, [(t1, x1, f"seed {seed}, run 1"),
                                          (t3, x3, f"seed {seed + 1}")]):
            for s in show:
                ax.step(t, x[:, m.index[s]], where="post", lw=1.1, label=s)
            ax.set_title(lab)
            ax.set_xlabel("time")
        # second run with the same seed, drawn dashed on top of the first panel
        for s in show:
            axes[0].step(t2, x2[:, m.index[s]], where="post", lw=1.0, ls="--", color="k", alpha=.6)
        axes[0].set_ylabel("molecule count")
        axes[0].legend()
        fig.tight_layout()
    return {"passed": bool(passed), "same_seed_identical": same,
            "different_seed_differs": diff, "ensemble_same_seed_identical": ens_same, "fig": fig,
            "settings": {"seed": seed, "end time": t_end,
                         "model": "example" if model_text is None else "your model"},
            "message": f"same seed identical: {same}; different seed differs: {diff}; "
                       f"ensemble repeatable: {ens_same}"}


# =====================================================================
# V4  null event (graduate extension)
# =====================================================================
def null_event_lines(model, t_end):
    """One do-nothing event (k = k) at every whole time unit before t_end."""
    k = next(iter(model.constants))
    n = int(math.ceil(t_end)) - 1
    return "".join(f"at time > {i}: {k} = {k}\n" for i in range(1, n + 1))


def run_v4(model_text=None, n_runs=500, t_end=50.0, dt=1.0, seed=1):
    """A fixed-time event every 1.0 time units that changes nothing must not change
    the ensemble mean or SD. Compares with-events and without-events ensembles."""
    text = V1_MODEL if model_text is None else model_text
    base = parse_model(text)
    with_ev = parse_model(text.rstrip("\n") + "\n" + null_event_lines(base, t_end))
    n_ev = int(math.ceil(t_end)) - 1
    a = run_ensemble(base, t_end, dt, n_runs, seed=seed)
    b = run_ensemble(with_ev, t_end, dt, n_runs, seed=seed + 1_000_003)   # independent runs
    z, zs = _z_scores(a["mean"], a["sd"], n_runs, b["mean"], b["sd"], n_runs)
    frac_mean = float(np.mean(np.abs(z) < 3))
    frac_sd = float(np.mean(np.abs(zs) < 3))
    passed = frac_mean > 0.95 and frac_sd > 0.95

    show = [s for s in base.species if s not in base.boundary][:3]
    with plt.rc_context(RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1))
        for s in show:
            i = base.index[s]
            l, = ax1.plot(a["grid"], a["mean"][:, i], lw=1.5, label=f"{s}, no events")
            ax1.plot(b["grid"], b["mean"][:, i], "--", lw=1.2, color="k", alpha=.75)
            ax2.plot(a["grid"], a["sd"][:, i], lw=1.5, color=l.get_color())
            ax2.plot(b["grid"], b["sd"][:, i], "--", lw=1.2, color="k", alpha=.75)
        ax1.plot([], [], "k--", lw=1.2, label="with null events")
        ax1.set_title("mean")
        ax2.set_title("SD")
        for ax in (ax1, ax2):
            ax.set_xlabel("time")
        ax1.legend()
        fig.tight_layout()
    return {"passed": bool(passed), "fig": fig, "frac_mean_within_3se": frac_mean,
            "frac_sd_within_3se": frac_sd, "max_abs_z_mean": float(np.max(np.abs(z))),
            "settings": {"runs": n_runs, "end time": t_end, "dt": dt, "seed": seed,
                         "null events": n_ev,
                         "model": "birth-death" if model_text is None else "your model"},
            "message": f"{n_ev} null events: {frac_mean:.0%} of mean points and {frac_sd:.0%} of "
                       f"SD points within 3 standard errors of the no-event ensemble "
                       f"(largest mean deviation {np.max(np.abs(z)):.1f} SE)"}


# =====================================================================
# V5  event correctness (graduate extension)
# =====================================================================
def _ode_restart(k1, k2, grid, t_event):
    """Mean of the birth-death model: dA/dt = k1 - k2 A, A(0) = 0, reset to 0 at t_event.
    Integrated with fourth-order Runge-Kutta on a fine step, sampled at the grid."""
    f = lambda a: k1 - k2 * a
    h = 0.005
    out = np.empty(len(grid))
    a, t = 0.0, 0.0
    reset = False
    for n, g in enumerate(grid):
        while t < g - 1e-12:
            if not reset and t >= t_event - 1e-12:
                a, reset = 0.0, True
            step = min(h, g - t)
            if not reset and t < t_event < t + step - 1e-12:
                step = t_event - t
            c1 = f(a); c2 = f(a + step * c1 / 2); c3 = f(a + step * c2 / 2); c4 = f(a + step * c3)
            a += step * (c1 + 2 * c2 + 2 * c3 + c4) / 6
            t += step
        if not reset and g >= t_event - 1e-12:
            a, reset = 0.0, True
        out[n] = a
    return out


def run_v5(n_runs=500, t_end=50.0, seed=1, t_event=20.0):
    """Model V1 with 'at time > 20: A = 0': the ensemble mean after the event must
    follow the ODE restarted from zero."""
    t_end = max(t_end, t_event + 20.0)
    m = parse_model(V1_MODEL + f"at time > {t_event:g}: A = 0\n")
    res = run_ensemble(m, t_end, 1.0, n_runs, seed=seed, keep_runs=True)
    grid = res["grid"]
    ode = _ode_restart(10.0, 0.1, grid, t_event)
    se = res["sd"][:, 0] / math.sqrt(n_runs)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (res["mean"][:, 0] - ode) / se, 0.0)
    z = z[1:]
    frac = float(np.mean(np.abs(z) < 3))
    j = int(round(t_event / 1.0))
    all_zero = bool(np.all(res["runs"][:, j, 0] == 0))
    passed = frac > 0.95 and all_zero

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(5.8, 3.3))
        mu, sd = res["mean"][:, 0], res["sd"][:, 0]
        ax.fill_between(grid, mu - sd, mu + sd, alpha=0.25, step="post", label="mean ± 1 SD")
        ax.step(grid, mu, where="post", lw=1.4, label="simulation mean")
        ax.plot(grid, ode, "r--", lw=1.4, label="ODE restarted from 0")
        ax.axvline(t_event, color="gray", lw=0.8, ls=":")
        ax.set_xlabel("time")
        ax.set_ylabel("A")
        ax.set_title(f"V5: A reset to 0 at t = {t_event:g}")
        ax.legend(loc="lower right")
        fig.tight_layout()
    return {"passed": bool(passed), "fig": fig, "frac_within_3se": frac,
            "all_runs_zero_at_event": all_zero, "max_abs_z": float(np.max(np.abs(z))),
            "settings": {"runs": n_runs, "end time": t_end, "seed": seed, "dt": 1.0,
                         "model": "birth-death + event"},
            "message": f"A = 0 in every run at t = {t_event:g}: {all_zero}; {frac:.0%} of mean "
                       f"points within 3 standard errors of the restarted ODE "
                       f"(largest deviation {np.max(np.abs(z)):.1f} SE)"}


if __name__ == "__main__":
    for name, fn in [("V1", run_v1), ("V2", run_v2), ("V3", run_v3), ("V4", run_v4), ("V5", run_v5)]:
        r = fn()
        print(name, "PASS" if r["passed"] else "FAIL", "-", r["message"])
