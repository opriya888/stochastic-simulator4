"""Streamlit interface for the stochastic simulation platform.

Screen 1 ("Model & Simulate") puts everything on one page, in three columns:
    controls | model editor | plot
Screen 2 ("Validation") runs V1-V5 using the same model, seed, runs, end time and
grid spacing as screen 1.

Results are stored in st.session_state, so changing which species are plotted or
turning the individual-run overlay on and off never re-runs a simulation.
"""
import contextlib
import importlib.util
import inspect
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stochsim import parse_model, ModelError, gillespie, run_ensemble, to_antimony
from stochsim.ensemble import progress_hook
from stochsim import validation as V

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = open(os.path.join(HERE, "example_model.txt")).read()
MAX_STORED = 5_000_000          # max numbers kept for the "individual runs" overlay

# newer Streamlit versions replace use_container_width with width=
_NEW_API = "width" in inspect.signature(st.button).parameters
STRETCH = {"width": "stretch"} if _NEW_API else {"use_container_width": True}
NATURAL = {"width": "content"} if _NEW_API else {"use_container_width": False}

PALETTE = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
           "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]
HOVER = "%{fullData.name}<br>time = %{x:.4g}<br>value = %{y:.4g}<extra></extra>"
PLOT_CONFIG = {"displaylogo": False,
               "toImageButtonOptions": {"format": "jpeg", "filename": "stochsim_plot", "scale": 2}}
MAX_CLICKABLE = 20000           # single runs with more points than this are hover-only


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def make_ticker(bar, lo, hi, total, text):
    """Return a hook that moves `bar` from lo to hi as `total` runs finish."""
    state = {"n": 0, "last": -1.0}

    def hook(k=1):
        state["n"] += k
        f = min(state["n"] / max(total, 1), 1.0)
        if f - state["last"] >= 0.01 or f >= 1.0:       # don't redraw on every run
            state["last"] = f
            bar.progress(lo + (hi - lo) * f, text=f"{text} {int(f * 100)}%")
    return hook


def fig_to_jpeg(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="jpeg", dpi=200, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


st.set_page_config(page_title="Stochastic Simulator", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 3.2rem; padding-bottom: 1rem;}
  h1 {font-size: 1.5rem !important; padding: 0 0 .2rem 0 !important;}
  textarea {font-family: ui-monospace, Menlo, Consolas, monospace !important; font-size: 0.85rem !important;}
</style>""", unsafe_allow_html=True)
st.title("Stochastic Simulation Platform")

ss = st.session_state
ss.setdefault("model_text", EXAMPLE)
ss.setdefault("result", None)
ss.setdefault("val", {})
ss.setdefault("set_mode", "Single run")
ss.setdefault("set_t_end", 50.0)
ss.setdefault("set_seed", 1)
ss.setdefault("set_n", 200)
ss.setdefault("set_dt", 1.0)

tab_sim, tab_val = st.tabs(["Model & Simulate", "Validation"])


def parse_current():
    try:
        return parse_model(ss["model_text"]), None
    except ModelError as e:
        return None, str(e)


model, error = parse_current()


# =====================================================================
# MODEL & SIMULATE  (one screen)
# =====================================================================
with tab_sim:
    c_ctrl, c_model, c_plot = st.columns([1.05, 1.9, 2.9], gap="medium")

    # ---------------- left: controls ----------------
    with c_ctrl:
        st.markdown("**Simulation**")
        st.radio("What to run", ["Single run", "Ensemble"], key="set_mode", horizontal=True,
                 help="A single run is one random trajectory. An ensemble runs the model N times "
                      "and shows the mean ± standard deviation.")
        a, b = st.columns(2)
        a.number_input("End time", min_value=0.001, step=10.0, key="set_t_end")
        b.number_input("Random seed", min_value=0, step=1, key="set_seed",
                       help="The same seed always gives the same result.")
        ens = ss["set_mode"] == "Ensemble"
        a, b = st.columns(2)
        a.number_input("Runs (N)", min_value=2, max_value=20000, step=50, key="set_n", disabled=not ens)
        b.number_input("Grid dt", min_value=0.0001, step=0.5, key="set_dt", disabled=not ens,
                       help="Time step used to put every run on a common grid.")
        run_clicked = st.button("▶ Run simulation", type="primary", **STRETCH,
                                disabled=model is None)
        progress_slot = st.empty()              # the progress bar appears here

        st.markdown("**Plot** (updates instantly)")
        if model:
            show_default = [s for s in model.species if s not in model.boundary][:4] or model.species[:4]
            chosen = st.multiselect("Species", model.species, default=show_default,
                                    key="chosen_" + "_".join(model.species))
        else:
            chosen = []
        res_now = ss["result"]
        show_runs, n_show = False, 0
        if res_now and res_now["mode"] == "Ensemble":
            if res_now["has_runs"]:
                show_runs = st.checkbox("Overlay individual runs")
                if show_runs:
                    n_show = st.slider("How many", 1, res_now["n"], min(20, res_now["n"]))
            else:
                st.caption("Individual runs are not stored for this size. Use a smaller N or larger dt.")

    # ---------------- middle: model editor ----------------
    with c_model:
        st.markdown("**Model**")
        up = st.file_uploader("Load a model file", type=["txt", "ant"], label_visibility="collapsed")
        if up is not None and ss.get("loaded_file") != up.file_id:
            ss["loaded_file"] = up.file_id
            ss["model_text"] = up.getvalue().decode("utf-8")
            st.rerun()
        st.text_area("Model text", key="model_text", height=340, label_visibility="collapsed",
                     help="One statement per line. Lines starting with # are comments.")
        model, error = parse_current()          # re-parse after any edit
        if error:
            st.error(error)
        else:
            nev = len(model.events)
            st.success(f"Model OK: {len(model.species)} species, {len(model.reactions)} reactions"
                       + (f", {nev} event{'s' if nev != 1 else ''}" if nev else ""))
        b1, b2 = st.columns(2)
        if b1.button("Reset to example", **STRETCH):
            ss["model_text"] = EXAMPLE
            st.rerun()
        with st.expander("Export (Antimony and SBML)"):
            if model is None:
                st.caption("Fix the model first.")
            else:
                ant = to_antimony(model)
                st.code(ant, language=None)
                st.download_button("Download Antimony (.ant)", ant, "model.ant")
                try:
                    from stochsim.sbml import to_sbml, validate_sbml
                    sbml = to_sbml(model)
                    n_err, n_warn, _ = validate_sbml(sbml)
                    st.download_button("Download SBML Level 3 (.xml)", sbml, "model.xml")
                    st.caption(f"libsbml validator: {n_err} errors, {n_warn} warnings.")
                except ImportError:
                    st.caption("SBML export needs `pip install python-libsbml`.")

    # ---------------- run ----------------
    def settings_key():
        return (ss["model_text"], ss["set_mode"], float(ss["set_t_end"]), int(ss["set_seed"]),
                int(ss["set_n"]), float(ss["set_dt"]))

    def do_run():
        t_end, seed = float(ss["set_t_end"]), int(ss["set_seed"])
        base = {"mode": ss["set_mode"], "t_end": t_end, "seed": seed,
                "species": list(model.species), "key": settings_key()}
        if ss["set_mode"] == "Single run":
            with progress_slot.container():
                with st.spinner("Running simulation..."):   # one trajectory: no meaningful % to show
                    times, states = gillespie(model, t_end, np.random.default_rng(seed))
            ss["result"] = {**base, "times": times, "states": states}
        else:
            n, dt = int(ss["set_n"]), float(ss["set_dt"])
            keep = n * (int(t_end / dt) + 1) * len(model.species) <= MAX_STORED
            text = f"Running {n} simulations"
            bar = progress_slot.progress(0.0, text=f"{text} 0%")
            with progress_hook(make_ticker(bar, 0.0, 1.0, n, text)):
                res = run_ensemble(model, t_end, dt, n, seed=seed, keep_runs=keep)
            bar.progress(1.0, text="Done")
            ss["result"] = {**base, "n": n, "dt": dt, "res": res, "has_runs": keep}

    if model is not None and (run_clicked or ss["result"] is None):
        do_run()
        st.rerun()
    result = ss["result"]

    # ---------------- right: plot ----------------
    with c_plot:
        if result is None:
            st.info("Fix the model, then click **Run simulation**.")
        else:
            if result["key"] != settings_key():
                st.warning("The model or settings have changed since this result was computed. "
                           "Click **Run simulation** to update it.")
            r_sp = result["species"]
            idx = {s: i for i, s in enumerate(r_sp)}
            sel = [s for s in chosen if s in idx]
            if not sel:
                st.info("Pick at least one species to plot.")
            else:
                fig = go.Figure()
                meta = {}                      # trace number -> species (for clicked points)

                def add(trace, species=None):
                    if species is not None:
                        meta[len(fig.data)] = species
                    fig.add_trace(trace)

                def clickable_style(color, on):
                    return dict(mode="lines+markers" if on else "lines",
                                line=dict(shape="hv", width=1.8, color=color),
                                marker=dict(size=8, opacity=0, color=color),
                                selected=dict(marker=dict(opacity=1, size=11)),
                                hovertemplate=HOVER)

                if result["mode"] == "Single run":
                    tp = np.append(result["times"], result["t_end"])
                    sp = np.vstack([result["states"], result["states"][-1]])
                    for s in sel:
                        col = PALETTE[idx[s] % len(PALETTE)]
                        add(go.Scatter(x=tp, y=sp[:, idx[s]], name=s,
                                       **clickable_style(col, len(tp) <= MAX_CLICKABLE)), s)
                    title = (f"Single run (seed {result['seed']}), "
                             f"{len(result['times']) - 1} reaction firings")
                else:
                    res = result["res"]
                    g = res["grid"]
                    for s in sel:
                        i = idx[s]
                        col = PALETTE[i % len(PALETTE)]
                        if show_runs and result["has_runs"]:
                            R = res["runs"][:n_show, :, i]
                            y = np.concatenate([R, np.full((R.shape[0], 1), np.nan)], axis=1).ravel()
                            x = np.tile(np.append(g, np.nan), R.shape[0])
                            add(go.Scatter(x=x, y=y, mode="lines", showlegend=False, hoverinfo="skip",
                                           line=dict(shape="hv", width=0.8, color="rgba(128,128,128,0.3)")))
                        mu, sd = res["mean"][:, i], res["sd"][:, i]
                        add(go.Scatter(x=g, y=mu - sd, mode="lines", showlegend=False, hoverinfo="skip",
                                       line=dict(shape="hv", width=0, color=col)))
                        add(go.Scatter(x=g, y=mu + sd, mode="lines", showlegend=False, hoverinfo="skip",
                                       fill="tonexty", fillcolor=rgba(col, 0.25),
                                       line=dict(shape="hv", width=0, color=col)))
                        add(go.Scatter(x=g, y=mu, name=f"{s} mean", **clickable_style(col, True)), s)
                    title = f"Ensemble mean ± 1 SD (N = {result['n']}, seed {result['seed']})"
                fig.update_layout(title=title, xaxis_title="time", yaxis_title="molecule count",
                                  template="plotly_white", height=470, hovermode="closest",
                                  margin=dict(l=10, r=10, t=50, b=10),
                                  legend=dict(orientation="h", y=-0.18))
                # a new widget key whenever the figure changes, so old clicks are cleared
                pkey = "plot_" + str(abs(hash((result["key"], tuple(sel), show_runs, n_show))))
                event = st.plotly_chart(fig, key=pkey, on_select="rerun", selection_mode="points",
                                        config=PLOT_CONFIG, **STRETCH)
                st.caption("Hover for values, **click a point** to read it below (shift-click for "
                           "several). Camera icon (top right of the plot) saves a JPEG.")
                rows = []
                for pt in (event.get("selection", {}).get("points", []) if event else []):
                    sp_name = meta.get(pt.get("curve_number"))
                    if sp_name is None:
                        continue
                    row = {"Species": sp_name, "Time": pt["x"], "Value": pt["y"]}
                    if result["mode"] == "Ensemble":
                        k = pt.get("point_index")
                        if k is not None and 0 <= k < len(result["res"]["sd"]):
                            row["SD"] = float(result["res"]["sd"][k, idx[sp_name]])
                    rows.append(row)
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
                if result["mode"] == "Single run" and len(result["times"]) > MAX_CLICKABLE:
                    st.caption("This run has too many points for click-to-read; hover still works.")

            # data download (always every species)
            if result["mode"] == "Single run":
                df = pd.DataFrame(result["states"], columns=r_sp)
                df.insert(0, "time", result["times"])
                st.download_button("Download CSV", df.to_csv(index=False), "single_run.csv", "text/csv")
            else:
                cols = {"time": result["res"]["grid"]}
                for s in r_sp:
                    cols[f"{s}_mean"] = result["res"]["mean"][:, idx[s]]
                    cols[f"{s}_sd"] = result["res"]["sd"][:, idx[s]]
                st.download_button("Download ensemble CSV", pd.DataFrame(cols).to_csv(index=False),
                                   "ensemble.csv", "text/csv")


# =====================================================================
# VALIDATION
# =====================================================================
TESTS = {
    "V1": ("Steady-state spread",
           "Birth-death model, 1000 runs. At steady state the variance of the final count should "
           "equal its mean (Poisson). Uses your random seed."),
    "V2": ("Tellurium agreement",
           "Your model, run here and in Tellurium on the same grid. Means and SDs should agree "
           "within sampling noise. Uses your model, seed, N, end time and dt."),
    "V3": ("Seed test",
           "Same seed gives identical output; a different seed does not. Uses your model, seed "
           "and end time."),
    "V4": ("Null event",
           "A do-nothing event every 1.0 time units must not change the ensemble mean or SD. "
           "Uses your model, seed, N, end time and dt."),
    "V5": ("Event correctness",
           "Birth-death model with `at time > 20: A = 0`. After t = 20 the mean must follow the "
           "ODE restarted from zero. Uses your seed, N and end time (at least 40)."),
}


def val_inputs():
    return {"text": ss["model_text"], "seed": int(ss["set_seed"]), "n": int(ss["set_n"]),
            "t_end": float(ss["set_t_end"]), "dt": float(ss["set_dt"])}


def val_key(name, p):
    used = {"V1": ("seed",), "V2": ("text", "seed", "n", "t_end", "dt"), "V3": ("text", "seed", "t_end"),
            "V4": ("text", "seed", "n", "t_end", "dt"), "V5": ("seed", "n", "t_end")}[name]
    return tuple(p[k] for k in used)


def expected_runs(name, p):
    """Roughly how many simulation runs each test performs (drives the progress bar)."""
    tel = importlib.util.find_spec("tellurium") is not None
    return {"V1": 1000, "V2": p["n"] * (2 if tel else 1), "V3": 40,
            "V4": 2 * p["n"], "V5": p["n"]}[name]


def run_test(name, slot=None, lo=0.0, hi=1.0, label=None):
    """Run one test. If `slot` (an st.empty) is given, show a progress bar in it
    that moves from lo to hi."""
    p = val_inputs()
    label = label or f"Running {name}"
    bar = slot.progress(lo, text=f"{label} 0%") if slot is not None else None
    hook = make_ticker(bar, lo, hi, expected_runs(name, p), label) if bar is not None else None
    needs_model = name in ("V2", "V3", "V4")
    with progress_hook(hook) if hook else contextlib.nullcontext():
        if needs_model and error:
            res = {"passed": None, "fig": None, "settings": {},
                   "message": "Fix the model on the Model & Simulate screen first: " + error}
        elif name == "V1":
            res = V.run_v1(n_runs=1000, t_end=100.0, seed=p["seed"])
        elif name == "V2":
            res = V.run_v2(model_text=p["text"], n_runs=p["n"], t_end=p["t_end"], dt=p["dt"], seed=p["seed"])
        elif name == "V3":
            res = V.run_v3(seed=p["seed"], model_text=p["text"], t_end=p["t_end"])
        elif name == "V4":
            res = V.run_v4(model_text=p["text"], n_runs=p["n"], t_end=p["t_end"], dt=p["dt"], seed=p["seed"])
        else:
            res = V.run_v5(n_runs=p["n"], t_end=p["t_end"], seed=p["seed"])
    if bar is not None:
        bar.progress(hi, text=f"{label}: done")
    if res.get("fig") is not None:
        plt.close(res["fig"])
    ss["val"][name] = {"res": res, "key": val_key(name, p)}


with tab_val:
    p = val_inputs()
    top1, top2 = st.columns([3, 1])
    top1.caption(f"Tests use the settings from the Model & Simulate screen: seed {p['seed']}, "
                 f"N = {p['n']}, end time {p['t_end']:g}, dt {p['dt']:g}, and your current model. "
                 "Change them there and re-run.")
    all_slot = st.empty()
    if top2.button("Run all tests", type="primary", **STRETCH):
        for n, t in enumerate(TESTS):
            run_test(t, all_slot, n / len(TESTS), (n + 1) / len(TESTS),
                     f"Running {t} ({n + 1} of {len(TESTS)})")
        all_slot.progress(1.0, text="All tests finished")

    # compact status row
    cols = st.columns(len(TESTS))
    for col, t in zip(cols, TESTS):
        entry = ss["val"].get(t)
        if entry is None:
            col.markdown(f"**{t}** · not run")
        else:
            r = entry["res"]
            stale = entry["key"] != val_key(t, p)
            mark = "n/a" if r["passed"] is None else ("PASS" if r["passed"] else "FAIL")
            col.markdown(f"**{t}** · {mark}" + (" (out of date)" if stale else ""))

    for tab, (t, (title, desc)) in zip(st.tabs([f"{t} {v[0]}" for t, v in TESTS.items()]), TESTS.items()):
        with tab:
            left, right = st.columns([1, 1.7], gap="medium")
            with left:
                st.caption(desc)
                one_slot = st.empty()
                if st.button(f"Run {t}", key=f"run_{t}"):
                    run_test(t, one_slot, label=f"Running {t}")
                    one_slot.empty()
                entry = ss["val"].get(t)
                if entry:
                    r = entry["res"]
                    if r["passed"] is None:
                        st.warning(r["message"])
                    elif r["passed"]:
                        st.success("PASS: " + r["message"])
                    else:
                        st.error("FAIL: " + r["message"])
                    if entry["key"] != val_key(t, p):
                        st.warning("Settings have changed since this ran. Click Run again.")
                    if r.get("settings"):
                        st.caption("Used: " + ", ".join(f"{k} {v}" for k, v in r["settings"].items()))
            with right:
                if entry and entry["res"].get("fig") is not None:
                    st.pyplot(entry["res"]["fig"], **NATURAL)
                    st.download_button("Save figure as JPEG", fig_to_jpeg(entry["res"]["fig"]),
                                       f"{t}_validation.jpg", "image/jpeg", key=f"jpg_{t}")
