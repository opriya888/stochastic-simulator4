import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stochsim import parse_model, ModelError, gillespie, to_antimony
from stochsim.ensemble import to_grid, make_grid, run_ensemble
from stochsim.validation import run_v1, run_v3, run_v4, run_v5, V1_MODEL, V2_MODEL, _z_scores

EXAMPLE = open(os.path.join(os.path.dirname(__file__), "..", "example_model.txt")).read()


# ---------------- parser ----------------
def test_parses_example():
    m = parse_model(EXAMPLE)
    assert m.species == ["A", "B", "C", "D", "X"] or set(m.species) == {"A", "B", "C", "D", "X"}
    assert m.reaction_names == ["J1", "J2", "J3", "J4", "J5", "J6"]
    assert m.boundary == {"X"}
    assert m.initial["A"] == 100


def test_unnamed_reactions_numbered_in_order():
    m = parse_model("A -> B; k\nB -> A; k\nA = 1\nB = 0\nk = 1")
    assert m.reaction_names == ["J1", "J2"]


def test_error_syntax_line_number():
    with pytest.raises(ModelError) as e:
        parse_model("A -> B; k\nA => B; k\nA = 1\nB = 0\nk = 1")
    assert e.value.line == 2


def test_error_too_many_reactants():
    with pytest.raises(ModelError) as e:
        parse_model("# c\n\nA + B + C -> D; k\n")
    assert e.value.line == 3 and "two reactant" in str(e.value)


def test_error_missing_rate_value():
    with pytest.raises(ModelError) as e:
        parse_model("A -> B; k3\nA = 1\nB = 0\n")
    assert 'Missing value for symbol "k3"' in str(e.value)


def test_error_missing_species_value():
    with pytest.raises(ModelError) as e:
        parse_model("A -> B; k\nA = 1\nk = 1\n")
    assert '"B"' in str(e.value)


def test_error_missing_semicolon():
    with pytest.raises(ModelError) as e:
        parse_model("A -> B k\n")
    assert e.value.line == 1


def test_error_garbage_line():
    with pytest.raises(ModelError) as e:
        parse_model("A -> B; k\nhello world\n")
    assert e.value.line == 2


# ---------------- propensities / stoichiometry ----------------
def model_with(rx, **vals):
    lines = [rx] + [f"{k} = {v}" for k, v in vals.items()]
    return parse_model("\n".join(lines))


def test_propensities_all_forms():
    m = parse_model("-> A; k0\nA -> ; k1\nA + B -> C; k2\n2 A -> D; k3\n"
                    "A=10\nB=4\nC=0\nD=0\nk0=2\nk1=0.5\nk2=0.1\nk3=0.2")
    a = m.propensities(m.x0)
    assert a[0] == pytest.approx(2)
    assert a[1] == pytest.approx(0.5 * 10)
    assert a[2] == pytest.approx(0.1 * 10 * 4)
    assert a[3] == pytest.approx(0.2 * 10 * 9 / 2)


@pytest.mark.parametrize("n", [0, 1])
def test_dimerization_zero_below_two_molecules(n):
    m = model_with("2 A -> D; k", A=n, D=0, k=1)
    assert m.propensities(m.x0)[0] == 0


def test_stoichiometry_and_boundary():
    m = parse_model("J1: 2 A + 0 -> B; k\n".replace("2 A + 0", "2 A") +
                    "$X -> A; k\nA=10\nB=0\nX=5\nk=1")
    i = m.index
    assert m.stoich[0, i["A"]] == -2 and m.stoich[0, i["B"]] == 1
    assert m.stoich[1, i["X"]] == 0 and m.stoich[1, i["A"]] == 1
    t, x = gillespie(m, 50, np.random.default_rng(0))
    assert np.all(x[:, i["X"]] == 5)


def test_no_possible_reaction_ends_cleanly():
    m = model_with("A -> B; k", A=0, B=0, k=1)
    t, x = gillespie(m, 10, np.random.default_rng(0))
    assert len(t) == 1 and t[0] == 0


def test_counts_never_negative():
    m = parse_model(EXAMPLE)
    for s in range(5):
        _, x = gillespie(m, 100, np.random.default_rng(s))
        assert x.min() >= 0


# ---------------- grid ----------------
def test_grid_hand_made_run():
    times = np.array([0.0, 0.5, 1.5, 2.0])
    states = np.array([[10], [11], [12], [13]])
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    out = to_grid(times, states, grid)[:, 0]
    assert list(out) == [10, 11, 11, 12, 13, 13]   # last firing AT OR BEFORE t_j


def test_make_grid():
    assert list(make_grid(5, 1)) == [0, 1, 2, 3, 4, 5]


def test_ensemble_stats_match_manual():
    m = parse_model(EXAMPLE)
    res = run_ensemble(m, 10, 1, 30, seed=3, keep_runs=True)
    assert np.allclose(res["mean"], res["runs"].mean(axis=0))
    assert np.allclose(res["sd"], res["runs"].std(axis=0, ddof=1))
    assert np.all(res["sd"][0] == 0)        # all runs start identically


# ---------------- seeds ----------------
def test_seed_reproducible():
    r = run_v3()
    assert r["passed"]


# ---------------- Antimony ----------------
def test_antimony_export_text():
    m = parse_model(EXAMPLE)
    ant = to_antimony(m)
    assert "J1: A + B -> C; k1*A*B" in ant
    assert "J3: 2 A -> D; k3*A*(A-1)/2" in ant
    assert "J4: -> A; k4" in ant
    assert "$X -> A; k6*X" in ant


# ---------------- statistical validation ----------------
def test_v1_poisson():
    r = run_v1(n_runs=1000)
    assert r["passed"], r["message"]


def test_mean_matches_analytic_birth_death():
    """E[A](t) = (k1/k2)(1 - exp(-k2 t)) for -> A; k1 / A -> ; k2."""
    m = parse_model("-> A; k1\nA -> ; k2\nA=0\nk1=10\nk2=0.1")
    res = run_ensemble(m, 20, 1, 2000, seed=5)
    expected = 100 * (1 - np.exp(-0.1 * res["grid"]))
    se = res["sd"][:, 0] / np.sqrt(2000) + 1e-9
    z = (res["mean"][:, 0] - expected) / se
    assert np.mean(np.abs(z[1:]) < 3.5) > 0.95


# ---------------- events (graduate extension) ----------------
BD = "-> A; k1\nA -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"


def test_event_parses():
    m = parse_model(BD + "at time > 20: A = 0\nat A > 150: k1 = 0, k2 = k2\n")
    assert [e.kind for e in m.events] == ["time", "state"]
    assert m.events[1].assigns == [("k1", 0.0), ("k2", "k2")]


@pytest.mark.parametrize("bad,why", [
    ("at time > 5: Z = 1", "unknown symbol"),
    ("at time < 5: A = 1", "time event"),
    ("at A > 5: A = 1.5", "whole number"),
    ("at foo > 3: A = 1", "unknown species"),
    ("at time => 3: A = 1", "events look like"),
])
def test_event_errors_have_line_numbers(bad, why):
    with pytest.raises(ModelError) as e:
        parse_model(BD + bad + "\n")
    assert e.value.line == 6 and why in str(e.value)


def test_fixed_time_event_applied_at_exact_time():
    m = parse_model(BD + "at time > 20: A = 0\n")
    t, x = gillespie(m, 40, np.random.default_rng(1))
    j = np.where(t == 20.0)[0]
    assert len(j) == 1 and x[j[0], 0] == 0


def test_state_event_fires_once_when_condition_first_true():
    m = parse_model(BD + "at A > 50: k1 = 0\n")
    t, x = gillespie(m, 200, np.random.default_rng(3))
    assert x[:, 0].max() == 51            # production stopped the moment A exceeded 50
    assert x[-1, 0] < 51                  # then A only decays


def test_event_revives_a_model_with_no_possible_reaction():
    m = parse_model("A -> ; k\nA = 0\nk = 1\nat time > 5: A = 10\n")
    t, x = gillespie(m, 20, np.random.default_rng(1))
    assert t[1] == 5.0 and x[1, 0] == 10


def test_event_does_not_change_the_model_between_runs():
    m = parse_model(BD + "at time > 1: k1 = 0\n")
    gillespie(m, 5, np.random.default_rng(1))
    assert m.const0[m.cindex["k1"]] == 10 and m.k[0] == 10


def test_events_are_reproducible():
    m = parse_model(BD + "at time > 20: A = 0\nat A > 60: k1 = 5\n")
    a = gillespie(m, 40, np.random.default_rng(9))
    b = gillespie(m, 40, np.random.default_rng(9))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_antimony_export_includes_events():
    m = parse_model(BD + "at time > 20: A = 0\n")
    assert "at time > 20: A = 0" in to_antimony(m)


# ---------------- SBML (graduate extension) ----------------
def test_sbml_export_is_valid_and_has_required_attributes():
    libsbml = pytest.importorskip("libsbml")
    from stochsim.sbml import to_sbml, validate_sbml
    m = parse_model(EXAMPLE + "at time > 20: A = 0\nat A > 150: k1 = 0\n")
    x = to_sbml(m)
    n_err, _, msgs = validate_sbml(x)
    assert n_err == 0, msgs
    model = libsbml.readSBMLFromString(x).getModel()
    for i in range(model.getNumSpecies()):
        sp = model.getSpecies(i)
        assert sp.getHasOnlySubstanceUnits() and sp.isSetInitialAmount()
    assert model.getSpecies("X").getBoundaryCondition()
    assert model.getNumEvents() == 2


def test_sbml_loads_and_simulates_in_tellurium():
    pytest.importorskip("libsbml")
    te = pytest.importorskip("tellurium")
    from stochsim.sbml import to_sbml
    r = te.loadSBMLModel(to_sbml(parse_model(EXAMPLE)))
    r.setSeed(1)
    res = r.gillespie(0, 5, selections=["time", "A"])
    assert res[0, 1] == 100


# ---------------- V4 / V5 ----------------
def test_v4_null_event_passes():
    r = run_v4(n_runs=300, t_end=30, seed=2)
    assert r["passed"], r["message"]


def test_v4_has_power_to_detect_a_real_change():
    """If the 'null' events actually changed k1, the comparison must notice."""
    a = run_ensemble(parse_model(V1_MODEL), 30, 1, 300, seed=1)
    ev = "".join(f"at time > {i}: k1 = 12\n" for i in range(1, 30))
    b = run_ensemble(parse_model(V1_MODEL + ev), 30, 1, 300, seed=2)
    z, _ = _z_scores(a["mean"], a["sd"], 300, b["mean"], b["sd"], 300)
    assert np.mean(np.abs(z) < 3) < 0.9


def test_v5_event_follows_restarted_ode():
    r = run_v5(n_runs=300, t_end=50, seed=3)
    assert r["passed"], r["message"]
    assert r["all_runs_zero_at_event"]


def test_validation_follows_the_seed_and_model():
    a = run_v1(n_runs=200, seed=1)["mean"]
    b = run_v1(n_runs=200, seed=2)["mean"]
    assert a != b
    r = run_v3(seed=3, model_text=BD + "at time > 5: A = 20\n", t_end=10)
    assert r["passed"] and r["settings"]["model"] == "your model"
