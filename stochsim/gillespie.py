"""Gillespie direct method, written from scratch (no simulation library).

Supports two kinds of event (graduate extension):
  * fixed-time events  ("at time > 20: A = 0"): applied when the clock reaches
    the event time. If the event falls before the pending reaction time, we
    advance to the event, apply it, recompute the propensities and draw a FRESH
    reaction time. Throwing the pending time away is exact, not an approximation,
    because waiting times are exponential and therefore memoryless.
  * state-triggered events ("at A > 150: k1 = 0"): checked after every change of
    state. Each fires once, the first time its condition becomes true.
"""
import math

import numpy as np


def make_rng(seed=None):
    return np.random.default_rng(seed)


_OPS = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
}


def gillespie(model, t_end, rng):
    """Simulate one trajectory with the direct method.

    Returns (times, states): times has shape (n,), states has shape (n, S).
    The first row is the initial state at t = 0; one further row is recorded
    at every reaction firing and every event.
    """
    t = 0.0
    x = model.x0.copy()
    kv = model.const0.copy()                  # rate constants (events may change them)
    k = kv[model.kidx]
    times = [0.0]
    states = [x.copy()]

    # ---- events ----
    fixed = sorted((e for e in model.events if e.kind == "time"), key=lambda e: e.threshold)
    fi = 0                                    # next fixed-time event to apply
    state_ev = [e for e in model.events if e.kind == "state"]
    sidx = [model.index[e.var] for e in state_ev]
    prev = [_OPS[e.op](x[i], e.threshold) for e, i in zip(state_ev, sidx)]
    done = [False] * len(state_ev)

    def apply_event(ev):
        """Evaluate every right-hand side first, then assign (so they act together)."""
        nonlocal k
        vals = []
        for target, val in ev.assigns:
            if isinstance(val, str):          # a symbol: its current value
                val = x[model.index[val]] if val in model.index else kv[model.cindex[val]]
            vals.append(val)
        changed_k = False
        for (target, _), val in zip(ev.assigns, vals):
            if target in model.index:
                x[model.index[target]] = int(round(val))
            else:
                kv[model.cindex[target]] = val
                changed_k = True
        if changed_k:
            k = kv[model.kidx]

    def check_state_events():
        """Fire any state event whose condition has just become true."""
        fired = True
        while fired:
            fired = False
            for n, (e, i) in enumerate(zip(state_ev, sidx)):
                if done[n]:
                    continue
                now = _OPS[e.op](x[i], e.threshold)
                if now and not prev[n]:
                    done[n] = True
                    apply_event(e)
                    times.append(t)
                    states.append(x.copy())
                    fired = True
                prev[n] = now

    while True:
        a = model.propensities(x, k)
        a0 = a.sum()
        if a0 > 0.0:
            r1 = 1.0 - rng.random()            # in (0, 1], avoids log(0); r1 decides WHEN
            tau = -math.log(r1) / a0
        else:
            tau = math.inf                     # nothing can happen until an event changes things
        next_ev = fixed[fi].threshold if fi < len(fixed) else math.inf

        if next_ev <= t + tau and next_ev <= t_end:
            # a fixed-time event comes first: discard the pending tau, apply, start over
            t = max(t, next_ev)
            apply_event(fixed[fi])
            fi += 1
            times.append(t)
            states.append(x.copy())
            check_state_events()
            continue

        if a0 <= 0.0 or t + tau > t_end:
            break

        r2 = rng.random()                      # r2 decides WHICH reaction
        target = r2 * a0
        cum = np.cumsum(a)
        j = int(np.searchsorted(cum, target, side="left"))
        if j >= len(a):                        # floating-point guard
            j = len(a) - 1
        while a[j] == 0.0 and j > 0:           # never fire an impossible reaction
            j -= 1
        t += tau
        x = x + model.stoich[j]
        times.append(t)
        states.append(x.copy())
        check_state_events()

    return np.array(times), np.array(states)
