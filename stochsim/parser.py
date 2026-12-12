"""Parser for the small Antimony-subset model language.

Produces a Model object with species, reactions, stoichiometry and rate
constants. Errors are reported as ModelError with a line number when the
problem is tied to a line.
"""
import re
from dataclasses import dataclass, field

import numpy as np

IDENT = r"[A-Za-z][A-Za-z0-9_]*"
NUMBER = r"[0-9]+(?:\.[0-9]*)?(?:[eE][-+]?[0-9]+)?|\.[0-9]+(?:[eE][-+]?[0-9]+)?"

_assign_re = re.compile(rf"^({IDENT})\s*=\s*({NUMBER})$")
_term_re = re.compile(rf"^(?:([0-9]+)\s*)?(\$)?\s*({IDENT})$")
_event_re = re.compile(rf"^at\s+({IDENT})\s*(>=|<=|>|<)\s*({NUMBER})\s*:\s*(.+)$")
_event_assign_re = re.compile(rf"^({IDENT})\s*=\s*({NUMBER}|{IDENT})$")


class ModelError(Exception):
    """Raised for any problem with the model text."""

    def __init__(self, message, line=None):
        self.line = line
        self.message = message
        super().__init__(f"Line {line}: {message}" if line else message)


@dataclass
class Reaction:
    name: str
    reactants: dict   # species -> stoichiometry
    products: dict    # species -> stoichiometry
    rate: str         # name of rate constant
    line: int = 0


@dataclass
class Event:
    """at <time|species> <op> <threshold>: target = value[, target = value ...]

    kind is "time" (fires when the clock reaches the threshold) or "state"
    (fires the first time the species condition becomes true).
    assigns is a list of (target, value) where value is a float or a symbol name.
    """
    kind: str
    var: str            # "time" or a species name
    op: str
    threshold: float
    assigns: list
    line: int = 0


@dataclass
class Model:
    species: list = field(default_factory=list)       # ordered, includes boundary
    boundary: set = field(default_factory=set)
    reactions: list = field(default_factory=list)
    initial: dict = field(default_factory=dict)       # species -> int
    constants: dict = field(default_factory=dict)     # name -> float
    events: list = field(default_factory=list)        # list of Event

    # ---- derived structures (built by finalize) ----
    def finalize(self):
        idx = {s: i for i, s in enumerate(self.species)}
        self.index = idx
        R, S = len(self.reactions), len(self.species)
        # net change per reaction (boundary species never change)
        self.stoich = np.zeros((R, S), dtype=np.int64)
        self.k = np.zeros(R)
        # reactant index arrays for fast propensities; -1 means unused
        self.r1 = np.full(R, -1, dtype=np.int64)
        self.r2 = np.full(R, -1, dtype=np.int64)
        self.kind = np.zeros(R, dtype=np.int64)  # 0: zero-order, 1: A, 2: A+B, 3: 2A
        for j, rx in enumerate(self.reactions):
            self.k[j] = self.constants[rx.rate]
            for s, n in rx.reactants.items():
                if s not in self.boundary:
                    self.stoich[j, idx[s]] -= n
            for s, n in rx.products.items():
                if s not in self.boundary:
                    self.stoich[j, idx[s]] += n
            items = list(rx.reactants.items())
            total = sum(n for _, n in items)
            if total == 0:
                self.kind[j] = 0
            elif total == 1:
                self.kind[j] = 1
                self.r1[j] = idx[items[0][0]]
            elif len(items) == 2:
                self.kind[j] = 2
                self.r1[j], self.r2[j] = idx[items[0][0]], idx[items[1][0]]
            else:
                self.kind[j] = 3
                self.r1[j] = idx[items[0][0]]
        # constants as a vector, so events can change them during a run
        self.const_names = list(self.constants)
        self.cindex = {c: i for i, c in enumerate(self.const_names)}
        self.const0 = np.array([self.constants[c] for c in self.const_names])
        self.kidx = np.array([self.cindex[rx.rate] for rx in self.reactions], dtype=np.int64)
        self.x0 = np.array([self.initial[s] for s in self.species], dtype=np.int64)
        self.reaction_names = [r.name for r in self.reactions]
        return self

    def propensities(self, x, k=None):
        """Mass-action propensities for state vector x (int array).

        k optionally overrides the per-reaction rate constants (used when an
        event has changed a constant during a run).
        """
        if k is None:
            k = self.k
        a = np.empty(len(self.reactions))
        for j in range(len(a)):
            kd = self.kind[j]
            if kd == 0:
                a[j] = k[j]
            elif kd == 1:
                a[j] = k[j] * x[self.r1[j]]
            elif kd == 2:
                a[j] = k[j] * x[self.r1[j]] * x[self.r2[j]]
            else:
                n = x[self.r1[j]]
                a[j] = k[j] * n * (n - 1) / 2.0
        return a


def _parse_side(text, lineno):
    text = text.strip()
    result = {}
    boundary = set()
    if text == "":
        return result, boundary
    for part in text.split("+"):
        part = part.strip()
        m = _term_re.match(part)
        if not m:
            raise ModelError(f"syntax error - cannot read term '{part}'", lineno)
        n = int(m.group(1)) if m.group(1) else 1
        if n < 1:
            raise ModelError("stoichiometry must be a positive integer", lineno)
        sp = m.group(3)
        if m.group(2):
            boundary.add(sp)
        result[sp] = result.get(sp, 0) + n
    return result, boundary


def parse_model(text):
    """Parse model text into a finalized Model. Raises ModelError."""
    model = Model()
    species_seen = []
    assignments = {}  # name -> (value, line)
    auto = 0
    names_used = set()

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue

        m_ev = _event_re.match(line)
        if m_ev:
            var, op, thr, rest = m_ev.group(1), m_ev.group(2), float(m_ev.group(3)), m_ev.group(4)
            assigns = []
            for part in rest.split(","):
                ma = _event_assign_re.match(part.strip())
                if not ma:
                    raise ModelError('syntax error - event assignments look like "A = 0" '
                                     '(separate several with commas)', lineno)
                val = ma.group(2)
                try:
                    val = float(val)
                except ValueError:
                    pass                       # a symbol: its value when the event fires
                assigns.append((ma.group(1), val))
            if var == "time":
                if op not in (">", ">="):
                    raise ModelError('a time event must use ">" or ">="', lineno)
                if thr < 0:
                    raise ModelError("event time must not be negative", lineno)
            model.events.append(Event("time" if var == "time" else "state", var, op, thr,
                                      assigns, lineno))
            continue

        if re.match(r"^at\s+(?!=)", line) and "->" not in line:
            raise ModelError('syntax error - events look like "at time > 20: A = 0" or '
                             '"at A > 150: k1 = 0"', lineno)

        if "->" in line:
            # optional "name:" prefix
            name = None
            body = line
            if ":" in line:
                head, body = line.split(":", 1)
                head = head.strip()
                if not re.fullmatch(IDENT, head):
                    raise ModelError(f"syntax error - bad reaction name '{head}'", lineno)
                name = head
            if ";" not in body:
                raise ModelError('syntax error - expected ";" followed by a rate constant', lineno)
            eq, rate = body.split(";", 1)
            rate = rate.strip()
            if not re.fullmatch(IDENT, rate):
                raise ModelError(
                    f"syntax error - rate must be a single constant name, got '{rate}'", lineno)
            if eq.count("->") != 1:
                raise ModelError('syntax error - expected exactly one "->"', lineno)
            lhs, rhs = eq.split("->")
            reac, b1 = _parse_side(lhs, lineno)
            prod, b2 = _parse_side(rhs, lineno)
            if sum(reac.values()) > 2:
                raise ModelError("more than two reactant molecules", lineno)
            auto += 1
            if name is None:
                name = f"J{auto}"
            if name in names_used:
                raise ModelError(f"duplicate reaction name '{name}'", lineno)
            names_used.add(name)
            model.boundary |= b1 | b2
            for s in list(reac) + list(prod):
                if s not in species_seen:
                    species_seen.append(s)
            model.reactions.append(Reaction(name, reac, prod, rate, lineno))
        elif "=" in line and ";" not in line:
            m = _assign_re.match(line)
            if not m:
                raise ModelError('syntax error - expected "name = number"', lineno)
            nm = m.group(1)
            if nm in assignments:
                raise ModelError(f"'{nm}' is assigned more than once", lineno)
            assignments[nm] = (float(m.group(2)), lineno)
        elif ";" in line:
            raise ModelError('syntax error - expected "->" in reaction', lineno)
        else:
            raise ModelError('syntax error - expected "->" (reaction) or "=" (assignment)', lineno)

    if not model.reactions:
        raise ModelError("model has no reactions")

    # a species is boundary if marked $ anywhere; check consistency of use
    model.species = species_seen
    rate_names = {rx.rate for rx in model.reactions}
    for s in species_seen:
        if s in rate_names:
            raise ModelError(f"'{s}' is used as both a species and a rate constant")

    for s in species_seen:
        if s not in assignments:
            raise ModelError(f'Missing value for symbol "{s}"')
        v, ln = assignments[s]
        if v != int(v):
            raise ModelError(f"initial amount of '{s}' must be a whole number", ln)
        model.initial[s] = int(v)
    for k in sorted(rate_names, key=lambda n: [r.rate for r in model.reactions].index(n)):
        if k not in assignments:
            raise ModelError(f'Missing value for symbol "{k}"')
        model.constants[k] = assignments[k][0]
        if assignments[k][0] < 0:
            raise ModelError(f"rate constant '{k}' must be non-negative", assignments[k][1])

    # ---- events: check every symbol they use ----
    for ev in model.events:
        if ev.kind == "state" and ev.var not in model.initial:
            raise ModelError(f"unknown species '{ev.var}' in event condition", ev.line)
        for target, val in ev.assigns:
            is_sp = target in model.initial
            if not is_sp and target not in model.constants:
                raise ModelError(f"unknown symbol '{target}' in event assignment", ev.line)
            if isinstance(val, str):
                if val not in model.initial and val not in model.constants:
                    raise ModelError(f"unknown symbol '{val}' in event assignment", ev.line)
                if is_sp and val not in model.initial:
                    raise ModelError(f"species '{target}' can only be set to a whole number "
                                     "or to another species", ev.line)
            else:
                if val < 0:
                    raise ModelError(f"'{target}' cannot be set to a negative value", ev.line)
                if is_sp and val != int(val):
                    raise ModelError(f"species '{target}' must be set to a whole number", ev.line)

    return model.finalize()
