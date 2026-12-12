"""Export a Model as Antimony text with explicit mass-action rate laws."""


def _term(s, n, boundary):
    p = f"${s}" if s in boundary else s
    return f"{n} {p}" if n > 1 else p


def _side(d, boundary):
    return " + ".join(_term(s, n, boundary) for s, n in d.items())


def rate_law(rx):
    k = rx.rate
    items = list(rx.reactants.items())
    total = sum(n for _, n in items)
    if total == 0:
        return k
    if total == 1:
        return f"{k}*{items[0][0]}"
    if len(items) == 2:
        return f"{k}*{items[0][0]}*{items[1][0]}"
    a = items[0][0]
    return f"{k}*{a}*({a}-1)/2"


def to_antimony(model):
    lines = ["# Exported by stochsim"]
    for rx in model.reactions:
        lhs = _side(rx.reactants, model.boundary)
        rhs = _side(rx.products, model.boundary)
        eq = " ".join(x for x in (lhs, "->", rhs) if x)
        lines.append(f"{rx.name}: {eq}; {rate_law(rx)}")
    lines.append("")
    for s in model.species:
        lines.append(f"{s} = {model.initial[s]}")
    lines.append("")
    for k, v in model.constants.items():
        lines.append(f"{k} = {v:g}")
    if model.events:
        lines.append("")
        for ev in model.events:
            assigns = ", ".join(f"{t} = {v:g}" if not isinstance(v, str) else f"{t} = {v}"
                                for t, v in ev.assigns)
            lines.append(f"at {ev.var} {ev.op} {ev.threshold:g}: {assigns}")
    return "\n".join(lines) + "\n"
