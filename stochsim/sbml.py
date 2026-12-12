"""SBML Level 3 export, built with libsbml directly from the internal Model.

(Not produced by loading the Antimony export into Tellurium.)
Species are in molecule counts: hasOnlySubstanceUnits="true" with initialAmount.
"""
from .antimony import rate_law


def _lib():
    import libsbml          # python-libsbml; imported lazily so the app runs without it
    return libsbml


def to_sbml(model, model_id="stochsim_model"):
    """Return the model as an SBML Level 3 Version 1 string."""
    sb = _lib()
    doc = sb.SBMLDocument(3, 1)
    m = doc.createModel()
    m.setId(model_id)

    c = m.createCompartment()
    c.setId("cell")
    c.setConstant(True)
    c.setSize(1.0)
    c.setSpatialDimensions(3)

    assigned = {t for ev in model.events for t, _ in ev.assigns}

    for s in model.species:
        sp = m.createSpecies()
        sp.setId(s)
        sp.setCompartment("cell")
        sp.setInitialAmount(float(model.initial[s]))
        sp.setHasOnlySubstanceUnits(True)
        boundary = s in model.boundary
        sp.setBoundaryCondition(boundary)
        sp.setConstant(boundary and s not in assigned)

    for name, value in model.constants.items():
        p = m.createParameter()
        p.setId(name)
        p.setValue(float(value))
        p.setConstant(name not in assigned)

    for rx in model.reactions:
        r = m.createReaction()
        r.setId(rx.name)
        r.setReversible(False)
        r.setFast(False)
        for sp_name, n in rx.reactants.items():
            ref = r.createReactant()
            ref.setSpecies(sp_name)
            ref.setStoichiometry(float(n))
            ref.setConstant(True)
        for sp_name, n in rx.products.items():
            ref = r.createProduct()
            ref.setSpecies(sp_name)
            ref.setStoichiometry(float(n))
            ref.setConstant(True)
        kl = r.createKineticLaw()
        kl.setMath(sb.parseL3Formula(rate_law(rx)))

    for n, ev in enumerate(model.events, start=1):
        e = m.createEvent()
        e.setId(f"E{n}")
        e.setUseValuesFromTriggerTime(True)
        trig = e.createTrigger()
        trig.setInitialValue(False)
        trig.setPersistent(True)
        trig.setMath(sb.parseL3Formula(f"{ev.var} {ev.op} {ev.threshold:g}"))
        for target, val in ev.assigns:
            ea = e.createEventAssignment()
            ea.setVariable(target)
            ea.setMath(sb.parseL3Formula(val if isinstance(val, str) else f"{val:g}"))

    return sb.writeSBMLToString(doc)


def validate_sbml(text):
    """Run the libsbml validator. Returns (n_errors, n_warnings, messages).

    Unit-consistency checks are switched off, since models are in molecule counts
    with no units declared.
    """
    sb = _lib()
    doc = sb.readSBMLFromString(text)
    doc.setConsistencyChecks(sb.LIBSBML_CAT_UNITS_CONSISTENCY, False)
    doc.checkConsistency()
    errors, warnings, msgs = 0, 0, []
    for i in range(doc.getNumErrors()):
        e = doc.getError(i)
        if e.isError() or e.isFatal():
            errors += 1
        else:
            warnings += 1
        msgs.append(f"{e.getSeverityAsString()}: {e.getMessage().strip()}")
    return errors, warnings, msgs
