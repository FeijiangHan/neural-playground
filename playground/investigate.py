"""An evidence-first, closed set of tools. The analyst cannot write to the original run."""

from dataclasses import asdict

import numpy as np

from . import advisor
from .atlas import address
from .behavior import plans, recommend
from .domain import Change, Unit
from .field import Study
from .hooks import validate
from .lenses import layer_view, phase_summary, steer_view
from .search import sensitivities, shortlist


def scalar(mapping, u):
    return float(mapping[(u.layer, u.kind)][u.channel])


def lens_words(atlas, unit, x):
    if not atlas or x == 0:
        return []
    ref = atlas.detail(**address(unit, x))
    return [ref["tokens"][i] for i in ref["evidence"]["ranks"].get("write_R", [])[:5]]


def options_for(model, run, step, b, focus, atlas, goal, values, stop, behavior=None):
    # The proxy only proposes tests. Each measured intervention starts from the clean prefix.
    target = goal and goal.source != "decision"
    try:
        gradient = sensitivities(model, run, step, b, targets=goal.ids if target else ())
        signed = {k: g * (goal.sign if goal else -1) for k, g in gradient.items()}
        benefit = {k: np.maximum(0.5 * g, -g) if target else -g for k, g in signed.items()}
        method = "gradient"
    except (ValueError, RuntimeError) as exc:
        if "out of memory" in str(exc).lower():
            raise
        benefit = {k: np.abs(x) * model.norms[k] for k, x in values.items()}
        signed = None
        method = "write size"
    advisor.check(stop)
    shortlist_items = shortlist(benefit, 3)
    units = {u: "sensitivity" if method == "gradient" else "write size" for _, u in shortlist_items}
    if focus:
        units[focus] = "selected"
    contrast = {}
    if signed is not None and (behavior or {}).get("kind") == "loop":
        from .loops import loop_candidates

        for item in loop_candidates(model, run, behavior["loop"], step, stop, gradient):
            u = Unit(**item["unit"])
            units[u] = "repeat contrast"
            contrast[u] = item["estimate"]
    # Include a label-matched write if its signed pole is actually present.
    if atlas:
        terms = goal.terms if goal else [run.steps[step].top[0].text.strip()]
        matches = set()
        for term in terms[:3]:
            if not term.strip():
                continue
            for hit in atlas.lookup(term, field="r", limit=16):
                if hit["family"] not in ("mlp", "ov"):
                    continue
                l = hit["layer"]
                u = Unit(
                    l,
                    "mlp" if hit["family"] == "mlp" else ("full" if l % 4 == 3 else "linear"),
                    hit["channel"],
                )
                if scalar(values, u) * hit["pole"] > 0:
                    matches.add(u)
        if matches:
            match = max(matches, key=lambda u: (scalar(benefit, u), -u.layer, u.kind, -u.channel))
            if match not in units:
                units[match] = "R-lens match"
        concept_terms = {
            "loop": ["repetition", "repeated", "restating"],
            "shorter": ["thinking", "reasoning", "newlines"],
            "longer": ["thinking", "reasoning", "newlines"],
            "villain": ["cruel", "evil", "malice"],
            "kind": ["kindness", "benevolent", "generous"],
        }.get((behavior or {}).get("kind"), [])
        candidates = set()
        for term in concept_terms:
            advisor.check(stop)
            for hit in atlas.lookup(term, limit=12):
                if hit["family"] not in ("mlp", "ov"):
                    continue
                layer = hit["layer"]
                kind = "mlp" if hit["family"] == "mlp" else ("full" if layer % 4 == 3 else "linear")
                unit = Unit(layer, kind, hit["channel"])
                if unit not in units and scalar(values, unit) * hit["pole"] > 0:
                    candidates.add(unit)
        for u in sorted(candidates, key=lambda u: (-scalar(benefit, u), u.layer, u.kind, u.channel))[
            :2
        ]:
            units[u] = "catalog match"
    if not goal:
        # Sample a different depth band to show that a large activation can have a small effect.
        candidates = []
        for (layer, kind), act in values.items():
            i = int(np.argmax(np.abs(act)))
            u = Unit(layer, kind, i)
            if u not in units:
                candidates.append((abs(float(act[i])), u))
        if candidates:
            units[max(candidates, key=lambda t: t[0])[1]] = "high activation"
    options = []
    for u, reason in units.items():
        x = scalar(values, u)
        gain = (
            1.5
            if target and signed is not None and scalar(signed, u) > 0 and reason != "repeat contrast"
            else 0.0
        )
        options.append(
            {
                "unit": asdict(u),
                "gain": gain,
                "reason": reason,
                "estimate": contrast.get(u, scalar(benefit, u)),
                "label": atlas.live(u, x) if atlas else None,
                "tokens": lens_words(atlas, u, x),
            }
        )
    # Actual activation × gradient is the derivative at gain 1. A mute has Δgain = −1.
    basis = ("log_odds" if target else "gap") if signed is not None else "write"
    effects = {k: -g for k, g in gradient.items()} if signed is not None else benefit
    return options, method, basis, effects


def selected_rival(run, step, req, goal):
    rivals = run.steps[step].top[1:]
    if goal:
        for t in rivals:
            if t.id in goal.ids:
                return t.id
    if not goal:
        for term in reversed(advisor.quoted(req.question)):
            match = next((t for t in rivals if t.text.strip().casefold() == term.casefold()), None)
            if match:
                return match.id
    if step == req.step and req.rival is not None:
        if not any(t.id == req.rival for t in rivals):
            raise ValueError("Choose a rival from the original top five.")
        return req.rival
    return rivals[0].id


# All text verdicts are assembled from the measured trials and the model-selected citation.


def investigate(model, run, req, atlas, send, stop, save, remember=None):
    try:
        _investigate(model, run, req, atlas, send, stop, save, remember)
    except advisor.Cancelled:
        send("done", finish="stopped")


def _investigate(model, run, req, atlas, send, stop, save, remember):
    run.prefix(req.step)
    focus = req.focus.as_unit() if req.focus else None
    if focus:
        validate(model.sites, focus)
    lang = advisor.language(req, run)
    advisor.check(stop)
    from . import counting

    info = counting.diagnose(run, model.tokens)
    auto = (
        req.mode == "ask"
        and not req.targets
        and info
        and "step" in info
        and any(
            w in req.question.lower()
            for w in ("数错", "计数", "修正", "count", "miscount", "wrong answer")
        )
    )
    from .targeting import requested_pair

    literal_pair = (
        getattr(req, "target_limit", None)
        and req.mode == "ask"
        and not req.targets
        and requested_pair(req.question)
    )
    mode = "count" if auto else "seek" if literal_pair else advisor.intent(model, req, stop)
    if mode in ("count", "calculation", "replace"):
        focus = None
    send("routing", mode=mode, language=lang)
    report = None
    attempts = 0
    best_seen = None
    for plan in plans(model, run, req, mode, stop):
        advisor.check(stop)
        attempts += 1
        packets = []

        def publish(event, _packets=packets, **data):
            _packets.append((event, data))
            send(event, **data)

        report = probe(
            model,
            run,
            req.question,
            plan,
            focus if plan.step == req.step else None,
            atlas,
            publish,
            stop,
            save,
            max_gain=min(3.0, plan.target_limit) if plan.target_limit else req.max_gain,
            rival=plan.goal.ids[0]
            if plan.target_limit
            else selected_rival(run, plan.step, req, plan.goal),
        )
        best, preview, view, results, study = report
        if mode == "loop" and preview:
            gain = (preview["before_repeated"] - preview["after_repeated"]) / max(
                1, preview["before_repeated"]
            )
            quality = (
                preview["improved"],
                len(preview["ids"]) >= min(8, preview["steps"]),
                gain,
                -len(best.applied),
            )
            if not best_seen or quality > best_seen[0]:
                best_seen = quality, packets, report
            if gain < 0.2 and req.scope == "answer":
                continue
        if (
            not plan.behavior
            or plan.behavior["kind"] in ("villain", "kind")
            or (preview and preview["improved"])
        ):
            break
    if not report:
        raise ValueError(
            "No measurable position was available in this answer. Try a larger output limit."
        )
    advisor.check(stop)
    if best_seen and best_seen[2] is not report:
        # Restore the best observed prefix without repeating or inflating its trials.
        _, packets, report = best_seen
        best, preview, view, results, study = report
        for kind, packet in packets:
            send(kind, **packet)
    plan = study.plan
    step = plan.step
    values = study.values
    goal = plan.goal
    behavior = plan.behavior or {}
    control = None
    if best:

        def keep(e):
            save(e)
            return asdict(e)

        # Use exactly the same gains on similar-sized writes of the same layers and kinds.
        baseline = matched_control(model, run, best, values, goal)
        if baseline:
            edit, measured = baseline
            control = {"edit": keep(edit), "measure": measured or None}
        if mode in ("villain", "kind"):
            from .persona import review

            preview["review"] = review(model, run, best, preview, mode, stop)
        if mode == "loop":
            from .loops import compare_occurrence

            edits = []
            contrast = compare_occurrence(
                model, run, best, behavior["loop"], stop, save=lambda e: edits.append(keep(e))
            )
            preview["occurrence"] = {**contrast, "edit": edits[0]}
        advisor.check(stop)
    effect = steer_view(model, run, best) if best else None
    extras = {}
    if req.audit and best:
        from .checks import audit

        extras["audit"] = audit(
            model,
            run,
            best,
            goal,
            stop,
            lambda count, total: send("auditing", step=step, count=count, total=total),
            keep,
        )
    if (
        study.basis != "write"
        and goal
        and goal.source == "assistant"
        and req.scope == "answer"
        and not (preview and preview["improved"])
    ):
        from .nearby import test_neighbors

        send("neighbors", step=step, neighbors=test_neighbors(model, run, goal, save, stop))
    send(
        "verified",
        step=step,
        recommended=best.edit_id if best else None,
        preview=preview,
        effect=effect,
        control=control,
        attempts=attempts,
        **extras,
    )
    advisor.check(stop)
    note = (
        {}
        if mode == "count"
        else advisor.narrate(model, lang, req.question, view, best, atlas, goal, preview, results, stop)
    )
    if mode == "count":
        note["text"] = counting.explain(info, view, preview, results, best, lang)
        note["basis"] = "Input characters, layer readouts and actual trials"
        note["selected"] = False
    if remember is not None:
        study.recommended = best.edit_id if best else None
        remember(study)
    send(
        "done",
        step=step,
        finish="complete",
        note=note["text"],
        basis=note["basis"],
        model_selected=note["selected"],
        analyst=model.capabilities()["checkpoint"],
    )


def matched_control(model, run, edit, values, goal):
    forbidden = {a.unit for a in edit.applied}
    changes = []
    for a in edit.applied:
        key = a.unit.layer, a.unit.kind
        size = np.abs(values[key]) * model.norms[key]
        distance = np.abs(size - size[a.unit.channel])
        distance[values[key] * a.baseline_value <= 0] = np.inf
        for u in forbidden:
            if (u.layer, u.kind) == key:
                distance[u.channel] = np.inf
        other = Unit(*key, int(np.argmin(distance)))
        if other in forbidden or not np.isfinite(distance[other.channel]):
            return None
        forbidden.add(other)
        changes.append(Change(other, a.gain))
    measured = {}

    def observe(before, after):
        if goal:
            measured.update(before=goal.score(before), after=goal.score(after))

    control = model.intervene(run, edit.step, tuple(changes), edit.b, observe=observe)
    return control, measured


def probe(model, run, question, plan, focus, atlas, send, stop, save, *, rival, max_gain=1.5):
    step = plan.step
    goal = plan.goal
    send(
        "located", step=step, repeated=plan.repeated, scanned=plan.scanned or [], behavior=plan.behavior
    )
    if goal:
        send("objective", goal=asdict(goal))
    advisor.check(stop)
    view, values = layer_view(model, run, step, rival, goal.ids if goal else ())
    send("layers", step=step, view=view, phases=phase_summary(view["rows"]))
    advisor.check(stop)
    options, method, basis, effects = options_for(
        model, run, step, rival, focus, atlas, goal, values, stop, plan.behavior
    )
    study = Study(plan, rival, basis, values, effects, question=question, max_gain=max_gain)
    send("field", step=step, field=study.overview())
    goal_text = (
        [goal.direction, *goal.terms] if goal else ["why", view["a"]["text"], "over", view["b"]["text"]]
    )
    chosen = advisor.choose_trial(
        model, question, model.tokens.visible(run.prefix(step)), goal_text, options, stop
    )
    order = list(dict.fromkeys([*([chosen] if chosen is not None else []), *range(len(options))]))
    send("proposals", options=options, chosen=chosen, order=order, method=method, step=step)
    results = []

    def measure(changes, source, estimate=None):
        advisor.check(stop)
        measured = {}

        def observe(before, after):
            if goal:
                measured.update(before=goal.score(before), after=goal.score(after))
                measured["tv"] = float(np.abs(after.probs - before.probs).sum(dtype=np.float64) / 2)

        e = model.intervene(run, step, tuple(changes), rival, observe=observe)
        save(e)
        results.append((e, measured))
        send(
            "tested",
            edit=asdict(e),
            estimate=estimate,
            measure=measured if goal else None,
            count=len(results),
            step=step,
            reason=source,
        )
        return e

    for i in order:
        item = options[i]
        measure([Change(Unit(**item["unit"]), item["gain"])], item["reason"], item["estimate"])
    advisor.check(stop)
    # Keep the standard trials as controls. The highest gain need not win.
    if goal and max_gain > 1.5:
        for item in options:
            measure([Change(Unit(**item["unit"]), max_gain)], "custom maximum")
    singles = list(results)
    if goal:
        beneficial = sorted(
            [
                (e, m)
                for e, m in singles
                if goal.sign * (m["after"]["mass"] - m["before"]["mass"]) > 1e-10
            ],
            key=lambda pair: -goal.sign * pair[1]["after"]["mass"],
        )
        # One coordinate can improve at more than one strength. Use its best dose once.
        unique = {}
        for pair in beneficial:
            unique.setdefault(pair[0].applied[0].unit, pair)
        beneficial = list(unique.values())
        first = beneficial[0] if beneficial else singles[0]
    else:
        first = min(singles, key=lambda pair: (not pair[0].visible, pair[0].delta_margin))
        beneficial = []
    extra = advisor.follow_up(model, question, goal_text, first, goal, stop)
    if extra:
        gain, description = extra
        measure([Change(first[0].applied[0].unit, gain)], "Qwen · " + description)
    for size in range(2, min(len(beneficial), 4) + 1):
        units = [e.applied[0] for e, _ in beneficial[:size]]
        measure([Change(u.unit, u.gain) for u in units], "joint test")
    if plan.target_limit:
        from .targeting import refine

        refine(model, run, plan, results, measure, stop)
    send("checking", step=step)
    if goal:
        contrast_units = {Unit(**o["unit"]) for o in options if o["reason"] == "repeat contrast"}
        best, preview = recommend(model, run, plan, results, stop, contrast_units)
    else:
        best = first[0]
        preview = None
    if best and len(best.applied) == 1:
        selected = best.applied[0].unit
        gains = {
            e.applied[0].gain
            for e, _ in results
            if len(e.applied) == 1 and e.applied[0].unit == selected
        }
        for gain in (0.0, 0.5, 1.0, 1.25, 1.5):
            if gain not in gains:
                measure([Change(selected, gain)], "gain sweep")
    return best, preview, view, results, study
