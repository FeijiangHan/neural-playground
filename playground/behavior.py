"""Choose measurable, local questions about an original run.

No test can change the original prefix. A better proxy and a changed behavior
are separate outcomes, and a token limit is never a measured end of thinking.
"""

import re
from dataclasses import dataclass

from . import advisor, checks, counting
from .domain import Branch
from .loops import find_loops, loop_preview
from .search import eligible
from .steering import Goal, continuation, find_step, objective
from .thinking import CLOSE_ID, measure_thinking


@dataclass
class Plan:
    step: int
    goal: Goal | None = None
    behavior: dict | None = None
    repeated: bool = False
    scanned: list | None = None
    target_limit: float | None = None


def diagnostics(model, run):
    return {
        "count": counting.diagnose(run, model.tokens),
        "arithmetic": checks.arithmetic(run, model.tokens),
        "loops": find_loops(run, model.tokens)[:6],
        "thinking": measure_thinking(model.tokens, run.ids) if run.prompt.mode == "think" else None,
    }


def id_goal(model, token, direction, source, *, term=None):
    value = model.tokens.text(token)
    surface = term if term is not None else value
    return Goal(
        direction,
        (surface,),
        (token,),
        [{"id": token, "text": value, "terms": [surface], "partial": False}],
        source,
    )


def think_plans(model, run, mode, stop, *, fixed_test=None):
    if run.prompt.mode != "think":
        raise ValueError(
            "For timing, select Think and generate a fresh answer. Chat has thinking switched off."
        )
    original = measure_thinking(model.tokens, run.ids)
    end = original["length"]
    earlier = mode == "shorter"
    if not earlier and not original["closed"]:
        raise ValueError("There is no recorded stop to delay. This run gives only a lower bound.")
    if not end:
        raise ValueError("There are no generated thinking tokens to test.")
    end_at = original["close_step"]
    gate = id_goal(model, CLOSE_ID, "seek" if earlier else "avoid", "boundary")
    # The full trace includes decisions where the marker never reached the top five.
    candidates = sorted(range(end), key=lambda i: (run.steps[i].close_probability, i), reverse=True)
    if not earlier:
        candidates = [end_at]
    options = []
    for i in candidates[:6]:
        advisor.check(stop)
        mass = run.steps[i].close_probability
        if mass is None:
            raise ValueError("Regenerate in Think mode to measure stopping probabilities.")
        options.append(
            {"index": i, "mass": mass, "winner_hit": run.ids[i] == CLOSE_ID, "probabilities": [mass]}
        )
    context = {"kind": mode, "original": original, "close_id": CLOSE_ID}
    direct = False
    if options:
        target = max(options, key=lambda e: e["mass"])
        # Far from the boundary, the most competitive earlier fork is a distinct experiment.
        direct = (earlier and target["mass"] >= 0.03) or (not earlier and target["mass"] < 0.995)
        if fixed_test == "boundary" or (direct and not fixed_test):
            yield Plan(target["index"], gate, {**context, "test": "boundary"}, scanned=options)
    if fixed_test == "boundary":
        return
    # Long-range steering is an observed rollout effect. Change an earlier
    # close call on purpose, then measure the time it actually takes to stop.
    window = [s for s in run.steps[:end] if s.index + 3 < end and not s.top[0].special]

    def priority(s):
        # A close choice between one and two line breaks can change when a
        # reasoning section ends. Its sign must still be checked by rolling out.
        breaks = all("\n" in t.text and not t.text.strip() for t in s.top[:2])
        return (not (earlier and breaks and s.margin < 1.0), s.margin, s.index)

    window.sort(key=priority)
    for s in window[:3]:
        yield Plan(
            s.index,
            id_goal(model, s.token_id, "avoid", "decision"),
            {**context, "test": "fork"},
            scanned=options,
        )
    if options and not window and not direct and not fixed_test:
        yield Plan(target["index"], gate, {**context, "test": "boundary"}, scanned=options)


def plans(model, run, req, mode, stop):
    step = req.step
    if getattr(req, "target_limit", None) is not None and mode in ("replace", "seek"):
        from .targeting import literal_plan

        exact = literal_plan(model, run, req, mode, stop)
        if exact:
            yield exact
            return
    if mode == "count":
        info = counting.diagnose(run, model.tokens)
        if not info or "step" not in info:
            raise ValueError("No unambiguous counting mismatch found.")
        yield Plan(info["step"], objective(model, "seek", [info["target"]], "count"))
    elif mode == "calculation":
        info = checks.arithmetic(run, model.tokens)
        if not info or info["status"] != "mismatch" or "step" not in info:
            raise ValueError("No unambiguous numerical mismatch with a single-token target.")
        yield Plan(info["step"], objective(model, "seek", [info["target"]], "calculation"))
    elif mode == "replace":
        if len(req.targets) != 1 or not req.targets[0].strip():
            raise ValueError("Provide one expected word or phrase.")
        term = req.targets[0].strip()
        suffix = model.tokens.visible(run.ids[step:])
        if checks.matches_start(suffix, term, run.finish == "eos"):
            raise ValueError("The answer already starts with those words at this position.")
        goal = objective(model, "seek", [term], "replacement")
        if run.ids[step] in goal.ids and any(
            piece["partial"] and piece["id"] == run.ids[step] for piece in goal.pieces
        ):
            raise ValueError(
                "That phrase shares its first token with the answer. Select the first different piece and enter its replacement."
            )
        yield Plan(step, goal)
    elif mode == "loop":
        loops = find_loops(run, model.tokens)
        if not loops:
            raise ValueError(
                "No tandem repeat found. We look for two full copies with at least three copied token IDs. Try a longer answer."
            )
        quoted = advisor.quoted(req.question)
        if quoted:
            relevant = [
                l
                for l in loops
                if any(w.strip().casefold() in (2 * l["pattern"]).casefold() for w in quoted)
            ]
            if not relevant:
                raise ValueError(
                    "I found repeated spans, but none include the quoted text. Select a repeated word to inspect it."
                )
            loops = relevant
        loop = next((l for l in loops if step in l["positions"]), loops[0])
        positions = loop["positions"]
        if quoted:
            # Compare the token that begins the quoted fragment at every occurrence.
            marks = set()
            pattern = loop["pattern"]
            for offset in range(loop["period"]):
                previous = model.tokens.visible(loop["ids"][:offset])
                current = model.tokens.visible(loop["ids"][: offset + 1])
                for word in quoted:
                    if any(
                        len(previous) <= m.start() < len(current)
                        for m in re.finditer(re.escape(word.strip()), 2 * pattern, flags=re.IGNORECASE)
                    ):
                        marks.add(offset)
            if marks:
                positions = [p for p in positions if (p - loop["start"]) % loop["period"] in marks]
                if not positions:
                    raise ValueError(
                        "No readable repeated decision for that quote. Choose a nearby word."
                    )
        if req.scope == "step" and step in positions:
            positions = [step]
        elif (
            req.scope == "step"
            and loop["start"] <= step < loop["start"] + loop["period"]
            and step + loop["period"] in positions
        ):
            positions = [step + loop["period"]]
        else:
            offsets = {}
            for p in positions:
                offsets.setdefault((p - loop["start"]) % loop["period"], p)
            positions = list(dict.fromkeys([*offsets.values(), *positions]))
        for i in positions[:3]:
            yield Plan(
                i, id_goal(model, run.ids[i], "avoid", "repeat"), {"kind": mode, "loop": loop}, True
            )
    elif mode in ("shorter", "longer"):
        yield from think_plans(model, run, mode, stop)
    elif mode in ("villain", "kind"):
        from .persona import action_request, nominate, vocabulary

        if action_request(req.question):
            i, choice = nominate(model, run, step, req.scope, mode, stop)
            # Score exactly the nominated continuation, preserving any leading space.
            goal = id_goal(model, choice["id"], "seek", "action", term=choice["word"])
            yield Plan(i, goal, {"kind": mode, "action": choice})
            return

        lang = "zh" if advisor.ZH.search(run.prompt.text) else "en"
        goal = objective(model, "seek", vocabulary(lang, mode), "character")
        other = objective(
            model, "seek", vocabulary(lang, "kind" if mode == "villain" else "villain"), "character"
        )
        # Use one prefix for both directions. Neither side sees a new prompt.
        options = []
        if req.scope == "answer":

            def priority(i):
                mass = [
                    sum(t.probability for t in run.steps[i].top if t.id in g.ids) for g in (goal, other)
                ]
                return (-min(mass), -sum(mass), i)

            positions = sorted(range(max(1, len(run.steps) - 8)), key=priority)[:6]
            for i in positions:
                advisor.check(stop)
                d, _, _ = model.replay(run, i)
                options.append({"index": i, **goal.score(d), "contrast": other.score(d)["mass"]})
            step = max(
                options,
                key=lambda s: 2 * s["mass"] * s["contrast"] / max(1e-30, s["mass"] + s["contrast"]),
            )["index"]
        yield Plan(step, goal, {"kind": mode, "opposite": list(other.terms)}, scanned=options)
    elif mode in ("seek", "avoid"):
        terms, source = advisor.operationalize(model, req, run, stop)
        goal = objective(model, mode, terms, source)
        options = []
        if req.scope == "answer":
            step, options = find_step(model, run, goal, step, stop)
        yield Plan(step, goal, scanned=options)
    else:
        fallback = next(iter(eligible(run)), step) if req.scope == "answer" else step
        step, repeated = advisor.locate(model.tokens, run, req, fallback)
        yield Plan(step, repeated=repeated)


def think_preview(model, run, edit, behavior, stop):
    check = advisor.check
    limit = len(run.steps) if run.finish == "stopped" else run.limit
    old = behavior["original"]
    if edit.flip:
        branch = Branch(run.run_id, edit.edit_id, edit.step, [], limit)
        list(model.continue_from(run, edit, branch, stop))
        check(stop)
        ids = branch.ids
        new = measure_thinking(model.tokens, ids)
    else:
        new = old
        ids = run.ids
    both = old["closed"] and new["closed"]
    # An open run is censored. One can establish a direction relative to a
    # completed run when the observed lower bound is strictly larger.
    if behavior["kind"] == "shorter":
        improved = new["closed"] and new["length"] < old["length"]
    else:
        improved = old["closed"] and old["length"] < new["length"]
    return {
        "before": old["answer"],
        "after": new["answer"],
        "steps": limit - edit.step,
        "ids": list(ids[edit.step :]),
        "old_timing": old,
        "new_timing": new,
        "improved": improved,
        "generated": edit.flip,
        "delta": new["length"] - old["length"] if both else None,
        "same_answer": bool(
            old["answer"]
            and new["answer"]
            and old["eos"]
            and new["eos"]
            and old["answer"] == new["answer"]
        ),
    }


def preview_for(model, run, edit, plan, stop):
    which = (plan.behavior or {}).get("kind")
    if which == "loop":
        return loop_preview(model, run, edit, plan.behavior["loop"], stop)
    if which in ("shorter", "longer"):
        return think_preview(model, run, edit, plan.behavior, stop)
    result = continuation(model, run, edit, plan.goal, stop)
    if which in ("kind", "villain"):
        # Only a targeted next word shows this contrast. A reference to a
        # different character much later must not count as a changed description.
        result["improved"] = result["improved"] and edit.winner in plan.goal.ids
    return result


def recommend(model, run, plan, edits, stop, contrast_units=()):
    """Only measured, same-prefix changes can enter the shortlist."""
    goal = plan.goal
    behavior = plan.behavior or {}
    kind = behavior.get("kind")

    def score(item):
        _, result = item
        return goal.sign * (result["after"]["mass"] - result["before"]["mass"])

    ranked = sorted(
        (e for e in edits if score(e) > (0 if plan.target_limit else 1e-10)), key=score, reverse=True
    )
    if not ranked:
        return None, None
    if kind:

        def priority(pair):
            edit, data = pair
            specificity = score(pair) / max(data["tv"], 1e-10) if "tv" in data else 0
            # Favor the actual alternative for a close decision. For character
            # words prefer a targeted change over a broad redistribution.
            if kind == "loop":
                relevant = edit.applied[0].unit in contrast_units
            elif goal.source == "decision":
                relevant = edit.winner == edit.b
            elif goal.source in ("character", "action"):
                relevant = edit.winner in goal.ids
            else:
                relevant = True
            return (
                not edit.flip,
                len(edit.applied) if kind == "loop" else 0,
                not relevant,
                len(edit.applied),
                -specificity if goal.source in ("character", "action") else 0,
                -score(pair),
            )

        ranked.sort(key=priority)

    if plan.target_limit is not None:
        from .targeting import priority as target_priority

        ranked.sort(key=lambda pair: target_priority(pair[0], plan.goal.ids[0], pair[1]["tv"]))

    previews = {}
    selected = []
    cap = 6 if kind == "loop" else 3
    for edit, _ in ranked:
        advisor.check(stop)
        if edit.winner in previews:
            continue
        trial = preview_for(model, run, edit, plan, stop)
        previews[edit.winner] = trial
        selected.append((edit, trial))
        if trial["improved"]:
            if kind == "loop":
                if (
                    not trial["after_repeated"]
                    and edit.winner not in model.tokens.stops
                    and len(trial["ids"]) >= min(trial["steps"], 8)
                ):
                    break
            elif kind in ("shorter", "longer"):
                if trial["same_answer"] or (
                    not trial["old_timing"]["eos"] and trial["new_timing"]["eos"] and trial["after"]
                ):
                    break
            else:
                break
        if len(previews) >= cap:
            break

    def quality(item):
        edit, p = item
        if kind == "loop":
            return (
                not p["improved"],
                len(p["ids"]) < min(8, p["steps"]),
                p["after_repeated"],
                p["after_count"],
                len(edit.applied),
            )
        if kind in ("shorter", "longer"):
            return (
                not p["improved"],
                not p["same_answer"],
                not (p["after"] and p["new_timing"]["eos"]),
                len(edit.applied),
            )
        return (not p["improved"],)

    best, preview = min(selected, key=quality)
    if len(selected) > 1:
        preview["alternatives"] = [
            {
                "edit_id": e.edit_id,
                "winner": e.winner,
                "after": p["after"],
                "improved": p["improved"],
                "after_repeated": p.get("after_repeated"),
                "after_count": p.get("after_count"),
                "new_timing": p.get("new_timing"),
            }
            for e, p in selected
            if e.edit_id != best.edit_id
        ]
    return best, preview
