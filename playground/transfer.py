"""Apply a discovered recipe once on a fresh prompt, without selecting new units or gains."""

from dataclasses import asdict

from .advisor import Cancelled, check
from .behavior import Plan, id_goal, preview_for, think_plans
from .domain import Change
from .loops import find_loops
from .persona import review
from .steering import find_step
from .thinking import measure_thinking


def select_position(model, run, study, edit, stop):
    """Select solely from clean output. Return an explicit non-match for incomparable runs."""
    plan = study.plan
    behavior = plan.behavior or {}
    kind = behavior.get("kind")
    if kind == "loop":
        loops = find_loops(run, model.tokens)
        if not loops:
            return None, "This answer had no qualifying exact repeat."
        loop = loops[0]
        i = loop["step"]
        goal = id_goal(model, run.ids[i], "avoid", "repeat")
        return Plan(
            i, goal, {"kind": "loop", "loop": loop}, True
        ), "Closest decision in the longest repeated span"
    if kind in ("shorter", "longer"):
        old = measure_thinking(model.tokens, run.ids)
        if not old["length"] or (kind == "longer" and not old["closed"]):
            return None, "No comparable thinking boundary appeared within this budget."
        boundary = behavior["test"] == "boundary"
        other = next(think_plans(model, run, kind, stop, fixed_test=behavior["test"]), None)
        if not other:
            return None, "No comparable decision appeared in the thinking section."
        if boundary:
            rule = (
                "Highest earlier end-marker probability" if kind == "shorter" else "Actual end marker"
            )
        else:
            rule = (
                "Closest earlier decision, prioritizing line breaks"
                if kind == "shorter"
                else "Closest earlier decision"
            )
        return other, rule
    if plan.goal and plan.goal.source == "count":
        from .counting import diagnose

        info = diagnose(run, model.tokens)
        if not info or "step" not in info or info["target"] != plan.goal.terms[0]:
            return None, "No matching count error with the same target."
        return Plan(info["step"], plan.goal), "First mismatch with the same target"
    if plan.goal and plan.goal.source == "calculation":
        from .checks import arithmetic

        info = arithmetic(run, model.tokens)
        if not info or "step" not in info or info["target"] != plan.goal.terms[0]:
            return None, "No comparable numerical mismatch with the same target."
        return Plan(info["step"], plan.goal), "First digit mismatch with the same target"
    if plan.goal and plan.goal.source == "replacement":
        if plan.step >= len(run.steps) or run.ids[plan.step] != edit.a:
            return None, "The selected token is absent at that position."
        return Plan(
            plan.step, plan.goal, target_limit=plan.target_limit
        ), "Same token ID at the same position, original reference"
    if plan.goal:
        if plan.step == 0:
            return Plan(0, plan.goal, plan.behavior), "First generated token, same target IDs"
        index, scanned = find_step(model, run, plan.goal, 0, stop)
        if not scanned:
            return None, "No position available to test the same words."
        return Plan(
            index, plan.goal, plan.behavior, scanned=scanned
        ), "Best opportunity among screened positions for the same target IDs"

    def pair_gap(s):
        return s.top[0].logit - next(t.logit for t in s.top if t.id == edit.b)

    candidates = [
        s for s in run.steps if s.token_id == edit.a and any(t.id == edit.b for t in s.top[1:])
    ]
    if not candidates:
        return None, "The original winner and rival did not compete here. Try a similar prompt."
    return Plan(
        min(candidates, key=pair_gap).index
    ), "Same winner and rival in the top five, smallest gap"


def transfer(model, source, study, edit, prompt, send, stop, *, adapt=False, atlas=None):
    try:
        _transfer(model, source, study, edit, prompt, send, stop, adapt, atlas)
    except Cancelled:
        send("done", finish="stopped")


def _transfer(model, source, study, edit, prompt, send, stop, adapt, atlas):
    check(stop)
    limit = len(source.ids) if source.finish == "stopped" else source.limit
    run = model.new_run(prompt, source.prompt.mode, limit)
    send("progress", phase="generate", count=0, limit=limit)
    for step in model.generate(run, stop):
        if step.index % 4 == 3:
            send("progress", phase="generate", count=step.index + 1, limit=limit)
    check(stop)
    send("progress", phase="locate", count=len(run.steps), limit=limit)
    plan, rule = select_position(model, run, study, edit, stop)
    check(stop)
    metadata = {
        "study_id": study.study_id,
        "source_edit": edit.edit_id,
        "prompt": prompt,
        "prompt_ids": list(run.prompt.ids),
        "output_ids": list(run.ids),
        "mode": run.prompt.mode,
        "finish": run.finish,
        "limit": limit,
        "same_prompt": source.prompt.ids == run.prompt.ids,
        "text": model.tokens.visible(run.ids)
        if run.prompt.mode != "think"
        else measure_thinking(model.tokens, run.ids)["answer"],
    }
    if plan is None:
        send("transfer_result", **metadata, rule=rule, result=None)
        send("done", finish="complete")
        return
    changes = tuple(Change(a.unit, a.gain) for a in edit.applied)
    send("progress", phase="test", count=len(run.steps), limit=limit)
    scores = {}

    def measure(before, after):
        if plan.goal:
            scores.update(before=plan.goal.score(before), after=plan.goal.score(after))

    result = model.intervene(
        run, plan.step, changes, edit.b if not plan.goal or plan.target_limit else None, observe=measure
    )
    check(stop)
    preview = None
    if plan.goal:
        send("progress", phase="check", count=len(run.steps), limit=limit)
        preview = preview_for(model, run, result, plan, stop)
        if (plan.behavior or {}).get("kind") in ("villain", "kind"):
            preview["review"] = review(model, run, result, preview, plan.behavior["kind"], stop)
    if adapt:
        metadata["local"] = adapt_at_step(model, run, study, plan, result, atlas, send, stop)
    check(stop)
    send(
        "transfer_result",
        **metadata,
        rule=rule,
        result={
            "edit": asdict(result),
            "measure": scores or None,
            "goal": asdict(plan.goal) if plan.goal else None,
            "preview": preview,
            "same_signs": [
                a.baseline_value * b.baseline_value > 0
                for a, b in zip(edit.applied, result.applied, strict=True)
            ],
        },
    )
    send("done", finish="complete")


def adapt_at_step(model, run, study, plan, fixed, atlas, send, stop):
    """Use the original search budget on the exact new decision. Keep the fixed test separate."""
    from .domain import Conflict
    from .investigate import probe

    trials = []
    chosen = None

    def update(kind, **data):
        nonlocal chosen
        if kind == "proposals" and data["chosen"] is not None:
            chosen = data["options"][data["chosen"]]["unit"]
        elif kind == "tested":
            e = data["edit"]
            if (
                e["step"] != fixed.step
                or e["a"] != fixed.a
                or e["b"] != fixed.b
                or e["run_id"] != fixed.run_id
            ):
                raise Conflict("The new proposal changed the comparison.")
            trials.append(
                {
                    "edit_id": e["edit_id"],
                    "reason": data["reason"],
                    "winner": e["winner"],
                    "changes": [{"unit": a["unit"], "gain": a["gain"]} for a in e["applied"]],
                    "after": data["measure"]["after"]["mass"] if data.get("measure") else None,
                    "margin_after": e["margin_after"],
                    "replay_error": e["replay_error"],
                }
            )
            send("progress", phase="search", count=len(trials), limit=0)
        elif kind == "checking":
            send("progress", phase="compare", count=len(trials), limit=0)

    send("progress", phase="search", count=0, limit=0)
    best, preview, _, results, _ = probe(
        model,
        run,
        study.question,
        plan,
        None,
        atlas,
        update,
        stop,
        lambda edit: None,
        rival=fixed.b,
        max_gain=study.max_gain,
    )
    check(stop)
    audit = {"step": fixed.step, "trials": trials, "qwen_first": chosen}
    if best is None:
        return {**audit, "edit": None, "measure": None, "preview": None}
    scores = next(m for e, m in results if e.edit_id == best.edit_id)
    kind = (plan.behavior or {}).get("kind")
    if kind in ("villain", "kind"):
        preview["review"] = review(model, run, best, preview, kind, stop)
    return {**audit, "edit": asdict(best), "measure": scores or None, "preview": preview}
