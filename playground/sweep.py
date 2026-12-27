"""Test the same gains independently at every prefix in a selected interval."""

from .advisor import Cancelled, check
from .domain import Change, Conflict
from .thinking import CLOSE_ID


def interval(run, plan):
    behavior = plan.behavior or {}
    if behavior.get("loop"):
        loop = behavior["loop"]
        return loop["start"], loop["end"], "copy"
    if behavior.get("original"):
        old = behavior["original"]
        return 0, old["length"] + int(old["closed"]), "close"
    return 0, len(run.steps), "goal" if plan.goal else "token"


def sweep(model, run, study, source, send, stop):
    """Each row uses a clean and an edited forward. An edited winner never enters a later row."""
    changes = tuple(Change(a.unit, a.gain) for a in source.applied)
    plan = study.plan
    start, end, basis = interval(run, plan)
    if not 0 <= start <= source.step < end <= len(run.steps):
        raise Conflict("The sweep no longer contains the selected step.")
    identity = {"study_id": study.study_id, "source_edit": source.edit_id}
    try:
        check(stop)
        send("sweep_start", **identity, start=start, end=end, basis=basis)
        for i in range(start, end):
            check(stop)
            original = run.steps[i].token_id

            def probability(dist, token=original):
                if basis == "goal":
                    return plan.goal.score(dist)["mass"]
                idx = token if basis == "copy" else CLOSE_ID if basis == "close" else source.a
                return float(dist.probs[idx])

            scores = {}

            def observe(before, after, out=scores, score=probability):
                out.update(before=score(before), after=score(after))

            edit = model.intervene(
                run, i, changes, source.b if i == source.step else None, observe=observe
            )
            if i == source.step and (
                source.winner != edit.winner or abs(source.margin_after - edit.margin_after) > 1e-4
            ):
                raise Conflict("The original edit did not reproduce at this step.")
            point = {
                "step": i,
                "position": edit.position,
                "a": edit.a,
                "winner": edit.winner,
                "rival": edit.b,
                "text": model.tokens.text(edit.a),
                "new_text": model.tokens.text(edit.winner),
                "margin_after": edit.margin_after,
                "error": edit.replay_error,
                "values": [a.baseline_value for a in edit.applied],
                "hits": [a.hits for a in edit.applied],
                **scores,
            }
            send("sweep_point", **identity, point=point)
        check(stop)
        send("done", finish="complete")
    except Cancelled:
        send("done", finish="stopped")
