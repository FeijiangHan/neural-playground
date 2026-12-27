"""Measure the first generated end-of-thinking marker in native Qwen thinking mode."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tokens import Tokens

OPEN_ID = 248068
CLOSE_ID = 248069


def measure_thinking(tokens: "Tokens", ids: Sequence[int]) -> dict:
    """Count generated tokens before the first close. An open count is a lower bound.

    Pass only generated IDs from a native thinking-mode run. The template supplies
    the opening tag and first newline. Exclude the closing tag and EOS from both
    counts, but include the generated whitespace around the boundary.
    """
    end = next((i for i, token in enumerate(ids) if token in tokens.stops), len(ids))
    close = next((i for i in range(end) if ids[i] == CLOSE_ID), None)
    start = close + 1 if close is not None else None
    return {
        "length": end if close is None else close,
        "closed": close is not None,
        "close_step": close,
        "answer_start": start,
        "answer_tokens": 0 if start is None else end - start,
        "answer": "" if start is None else tokens.visible(ids[start:end]).strip(),
        "eos": end < len(ids),
    }


def follow(model, run, study, edit, send, stop):
    """Continue both paths outside the budget. Keep the original run and branch untouched."""
    from .advisor import Cancelled, check
    from .domain import MAX_INPUT, MAX_NEW, Branch, Change, Conflict

    if run.prompt.mode != "think" or "original" not in (study.plan.behavior or {}):
        raise ValueError("Use this check with a measured thinking-length experiment.")
    budget = run.limit if run.finish != "stopped" else len(run.steps)
    limit = min(320, MAX_INPUT + MAX_NEW - len(run.prompt.ids))
    if limit <= budget:
        raise ValueError("No room to extend this run within the prefix limit.")

    def advance(phase, seed):
        ids = list(seed)
        send("progress", phase=phase, count=len(ids), limit=limit)
        while len(ids) < limit and ids[-1] not in model.tokens.stops:
            check(stop)
            scores, _ = model.forward(run.prompt.ids + tuple(ids))
            ids.append(scores.winner)
            if len(ids) % 4 == 0:
                send("progress", phase=phase, count=len(ids), limit=limit)
        return ids

    try:
        check(stop)
        changes = tuple(Change(a.unit, a.gain) for a in edit.applied)
        fresh = model.intervene(run, edit.step, changes, edit.b)
        if fresh.winner != edit.winner or abs(fresh.margin_after - edit.margin_after) > 1e-4:
            raise Conflict("The earlier experiment did not reproduce.")
        branch = Branch(run.run_id, fresh.edit_id, edit.step, [], budget)
        for i, _ in model.continue_from(run, fresh, branch, stop):
            if i % 4 == 3:
                send("progress", phase="check", count=i + 1, limit=budget)
        check(stop)
        before = advance("baseline", run.ids)
        after = advance("branch", branch.ids) if fresh.flip else list(before)
        check(stop)
        send(
            "follow_result",
            study_id=study.study_id,
            source_edit=edit.edit_id,
            limit=limit,
            budget=budget,
            old_ids=before,
            new_ids=after,
            original=measure_thinking(model.tokens, before),
            edited=measure_thinking(model.tokens, after),
        )
        send("done", finish="complete")
    except Cancelled:
        send("done", finish="stopped")
