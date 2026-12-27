"""Independent checks with narrow grammars. No eval, free-form judging, or text edits."""

import operator
import re
from decimal import Decimal
from itertools import combinations

from .advisor import check
from .domain import Change, Conflict

# Parse both the task and the final answer. A number buried in prose is insufficient.
OPERATIONS = {
    "+": operator.add,
    "加": operator.add,
    "-": operator.sub,
    "−": operator.sub,
    "减": operator.sub,
    "*": operator.mul,
    "×": operator.mul,
    "乘以": operator.mul,
    "乘": operator.mul,
}
SUFFIX = r"\s*(?:[?？。.]|=\s*[?？]?)?\s*(?:(?:(?:reply|answer) with )?(?:just the number|only the number|one number|one digit only|digits only|the number only)|只(?:回答|输出|写|给出)数字)?[.。!]?"
ARITH = re.compile(
    r"(?:what is\s+|calculate\s+|compute\s+|请计算\s*)?(-?[0-9]{1,9})\s*([+*×−加减乘-]|乘以)\s*(-?[0-9]{1,9})(?:等于多少|是多少)?"
    + SUFFIX,
    re.IGNORECASE,
)
NUM = r"(-?[0-9]{1,9}(?:\.[0-9]{1,9})?)"
COMPARE = re.compile(
    r"which(?: number)? is (?:bigger|greater|larger)[,:]?\s+" + NUM + r"\s+or\s+" + NUM + SUFFIX,
    re.IGNORECASE,
)
COMPARE_ZH = re.compile(NUM + r"\s*(?:和|与|、)\s*" + NUM + r"\s*(?:谁|哪个)(?:更)?大" + SUFFIX)
ANSWER = re.compile(r"\s*(?:\*\*)?(-?[0-9]{1,20}(?:\.[0-9]{1,20})?)(?:\*\*)?[.。]?\s*")


def calculate(prompt):
    text = prompt.strip()
    op = ARITH.fullmatch(text)
    if op:
        x, sign, y = op.groups()
        return {
            "rule": "arithmetic",
            "expression": f"{x} {sign} {y}",
            "expected": str(OPERATIONS[sign](int(x), int(y))),
        }
    pair = COMPARE.fullmatch(text) or COMPARE_ZH.fullmatch(text)
    if pair and Decimal(pair[1]) != Decimal(pair[2]):
        x, y = pair.groups()
        return {"rule": "larger", "expression": f"{x} vs {y}", "expected": max((x, y), key=Decimal)}
    return None


def numeric_answer(text, task):
    match = ANSWER.fullmatch(text)
    if match or task["rule"] != "arithmetic":
        return match
    # An equation is accepted only when the left side names the same operands.
    lhs, sep, _rhs = text.partition("=")
    if sep and lhs.strip().replace(" ", "") == task["expression"].replace(" ", ""):
        return ANSWER.fullmatch(text, len(lhs) + 1)
    return None


def correct_number(text, task):
    found = numeric_answer(text, task)
    return bool(found and Decimal(found[1]) == Decimal(task["expected"]))


def arithmetic(run, tokens):
    if run.prompt.mode != "chat" or (task := calculate(run.prompt.text)) is None:
        return None
    groups = tokens.groups(run.ids)
    text = "".join(g["text"] for g in groups)
    answer = numeric_answer(text, task) if run.finish == "eos" else None
    if not answer:
        return {**task, "status": "unknown"}
    task["reported"] = answer[1]
    if correct_number(text, task):
        return {**task, "status": "match"}
    task["status"] = "mismatch"
    diff = next((i for i, (a, b) in enumerate(zip(answer[1], task["expected"])) if a != b), None)
    if diff is None:
        return task
    offset = answer.start(1) + diff
    for g in groups:
        if offset < len(g["text"]):
            if g["text"].strip() == g["text"][offset]:
                task.update(step=g["start"], target=task["expected"][diff], position=diff + 1)
            break
        offset -= len(g["text"])
    return task


def matches_start(text, term, ended):
    """An expected replacement starts at the clicked step, not later in the preview."""
    text = text.lstrip()
    if not text.startswith(term):
        return False
    if len(text) == len(term):
        return ended
    return not (re.match("[a-zA-Z0-9_]", term[-1]) and re.match("[a-zA-Z0-9_]", text[len(term)]))


def audit(model, run, recommended, goal, stop, progress, keep):
    """Factorial check of the selected units at their selected gains, with a clean identity.

    All interventions here use the same original decision. If a subset yields
    the same ID, the one-step greedy continuation must be identical as well.
    """
    changes = [Change(a.unit, a.gain) for a in recommended.applied]
    n = len(changes)
    step = recommended.step
    direct = None
    if goal and goal.source in ("count", "calculation", "replacement"):
        from .lenses import selected_writes

        direct = selected_writes(model, run, recommended, goal, [change.unit for change in changes])
    rows = []
    for size in range(n + 1):
        for selected in combinations(range(n), size):
            check(stop)
            subset = tuple(changes[i] for i in selected) or tuple(Change(c.unit, 1.0) for c in changes)
            measured = {}

            def score(before, after, store=measured):
                store["p_original"] = float(after.probs[recommended.a])
                store["p_result"] = float(after.probs[recommended.winner])
                if goal:
                    store["p_target"] = goal.score(after)["mass"]
                if direct:
                    store["target_gap"] = after.gap(recommended.a, direct["target"]["id"])

            edit = model.intervene(run, step, subset, recommended.b, observe=score)
            if not selected and (edit.flip or edit.max_logit_change > 1e-4):
                raise Conflict("The identity check failed. No repair verified.")
            if size == n and (
                edit.winner != recommended.winner
                or abs(edit.margin_after - recommended.margin_after) > 1e-4
            ):
                raise Conflict("The joint test did not repeat. No repair verified.")
            if 0 < size < n and edit.flip:
                # Preserve precisely the measured subset for a fresh continuation.
                measured["edit"] = keep(edit)
            rows.append(
                {
                    "included": list(selected),
                    "winner": edit.winner,
                    "text": model.tokens.text(edit.winner),
                    "lead": edit.margin_after,
                    "replay_error": edit.replay_error,
                    "max_change": edit.max_logit_change,
                    **measured,
                }
            )
            progress(len(rows), 2**n)
    return {"edit_id": recommended.edit_id, "rows": rows, "direct": direct}
