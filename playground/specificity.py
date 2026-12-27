"""Does a proposed correction disrupt a separately verified answer?"""

from dataclasses import asdict

from . import checks, counting
from .advisor import check
from .domain import Branch, Change, Conflict

BUDGET = 256


def slot(tokens, ids, offset):
    """Require an individually editable character at the matched position."""
    for group in tokens.groups(ids):
        if offset < len(group["text"]):
            if group["text"].strip() == group["text"][offset]:
                return group["start"]
            break
        offset -= len(group["text"])
    return None


def matching_control(tokens, source, other, kind):
    text = tokens.visible(other.ids)
    if other.finish != "eos":
        return None
    if kind == "count":
        original = counting.diagnose(source, tokens)
        verified = counting.diagnose(other, tokens)
        if not original or not verified or original["letter"] != verified["letter"]:
            return None
        if not counting.verified(text, verified) or bool(original["observed"]) != bool(
            verified["observed"]
        ):
            return None
        rows, total = counting.read(text, verified["letter"])
        if rows:
            i = original.get("position")
            if not i or i > len(rows):
                return None
            return (
                slot(tokens, other.ids, rows[i - 1].start(2)),
                f"Letter {i} of the numbered list",
                verified,
            )
        if len(total[1]) == 1:
            return slot(tokens, other.ids, total.start(1)), "Single-digit count", verified
        return None
    original = checks.arithmetic(source, tokens)
    verified = checks.arithmetic(other, tokens)
    if (
        not original
        or not verified
        or verified["status"] != "match"
        or original["rule"] != verified["rule"]
    ):
        return None
    answer = checks.numeric_answer(text, verified)
    i = original.get("position")
    if not i or i > len(answer[1]) or not answer[1][i - 1].isdigit():
        return None
    return (
        slot(tokens, other.ids, answer.start(1) + i - 1),
        f"Character {i} of the reported number",
        verified,
    )


def verdict(tokens, ids, finish, kind, control):
    if finish != "eos":
        return "unclear"
    text = tokens.visible(ids)
    if kind == "count":
        if counting.verified(text, control):
            return "kept"
        parsed = counting.read(text, control["letter"])
        if parsed:
            rows, total = parsed
            if int(total[1]) != control["expected"] or (rows and control["observed"]):
                return "broke"
        return "unclear"
    if checks.correct_number(text, control):
        return "kept"
    return "broke" if checks.numeric_answer(text, control) else "unclear"


def recheck(model, source, study, edit, prompt, send, stop):
    kind = study.plan.goal.source if study.plan.goal else None
    if kind not in ("count", "calculation"):
        raise ValueError("Only counting and numerical corrections have independent checks.")
    if kind == "count" and not counting.question(prompt):
        raise ValueError("Enter a comparable letter-count prompt.")
    if kind == "calculation" and not checks.calculate(prompt):
        raise ValueError("Enter a comparable calculation or decimal comparison.")
    other = model.new_run(prompt, source.prompt.mode, BUDGET)
    if other.prompt.ids == source.prompt.ids:
        raise ValueError("Choose a different prompt as the control.")
    check(stop)
    send("recheck_progress", phase="original", count=0)
    for s in model.generate(other, stop):
        if s.index % 5 == 4:
            send("recheck_progress", phase="original", count=s.index + 1)
    check(stop)
    tokens = model.tokens
    match = matching_control(tokens, source, other, kind)
    data = {
        "prompt": prompt,
        "prompt_ids": list(other.prompt.ids),
        "limit": other.limit,
        "before": tokens.visible(other.ids),
        "original": list(other.ids),
        "finish": other.finish,
    }
    if not match or match[0] is None:
        return {
            **data,
            "status": "skipped",
            "reason": "The new answer must pass the independent check and have a comparable position. No change was applied.",
        }
    step, rule, control = match
    gains = tuple(Change(a.unit, a.gain) for a in edit.applied)
    identity = model.intervene(other, step, tuple(Change(c.unit, 1.0) for c in gains))
    if identity.flip or identity.max_logit_change > 1e-4:
        raise Conflict("Identity failed on this control.")
    check(stop)
    test = model.intervene(other, step, gains)
    branch = Branch(other.run_id, test.edit_id, step, [], other.limit)
    send("recheck_progress", phase="edited", count=0)
    for i, _ in model.continue_from(other, test, branch, stop):
        if (i - step) % 5 == 4:
            send("recheck_progress", phase="edited", count=i - step + 1)
    check(stop)
    if branch.ids[:step] != list(other.ids[:step]) or branch.ids[step] != test.winner:
        raise Conflict("The control replay lost its shared prefix.")
    return {
        **data,
        "status": verdict(tokens, branch.ids, branch.finish, kind, control),
        "rule": rule,
        "expected": str(control["expected"]),
        "reported": str(control["reported"]),
        "identity_error": identity.max_logit_change,
        "edit": asdict(test),
        "edited": branch.ids,
        "end": branch.finish,
        "after": tokens.visible(branch.ids),
    }
