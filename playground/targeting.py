"""Search for a sparse, one-step change that makes a particular next token win.

Every scored point is a full intervention. Neither the objective nor the analyst
enters the generation prefix. Keep the winner check separate from the text check.
"""

import re

import numpy as np

from . import advisor, checks
from .behavior import Plan
from .domain import Change
from .search import shortlist, target_slopes
from .steering import Goal, find_step, objective


def requested_pair(question):
    """A quoted replacement or a short arrow expression names both ends of an edit."""
    pairs = list(advisor.QUOTED.finditer(question))
    if len(pairs) == 2:
        between = question[pairs[0].end() : pairs[1].start()].strip()
        if re.fullmatch(
            r"(?:to|into|with|->|→|=>|变(?:为|成)|改(?:为|成)|换(?:为|成)|替换(?:为|成))",
            between,
            re.IGNORECASE,
        ):
            return tuple((p[1] or p[2]).strip() for p in pairs)
    match = re.fullmatch(r"\s*([^\s\"“”]{1,48}?)\s*(?:->|→|=>)\s*([^\s\"“”]{1,48})\s*", question)
    return match.groups() if match else None


def literal_plan(model, run, req, mode, stop):
    pair = requested_pair(req.question) if mode == "seek" and not req.targets else None
    quotes = advisor.quoted(req.question)
    step = req.step
    repeated = False
    scanned = []
    if req.targets:
        if len(req.targets) != 1:
            return None
        term = req.targets[0].strip()
    elif pair:
        first, term = pair
        positions = [g["start"] for g in model.tokens.groups(run.ids) if g["text"].strip() == first]
        if not positions:
            raise ValueError("Select the exact original piece, then enter just the new word.")
        if step not in positions:
            if len(positions) > 1:
                raise ValueError("That piece occurs more than once. Select the occurrence to edit.")
            step = positions[0]
        repeated = len(positions) > 1
    elif mode != "seek":
        return None
    elif len(quotes) == 1:
        term = quotes[0].strip()
    elif re.fullmatch(r"[\u3400-\u9fff]{1,8}|[A-Za-z0-9_.+-]{1,48}", req.question.strip()):
        term = req.question.strip()
    else:
        return None
    if not term:
        raise ValueError("Enter a readable target.")
    goal = objective(model, "seek", [term], "replacement")
    if req.scope == "answer" and mode == "seek" and not pair:
        step, scanned = find_step(model, run, goal, step, stop)
    suffix = model.tokens.visible(run.ids[step:])
    if checks.matches_start(suffix, term, run.finish == "eos"):
        raise ValueError(
            "This position already starts with the requested text. Select a different piece."
        )
    # Preserve the original word boundary, e.g. the token after I is usually ' hate'.
    spaced = run.steps[step].top[0].text.startswith(" ")
    piece = min(goal.pieces, key=lambda p: (p["text"].startswith(" ") != spaced, p["partial"]))
    if piece["id"] == run.ids[step]:
        raise ValueError("The first token already matches. Select the first different piece.")
    exact = Goal("seek", (term,), (piece["id"],), [piece], "replacement")
    return Plan(step, exact, repeated=repeated, scanned=scanned, target_limit=req.target_limit)


def rank_units(slopes, sizes, count=6):
    """Keep both the largest slopes and strong directions from smaller writes."""
    scaled = {k: g / np.sqrt(np.maximum(sizes[k], 1e-9)) for k, g in slopes.items()}

    def top(scores, n):
        items = sorted(shortlist(scores, n), key=lambda x: -x[0])
        return [u for v, u in items[:n] if v > 0]

    return list(dict.fromkeys(top(slopes, count // 2) + top(scaled, count)))


def target_score(edit, token):
    return next(t for t in edit.after if t.id == token)


def win(edit, token, margin=0.0):
    return edit.winner == token and edit.after[0].logit - edit.after[1].logit >= margin


def priority(edit, token, tv=None):
    """Prefer a stable hit with fewer and smaller changes. Otherwise report progress."""
    if edit.winner != token:
        return (2, -target_score(edit, token).probability)
    from .balance import cost

    distance = sum((x.gain - 1) ** 2 for x in edit.applied) ** 0.5
    return (
        0 if win(edit, token, 0.1) else 1,
        len(edit.applied),
        distance if tv is None else cost(distance, tv),
        -edit.after[0].probability,
    )


def refine(model, run, plan, results, measure, stop):
    """Greedily add at most four channels, then try dropping and attenuating them."""
    token = plan.goal.ids[0]
    seen = {}

    def recipe(edit):
        return tuple(Change(x.unit, x.gain) for x in edit.applied)

    for edit, _ in results:
        seen[recipe(edit)] = edit

    def test(changes, reason):
        advisor.check(stop)
        if changes not in seen:
            seen[changes] = measure(changes, reason)
        return seen[changes]

    def best():
        return min(seen.values(), key=lambda e: priority(e, token))

    # Each stage restarts at the unedited prefix. Lower ceilings can find
    # very different paths, even when the second search allows larger gains.
    for ceiling in sorted({min(plan.target_limit, 6.0), plan.target_limit}):
        if win(best(), token) or ceiling <= 1.5:
            break
        changes = ()
        for i in range(4):
            advisor.check(stop)
            slopes, sizes = target_slopes(model, run, plan.step, token, changes)
            candidates = []
            for u in rank_units(slopes, sizes):
                slope = float(slopes[u.layer, u.kind][u.channel])
                # Three local log-probability step sizes are proposals, never predictions.
                gains = sorted(
                    {min(ceiling, round(1 + amount / max(slope, 1e-6), 3)) for amount in (3, 8, 20)}
                )
                for gain in gains:
                    if gain <= 1:
                        continue
                    edit = test((*changes, Change(u, gain)), f"adaptive · round {i + 1}")
                    candidates.append(edit)
            if not candidates or any(win(e, token) for e in candidates):
                break
            leader = max(candidates, key=lambda e: target_score(e, token).probability)
            changes = recipe(leader)

    candidate = best()
    if not win(candidate, token):
        return
    changes = recipe(candidate)
    for change in changes:
        reduced = tuple(c for c in changes if c != change)
        if reduced and win(test(reduced, "drop one"), token, 0.1):
            changes = reduced
    # A local bracket, not a monotonicity assumption or a global minimum.
    lo, hi = 0.0, 1.0
    for _ in range(6):
        f = (lo + hi) / 2
        reduced = tuple(
            Change(c.unit, min(plan.target_limit, round(1 + (c.gain - 1) * f, 5))) for c in changes
        )
        if win(test(reduced, "ease gains"), token, 0.1):
            hi = f
        else:
            lo = f

    from .balance import balance

    def measured_best():
        return min(results, key=lambda pair: priority(pair[0], token, pair[1]["tv"]))[0]

    balance(model, run, plan, measured_best, test, stop)
