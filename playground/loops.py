"""Find contiguous repeats in generated IDs and measure an edit on its own continuation."""

from collections.abc import Sequence
from dataclasses import asdict

import numpy as np

from .advisor import check
from .domain import Branch, Change, Conflict, Edit, Run
from .search import sensitivities, shortlist
from .tokens import Tokens


def _periods(ids: Sequence[int], tokens: Tokens):
    """Yield maximal tandem repeats. A period may cross a tokenized word boundary."""
    n = len(ids)
    accepted = []
    # One scan per lag gives at most n² comparisons.
    for period in range(1, n // 2 + 1):
        start = 0
        for i in range(period, n + 1):
            if i < n and ids[i] not in tokens.special and ids[i] == ids[i - period]:
                continue
            length = i - start
            # Two full cycles with three or more copied IDs. This excludes short
            # natural pairs such as "very very" or two repeated punctuation marks.
            if length >= max(2 * period, period + 3):
                unit = ids[start : start + period]
                # Report "abc" only once for "abcabcabcabc", never also "abcabc".
                if not any(a <= start and i <= b and period % p == 0 for a, b, p in accepted):
                    text = tokens.visible(unit)
                    if text.strip() and "\ufffd" not in text:
                        accepted.append((start, i, period))
                        yield start, i, period
            start = i - period + 1


def _aligned(ids, tokens, first, last, period):
    # "….\nOnce….\nOnce….\n" looks better as "Once….\n" than "….\nOnce".
    # Rotate only when all reported full cycles still match the exact IDs.
    slack = (last - first) % period

    def preference(i):
        x = tokens.text(ids[i])
        boundary = i == 0 or tokens.text(ids[i - 1]).endswith(("\n", ".", "!", "?", "。", "！", "？"))
        return (
            not bool(x.strip() and "\ufffd" not in x and x.strip()[0].isalnum()),
            not boundary,
            i,
        )

    return min(range(first, first + slack + 1), key=preference)


def find_loops(run: Run, tokens: Tokens) -> list[dict]:
    """Return exact repeated output spans with viable decisions, in presentation order.

    Steps are zero-based. The exclusive end includes complete cycles only. Positions
    skip the first cycle, special IDs, whitespace and incomplete byte fragments.
    """
    ids = run.ids
    found = []
    for first, last, period in _periods(ids, tokens):
        copies = (last - first) // period
        start = _aligned(ids, tokens, first, last, period)
        end = start + period * copies
        unit = ids[start : start + period]
        positions = [
            i
            for i in range(start + period, end)
            if i + 1 < len(ids) and tokens.text(ids[i]).strip() and "\ufffd" not in tokens.text(ids[i])
        ]
        if not positions:
            continue
        positions.sort(key=lambda i: (len(ids) - i < 5, run.steps[i].margin, i))
        step = positions[0]
        found.append(
            {
                "start": start,
                "end": end,
                "period": period,
                "copies": copies,
                "ids": list(unit),
                "pattern": tokens.visible(unit),
                "step": step,
                "positions": positions,
                "token_id": ids[step],
            }
        )
    return sorted(
        found,
        key=lambda row: (
            -(row["copies"] - 1) * row["period"],
            run.steps[row["step"]].margin,
            row["step"],
        ),
    )


def _count(ids, unit):
    """Count nonoverlapping exact instances of a token sequence."""
    total = 0
    i = 0
    while i + len(unit) <= len(ids):
        if ids[i : i + len(unit)] == unit:
            total += 1
            i += len(unit)
        else:
            i += 1
    return total


def _coverage(ids, tokens, step):
    """Return unique repeated offsets relative to the edited decision."""
    covered = set()
    pattern = None
    longest = 0
    for a, b, p in _periods(ids, tokens):
        i = max(a + p, step)
        if b - i > longest:
            longest = b - i
            start = _aligned(ids, tokens, a, b, p)
            pattern = tokens.visible(ids[start : start + p])
        covered.update(range(i - step, b - step))
    return sorted(covered), pattern


def _reused_trigrams(ids, tokens, step):
    """Count steps that complete an earlier three-ID sequence, including nonadjacent uses."""
    seen = set()
    total = 0
    for i in range(2, len(ids)):
        gram = tuple(ids[i - 2 : i + 1])
        if tokens.special.isdisjoint(gram):
            if i >= step and gram in seen:
                total += 1
            seen.add(gram)
    return total


def _first_index(run, tokens, step, loop):
    matching = next(
        (
            row
            for row in find_loops(run, tokens)
            if all(loop.get(key) == row[key] for key in ("start", "end", "period", "ids"))
        ),
        None,
    )
    if not matching or step not in matching["positions"]:
        raise Conflict("Choose a decision in a complete copy of this repeated span.")
    return loop["start"] + (step - loop["start"]) % loop["period"]


def contrast_scores(model, run, loop, step, stop=lambda: False, gradient=None):
    """Estimate which mutes suppress the copied ID more than the first occurrence.

    A positive score needs both a predicted drop in the repeated token's log
    odds and a larger predicted drop than at the first matched offset.
    """
    check(stop)
    first = _first_index(run, model.tokens, step, loop)
    ids = (run.ids[step],)
    if gradient is None:
        gradient = sensitivities(model, run, step, targets=ids)
    check(stop)
    initial = sensitivities(model, run, first, targets=ids)
    check(stop)
    return {k: np.minimum(g, g - initial[k]) for k, g in gradient.items()}


def loop_candidates(model, run, loop, step, stop=lambda: False, gradient=None, per_type=3):
    """Propose individual mutes. Every proposal still requires a measured intervention."""
    scores = contrast_scores(model, run, loop, step, stop, gradient)
    return [
        {"unit": asdict(u), "gain": 0.0, "reason": "repeat contrast", "estimate": estimate}
        for estimate, u in shortlist(scores, per_type)
        if estimate > 0
    ]


def _anchor(run, tokens, edit, loop):
    step = edit.step
    if edit.run_id != run.run_id or not 0 <= step < len(run.steps) or edit.a != run.ids[step]:
        raise Conflict("Select a measured decision inside a repeated span of this answer.")
    return _first_index(run, tokens, step, loop) - loop["start"]


def _odds(scores, target):
    """Compute log odds directly so rounded probabilities of 1 stay finite."""
    rest = scores.logits.astype(np.float64)
    rest[target] = -np.inf
    peak = rest.max()
    return float(scores.logits[target] - peak - np.log(np.exp(rest - peak).sum()))


def compare_occurrence(model, run: Run, edit: Edit, loop, stop=lambda: False, save=None):
    """Test the same gain at the matching offset in the first cycle.

    The target ID is identical. The prefixes and activations can differ. This
    contrast alone cannot isolate a general mechanism for repetition.
    """
    check(stop)
    first = loop["start"] + _anchor(run, model.tokens, edit, loop)
    if first >= edit.step or run.ids[first] != edit.a:
        raise Conflict("The two positions must predict the same token in different cycles.")
    changes = tuple(Change(a.unit, a.gain) for a in edit.applied)
    measures = {"step": first, "token_id": edit.a, "repeat_edit_id": edit.edit_id}

    def measure(step, label, rival=None):
        check(stop)

        def observe(before, after):
            measures[label + "_before"] = float(before.probs[edit.a])
            measures[label + "_after"] = float(after.probs[edit.a])
            measures[label + "_log_odds_delta"] = _odds(after, edit.a) - _odds(before, edit.a)

        result = model.intervene(run, step, changes, rival, observe=observe)
        check(stop)
        return result

    control = measure(first, "first")
    repeat = measure(edit.step, "repeat", edit.b)
    if repeat.winner != edit.winner or abs(repeat.margin_after - edit.margin_after) > 1e-4:
        raise Conflict("The edit did not reproduce on the repeated prefix.")
    if save is not None:
        save(control)
    return {**measures, "first_flip": control.flip, "first_edit_id": control.edit_id}


def loop_preview(model, run: Run, edit: Edit, loop, stop=lambda: False):
    """Measure exact repeats and detect a replacement loop after a single-step edit.

    Display text starts with the edited cycle. Counts of that pattern cover this
    display window. Coverage counts only post-decision IDs that repeat previous
    ones at a fixed lag, including copies whose first cycle preceded the window.
    """
    check(stop)
    step = edit.step
    start = step - _anchor(run, model.tokens, edit, loop)
    period = loop["period"]
    unit = tuple(loop["ids"])
    end = min(len(run.steps), step + max(40, period))
    original = run.ids[:end]
    if edit.flip:
        b = Branch(run.run_id, edit.edit_id, step, [], end)
        list(model.continue_from(run, edit, b, stop))
        check(stop)
        changed = tuple(b.ids)
    else:
        changed = original
    old = _count(original[start:], unit)
    new = _count(changed[start:], unit)
    before, _ = _coverage(original, model.tokens, step)
    after, replacement = _coverage(changed, model.tokens, step)
    return {
        "start": start,
        "before": model.tokens.visible(original[start:]),
        "after": model.tokens.visible(changed[start:]),
        "steps": end - step,
        "ids": list(changed[step:]),
        "generated": edit.flip,
        "before_count": old,
        "after_count": new,
        "before_repeated": len(before),
        "after_repeated": len(after),
        "before_positions": before,
        "after_positions": after,
        "after_pattern": replacement,
        "before_trigrams": _reused_trigrams(original, model.tokens, step),
        "after_trigrams": _reused_trigrams(changed, model.tokens, step),
        "comparable": len(changed) >= end,
        "improved": len(changed) >= end and new < old and len(after) < len(before),
    }
