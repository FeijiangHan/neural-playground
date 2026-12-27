"""Turn a preference into an explicit metric and check its actual continuation."""

import re
from dataclasses import dataclass

import numpy as np

from .advisor import check
from .domain import Branch
from .search import eligible


@dataclass(frozen=True)
class Goal:
    direction: str
    terms: tuple[str, ...]
    ids: tuple[int, ...]
    pieces: list[dict]
    source: str

    @property
    def sign(self):
        return -1 if self.direction == "avoid" else 1

    def score(self, distribution):
        observed = distribution.probs[list(self.ids)].astype(np.float64)
        return {
            "mass": float(observed.sum()),
            "winner_hit": distribution.winner in self.ids,
            "probabilities": observed.tolist(),
        }

    def hit(self, text, prefix=""):
        def matches(term):
            # Preserve case and punctuation for code. Don't count 'cat' in 'education'.
            ascii_word = r"[a-zA-Z0-9_]"
            a = "(?<!" + ascii_word + ")" if re.match(ascii_word, term[0]) else ""
            b = "(?!" + ascii_word + ")" if re.match(ascii_word, term[-1]) else ""
            return (
                re.compile(a + re.escape(term) + b).search(prefix[-1:] + text, int(bool(prefix)))
                is not None
            )

        return [term for term in self.terms if matches(term)]


def objective(model, direction, words, source):
    # A surface form at the next position may have a leading space. Never give
    # credit just for a standalone space or for a chat control ID.
    tokenizer = model.tokens.tokenizer
    pieces = {}
    terms = []
    for raw in words:
        term = raw.strip()
        if not term or term in terms:
            continue
        found = False
        forms = [tokenizer.encode(f, add_special_tokens=False) for f in (term, " " + term)]
        complete = [ids for ids in forms if len(ids) == 1]
        # Prefer full tokens. A bare 'c' should never count toward ' cruel'.
        for ids in complete or forms:
            if not ids or any(i in model.tokens.special or i in model.tokens.added for i in ids):
                continue
            first = ids[0]
            text = model.tokens.text(first)
            if not text.strip() or "\ufffd" in text:
                continue
            found = True
            if first not in pieces:
                pieces[first] = {"id": first, "text": text, "partial": len(ids) > 1, "terms": [term]}
            else:
                pieces[first]["partial"] |= len(ids) > 1
                if term not in pieces[first]["terms"]:
                    pieces[first]["terms"].append(term)
        if found:
            terms.append(term)
    if not pieces:
        raise ValueError("No readable first tokens. Choose a word, phrase or code fragment.")
    return Goal(direction, tuple(terms), tuple(pieces), list(pieces.values()), source)


def find_step(model, run, goal, step, stop):
    available = eligible(run)
    if not available:
        return step, []

    def key(i):
        top = run.steps[i].top
        hit = top[0].id in goal.ids
        # Favor a natural occurrence to suppress or a near miss to promote.
        return (
            hit if goal.sign > 0 else not hit,
            not any(v.id in goal.ids for v in top),
            -sum(v.probability for v in top if v.id in goal.ids),
            run.steps[i].margin,
        )

    subset = sorted(available, key=key)[:6]
    options = []
    for index in subset:
        check(stop)
        scores, _, _ = model.replay(run, index)
        options.append({"index": index, **goal.score(scores)})
    result = max(options, key=lambda row: (row["winner_hit"] == (goal.sign < 0), row["mass"]))
    return result["index"], options


def continuation(model, run, edit, goal, stop):
    step = edit.step
    window = 32 if goal.source in ("character", "action") else 20
    if goal.source in ("count", "calculation"):
        window = max(64, len(run.steps) - step + 32)
    if goal.source == "replacement":
        window = max(40, len(goal.terms[0].encode()) + 1)
    end = min(step + window, len(run.steps) if run.finish == "stopped" else run.limit)
    base = model.tokens.visible(run.ids[step:end])
    if edit.flip:
        b = Branch(run.run_id, edit.edit_id, step, [], end)
        list(model.continue_from(run, edit, b, stop))
        check(stop)
        ids = b.ids[step:]
        text = model.tokens.visible(ids)
    else:
        # The intervention is gone. Equal first IDs imply identical greedy text.
        ids = list(run.ids[step:end])
        text = base
    prefix = model.tokens.visible(run.prefix(step))
    old = goal.hit(base, prefix)
    new = goal.hit(text, prefix)
    improved = (not old and bool(new)) if goal.sign == 1 else (bool(old) and not new)
    if goal.source == "count":
        from .counting import diagnose, verified

        info = diagnose(run, model.tokens)
        improved = bool(
            edit.flip
            and ids
            and ids[-1] in model.tokens.stops
            and verified(model.tokens.visible(run.ids[:step] + tuple(ids)), info)
        )
        new = [info["target"]] if improved else []
    elif goal.source == "calculation":
        from .checks import calculate, correct_number

        task = calculate(run.prompt.text)
        improved = bool(
            edit.flip
            and ids
            and ids[-1] in model.tokens.stops
            and task
            and correct_number(model.tokens.visible(run.ids[:step] + tuple(ids)), task)
        )
        new = [task["expected"]] if improved else []
    elif goal.source == "replacement":
        from .checks import matches_start

        term = goal.terms[0]
        old = [term] if matches_start(base, term, end >= len(run.ids) and run.finish == "eos") else []
        improved = bool(
            edit.flip
            and not old
            and edit.winner in goal.ids
            and matches_start(text, term, bool(ids and ids[-1] in model.tokens.stops))
        )
        new = [term] if improved else []
    return {
        "before": base,
        "after": text,
        "steps": end - step,
        "ids": ids,
        "old_hits": old,
        "new_hits": new,
        "improved": improved,
        "generated": edit.flip,
    }
