"""Optional adjacent experiment for a broad style request. The primary score stays fixed."""

from dataclasses import asdict

import torch

from .advisor import ZH, check
from .domain import Change
from .search import eligible, sensitivities, shortlist
from .steering import continuation, objective


@torch.inference_mode()
def related(model, run, goal):
    """Find real lexical alternatives near the proxy words in Qwen's embedding space.

    This is only a retrieval heuristic. Never certify the requested style from a neighbor.
    """
    tokens = model.tokens
    china = bool(ZH.search(tokens.visible(run.ids[:20]) or run.prompt.text))
    seek = goal.direction == "seek"
    text = tokens.visible(run.ids)
    candidates = {}
    for i in eligible(run):
        for t in run.steps[i].top[1:] if seek else run.steps[i].top[:1]:
            term = t.text.strip()
            if (
                t.special
                or t.id in goal.ids
                or not term.isalpha()
                or len(term) < (2 if china else 3)
                or (not china and not t.text.startswith(" "))
                or t.probability < 0.009
            ):
                continue
            if seek and term.casefold() in text.casefold():
                continue
            candidates.setdefault(term, (i, t.id))
    if not candidates:
        return []
    vocab = model.model.get_input_embeddings().weight
    forms = [
        tokens.tokenizer.encode(("" if china else " ") + w, add_special_tokens=False)
        for w in goal.terms
    ]
    cues = torch.stack([vocab[ids].float().mean(0) for ids in forms if ids])
    rows = vocab[[v for _, v in candidates.values()]].float()
    normalize = torch.nn.functional.normalize
    cosine = normalize(rows) @ normalize(cues).T
    scores = (cosine.mean(1) + cosine.max(1).values) / 2
    ranking = sorted(zip(scores.tolist(), candidates, strict=True), key=lambda pair: -pair[0])
    # Show up to two neighbors. Weak and unrelated suggestions may still occur.
    return [(w, candidates[w][0], s) for s, w in ranking[:2] if s > 0]


def test_neighbors(model, run, goal, save, stop):
    """Rerun up to two individual interventions per neighbor. Do not pool their metrics."""
    results = []
    for word, i, similarity in related(model, run, goal):
        check(stop)
        local = objective(model, goal.direction, [word], "neighbor")
        gradients = sensitivities(model, run, i, targets=local.ids)
        proposals = {k: torch.from_numpy(g) * goal.sign for k, g in gradients.items()}
        scores = {k: torch.maximum(0.5 * x, -x).numpy() for k, x in proposals.items()}
        tests = []
        for _, unit in shortlist(scores, 1):
            check(stop)
            gain = 1.5 if proposals[unit.layer, unit.kind][unit.channel] > 0 else 0.0
            measured = {}

            def observe(before, after, _goal=local, _report=measured):
                _report.update(before=_goal.score(before), after=_goal.score(after))

            edit = model.intervene(run, i, (Change(unit, gain),), observe=observe)
            tests.append((edit, measured))
            save(edit)

        def score(pair, _sign=goal.sign):
            _, m = pair
            return _sign * (m["after"]["mass"] - m["before"]["mass"])

        edit, _ = max(tests, key=score)
        preview = continuation(model, run, edit, local, stop)
        results.append(
            {
                "word": word,
                "step": i,
                "similarity": similarity,
                "goal": asdict(local),
                "selected": edit.edit_id,
                "preview": preview,
                "tests": [
                    {"edit": asdict(e), "measure": m, "estimate": None, "reason": "related word"}
                    for e, m in tests
                ],
            }
        )
    return results
