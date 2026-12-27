"""Propose small edits, then measure every result with a fresh strict replay."""

from dataclasses import asdict

import numpy as np
import torch

from .domain import Change, Edit, Run, Unit
from .hooks import capture


def eligible(run: Run):
    """Need both a readable target and some visible original continuation."""
    valid = []
    for s in run.steps:
        t = s.top[0]
        if not t.special and t.text.strip() and "\ufffd" not in t.text:
            valid.append(s.index)
    return sorted(valid[:-1], key=lambda i: (run.steps[i].margin, i))


def sensitivities(model, run, step, rival=None, *, targets=()):
    """First-order estimated loss of the a−b lead under mute. This does not test a flip."""
    return _derivatives(model, run, step, rival, targets)[0]


def target_slopes(model, run, step, token, changes):
    """Local derivatives of log P(token), conditional on the current interventions.

    Only previously unused channels may be proposed from these derivatives.
    The original activation is the gain derivative at 1 for each unused channel.
    """
    return _derivatives(model, run, step, None, (), token, changes)


def _derivatives(model, run, step, rival, targets, token=None, changes=()):
    ids = run.prefix(step)
    a, b = run.steps[step].top[:2]
    if rival is not None and not targets:
        b = next((v for v in run.steps[step].top[1:] if v.id == rival), None)
        if b is None:
            raise ValueError("Pick a rival from the original top five.")
    with (
        model.lock,
        torch.enable_grad(),
        capture(model.sites, len(ids), watch=model.sites, gradients=True, changes=changes) as taps,
    ):
        # Keep weights frozen. Start a transient graph at the text embeddings.
        def enable_grad(_module, _args, out):
            return out.detach().requires_grad_(True)

        handle = model.model.get_input_embeddings().register_forward_hook(enable_grad)
        try:
            scores = model._logits(ids)
            inputs = tuple(taps.full.values())
            if token is not None:
                objective = scores[token] - scores.logsumexp(0)
            elif targets:
                mask = torch.zeros_like(scores, dtype=torch.bool)
                mask[list(targets)] = True
                objective = scores[mask].logsumexp(0) - scores[~mask].logsumexp(0)
            else:
                objective = scores[a.id] - scores[b.id]
            grads = torch.autograd.grad(objective, inputs)
            strengths = {
                key: (taps.last[key].float() * grad[0, -1].detach().float()).cpu().numpy()
                for key, grad in zip(taps.full, grads, strict=True)
            }
        finally:
            handle.remove()
    if any(not np.isfinite(v).all() for v in strengths.values()):
        raise ValueError("Non-finite gradient. Use Estimated write size instead.")
    sizes = {}
    if token is not None:
        for k, x in taps.last.items():
            sizes[k] = np.abs(x.float().cpu().numpy()) * model.norms[k]
        for c in changes:
            u = c.unit
            strengths[u.layer, u.kind][u.channel] = 0
    return strengths, sizes


def shortlist(strengths, per_type):
    top = {"mlp": [], "attention": []}
    for (layer, kind), vals in strengths.items():
        bucket = top["mlp" if kind == "mlp" else "attention"]
        for i in np.argsort(-vals, kind="stable")[:per_type]:
            bucket.append((float(vals[i]), Unit(layer, kind, int(i))))
    for bucket in top.values():
        bucket.sort(key=lambda pair: -pair[0])
    return [item for i in range(per_type) for item in (top["mlp"][i], top["attention"][i])]


def preferred(edits: list[Edit], run: Run) -> Edit | None:
    # Preserve the smallest-gap order. Give the audience room to compare continuations
    # when possible, without excluding late decisions from the search or its markers.
    visible = [e for e in edits if e.visible]
    if not visible:
        return min(edits, key=lambda e: e.delta_margin, default=None)
    readable = [
        t.index
        for t in run.steps
        if not t.top[0].special and t.top[0].text.strip() and "\ufffd" not in t.top[0].text
    ]

    def priority(e):
        room = sum(t > e.step for t in readable)
        return (len(e.applied), room < 6, e.margin_before, e.delta_margin)

    return min(visible, key=priority)


def find(model, run, req, send, stop, save):
    plan = eligible(run)[: req.positions]
    # A very small budget might not reach all selected positions.
    count = min(len(plan), (req.budget + 2 * req.per_type - 1) // (2 * req.per_type))
    plan = plan[:count]
    send("plan", positions=plan, budget=req.budget, ranking=req.ranking, per_type=req.per_type)
    results = []
    by_step = {}

    def test(index, units, estimate=None):
        edit = model.intervene(run, index, tuple(Change(u, 0.0) for u in units))
        save(edit)
        results.append(edit)
        by_step.setdefault(index, []).append(edit)
        send("tested", step=index, edit=asdict(edit), count=len(results), estimate=estimate)

    def room():
        return not stop() and len(results) < req.budget

    for index in plan:
        if not room():
            break
        send("checking", step=index)
        if req.ranking == "sensitivity":
            values = sensitivities(model, run, index)
        else:
            activations, _ = model.inspect(run, "output", index)
            values = {key: abs(v) * model.norms[key] for key, v in activations.items()}
        for estimate, u in shortlist(values, req.per_type):
            if not room():
                break
            test(index, [u], estimate)

    if req.groups and not any(e.visible for e in results):
        # A group is a new experiment. Never sum single-unit deltas.
        for width in (2, 3, 4):
            for index in plan:
                if not room() or any(e.visible for e in results):
                    break
                singles = [e for e in by_step.get(index, ()) if len(e.applied) == 1]
                singles.sort(key=lambda e: e.delta_margin)
                if len(singles) >= width:
                    test(index, [e.applied[0].unit for e in singles[:width]])
    best = preferred(results, run)
    send(
        "done",
        finish="stopped" if stop() else "complete",
        count=len(results),
        flips=sum(e.flip for e in results),
        visible=sum(e.visible for e in results),
        recommended=best.edit_id if best else None,
    )
