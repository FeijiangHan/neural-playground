"""Refine a winning support by reducing full-vocabulary side effects.

Derivatives only propose bounded multipliers. Each proposal passes through the
usual fresh replay, and a failed proposal cannot displace a measured winner.
"""

import numpy as np
import torch

from .advisor import check
from .domain import Change
from .hooks import capture

PENALTY = 0.003


def cost(distance, tv):
    return tv + PENALTY * distance


def derivatives(model, ids, token, changes, reference):
    """Derivatives of the three closest margins and TV with respect to each gain."""
    with model.lock, torch.enable_grad():
        with capture(model.sites, len(ids), changes=changes, gain_gradients=True) as taps:
            scores = model._logits(ids)
        controls = [taps.controls[x.unit] for x in changes]
        p = torch.softmax(scores, dim=0)
        tv = 0.5 * (p - reference).abs().sum()
        rivals = scores.topk(4).indices
        gaps = scores[token] - scores[rivals[rivals != token][:3]]
        jacobian = [
            torch.stack(torch.autograd.grad(v, controls, retain_graph=True)) for v in (*gaps, tv)
        ]
        return gaps.detach().cpu().numpy(), torch.stack(jacobian).cpu().numpy()


def proposal(gains, gaps, gradients, radius, limit):
    """Move downhill and project onto linearized margin and gain constraints."""
    scale = np.maximum(gains, 2)
    slopes = gradients[:-1] * scale
    displacement = gains - 1
    penalty_gradient = PENALTY * displacement / max(1e-6, np.linalg.norm(displacement))
    descent = (gradients[-1] + penalty_gradient) * scale
    move = -radius * descent / max(np.linalg.norm(descent), 1e-10)
    for _ in range(18):
        for slope, gap in zip(slopes, gaps, strict=True):
            shortfall = max(0, 0.16 - gap - slope @ move)
            move += slope * shortfall / max(slope @ slope, 1e-10)
        move = np.clip(move, -radius, radius)
        move = (np.clip(gains + scale * move, 0.0, limit) - gains) / scale
    return np.clip(np.round(gains + scale * move, 5), 0, limit)


def balance(model, run, plan, best, test, stop):
    """Keep the original candidate available throughout the local search."""
    token = plan.goal.ids[0]
    current = best()
    if current.winner != token or len(current.applied) < 2:
        return
    check(stop)
    clean, _, _ = model.replay(run, plan.step)
    reference = torch.as_tensor(clean.probs, device=model.device)
    # Allow some redistribution across the chosen channels, always within the user's cap.
    limit = min(plan.target_limit, 1.25 * max(a.gain for a in current.applied))
    radius = 0.22
    for _ in range(7):
        check(stop)
        changes = tuple(Change(a.unit, a.gain) for a in current.applied)
        gains = np.array([a.gain for a in changes])
        gaps, grad = derivatives(model, run.prefix(plan.step), token, changes, reference)
        if not np.isfinite(grad).all() or not np.isfinite(gaps).all():
            break
        proposed = proposal(gains, gaps, grad, radius, limit)
        if np.array_equal(gains, proposed):
            break
        test(
            tuple(Change(c.unit, float(g)) for c, g in zip(changes, proposed, strict=True)),
            "balance gains",
        )
        candidate = best()
        if candidate.edit_id == current.edit_id:
            radius *= 0.5
        else:
            current = candidate
            radius = min(radius * 1.4, 0.28)
