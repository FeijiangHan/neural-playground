"""Compare linear readouts and a measured one-step change on the same recorded prefix."""

from dataclasses import asdict

import numpy as np
import torch

from .atlas import address
from .distribution import Distribution
from .domain import Change, Conflict
from .hooks import validate
from .lenses import capture_depth, depth_logits, distribution_shift
from .transports import describe, transport


def token(model, i):
    return {"id": int(i), "text": model.tokens.text(int(i))}


def point(model, dist, layer, a, b):
    left, right = dist.token(a), dist.token(b)
    return {
        "layer": layer,
        "winner": dist.winner,
        "leader": model.tokens.text(dist.winner),
        "p": float(dist.probs[dist.winner]),
        "gap": dist.gap(a, b),
        "a_rank": left.rank,
        "a_prob": left.probability,
        "b_rank": right.rank,
        "b_prob": right.probability,
        "top": [token(model, i) for i in dist.best[:3]],
    }


@torch.inference_mode()
def read_stack(model, bank, residuals, reference, a, b):
    """Apply each matrix only to its own block output. Identity tails use the native head."""
    layers = list(range(len(model.model.model.layers)))
    vectors = torch.cat([residuals[i].reshape(1, -1) for i in layers])
    tracks = {}
    for method, routed in transport(bank, vectors, layers):
        # Use logits_to_keep=1 geometry. These are independent vocabulary projections.
        logits = torch.stack([depth_logits(model, h[None, None, :]) for h in routed]).cpu()
        error = float(np.abs(logits[-1].numpy() - reference.logits).max())
        if not np.isfinite(error) or error > 1e-4 or logits[-1].argmax().item() != reference.winner:
            raise Conflict("Final projection failed to reproduce the measured distribution.")
        rows = [point(model, Distribution(row, model.tokens), i, a, b) for i, row in enumerate(logits)]
        tracks[method] = {"rows": rows, "end_error": error}
    return tracks


@torch.inference_mode()
def direction(model, bank, atlas, taps, unit):
    """Read the signed *column*. An OV write happens before the MLP in its block."""
    key = unit.layer, unit.kind
    x = float(taps.last[key][unit.channel])
    result = {"unit": asdict(unit), "value": x, "reads": {}, "label": None}
    if x == 0:
        return result
    column = model.sites[key].module.weight[:, unit.channel] * (1 if x > 0 else -1)
    maps = bank if unit.kind == "mlp" else {}
    for name, y in transport(maps, column.reshape(1, -1), [unit.layer]):
        scores = Distribution(depth_logits(model, y[None]), model.tokens)
        result["reads"][name] = {
            "source": "projection",
            "tokens": [token(model, i) for i in scores.best],
        }
    if atlas:
        ref = atlas.detail(**address(unit, x))
        result["label"] = ref["label"]
        table = ref["evidence"]["ranks"]
        for name, field in [("r", "write_R"), ("s", "write_S"), ("drivers", "drivers")]:
            if name in result["reads"] or field not in table:
                continue
            ids = [i for i in table[field] if i >= 0][:5]
            if ids:
                result["reads"][name] = {"source": "catalog", "tokens": [token(model, i) for i in ids]}
    return result


@torch.inference_mode()
def compare_lenses(model, bank, atlas, run, step, rival, edit=None, unit=None):
    prefix = run.prefix(step)
    a = run.steps[step].token_id
    if not 0 <= rival < model.model.config.vocab_size or a == rival:
        raise ValueError("Select two distinct token IDs.")
    if edit and (edit.run_id != run.run_id or edit.step != step or edit.a != a or run.sampling):
        raise Conflict("The intervention and the requested decision differ.")
    if unit is not None:
        validate(model.sites, unit)
    with model.lock:
        with capture_depth(model, prefix) as (entry, residuals):
            clean, taps, err = model.replay(run, step, watch=model.sites if unit else ())
        result = {
            "step": step,
            "position": len(prefix) - 1,
            "a": asdict(clean.token(a)),
            "b": asdict(clean.token(rival)),
            "sources": describe(bank),
            "replay_error": err,
            "tracks": read_stack(model, bank, residuals, clean, a, rival),
        }
        if unit:
            result["direction"] = direction(model, bank, atlas, taps, unit)
        if edit:
            changes = tuple(Change(e.unit, e.gain) for e in edit.applied)
            with capture_depth(model, prefix) as (modified, states):
                after, changed = model.forward(prefix, changes=changes)
            if (
                not torch.equal(entry[0], modified[0])
                or after.winner != edit.winner
                or abs(after.gap(edit.a, edit.b) - edit.margin_after) > 1e-4
                or any(abs(float(after.logits[t.id]) - t.logit) > 1e-4 for t in edit.after)
                or any(changed.hits.get((e.unit.layer, e.unit.kind)) != 1 for e in edit.applied)
            ):
                raise Conflict("The edit did not match the saved one-step test.")
            start = min(e.unit.layer for e in edit.applied)
            if any(not torch.equal(residuals[i], states[i]) for i in range(start)):
                raise Conflict("Residuals changed before the first edited block.")
            result["steer"] = {
                "edit_id": edit.edit_id,
                "start": start,
                "applied": [{"unit": asdict(e.unit), "gain": e.gain} for e in edit.applied],
                "tracks": read_stack(model, bank, states, after, a, rival),
                **distribution_shift(model, clean, after),
            }
    return result
