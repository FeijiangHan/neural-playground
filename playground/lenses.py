"""Read the residual at the actual decision, then verify a specific edit end to end."""

import math
from contextlib import contextmanager
from dataclasses import asdict

import numpy as np
import torch

from .distribution import Distribution
from .domain import Change, Conflict


@torch.inference_mode()
def decompose(model, entry, final, values, a, b, gap, units=()):
    """Direct logit attribution with the final RMS denominator frozen.

    All 48 residual additions have bias-free projections. The signed sum over
    their input channels plus the original embedding must recover the a−b lead.
    Later computation is held fixed, so an actual mute can produce a different effect.
    """
    if model.dtype != torch.float32:
        return None
    norm = model.model.model.norm
    head = model.model.lm_head
    if head.bias is not None or any(site.module.bias is not None for site in model.sites.values()):
        return None
    direction = (head.weight[a] - head.weight[b]) * (1 + norm.weight.float())
    direction *= torch.rsqrt(final.reshape(-1).float().square().mean() + norm.eps)
    baseline = float(torch.dot(entry.reshape(-1).float(), direction))
    channels = {
        key: values[key].float() * torch.mv(site.module.weight.T, direction)
        for key, site in model.sites.items()
    }
    rows = []
    for i in range(len(model.model.model.layers)):
        row = {"layer": i}
        for kind in (("full" if i % 4 == 3 else "linear"), "mlp"):
            scores = channels[i, kind].cpu().numpy()
            hi = int(scores.argmax())
            lo = int(scores.argmin())

            def unit(j, _kind=kind, _layer=i, _scores=scores):
                return {
                    "unit": {"layer": _layer, "kind": _kind, "channel": j},
                    "share": float(_scores[j]),
                }

            row["mlp" if kind == "mlp" else "ov"] = {
                "total": float(scores.sum(dtype=np.float64)),
                "high": unit(hi),
                "low": unit(lo),
            }
        rows.append(row)
    mlp = math.fsum(row["mlp"]["total"] for row in rows)
    ov = math.fsum(row["ov"]["total"] for row in rows)
    error = abs(baseline + mlp + ov - gap)
    if not math.isfinite(error) or error > 5e-4:
        return None
    data = {"embedding": baseline, "mlp": mlp, "ov": ov, "gap": gap, "error": error, "rows": rows}
    if units:
        data["selected"] = [float(channels[u.layer, u.kind][u.channel]) for u in units]
    return data


def selected_writes(model, run, edit, goal, units):
    """Project clean writes onto one fixed target contrast before any edits."""
    a = edit.a
    with capture_depth(model, run.prefix(edit.step)) as (inputs, residuals):
        reference, taps, _ = model.replay(run, edit.step, watch=model.sites)
    b = min(goal.ids, key=lambda j: (-float(reference.logits[j]), j))
    if b == a:
        return None
    parts = decompose(
        model, inputs[0], residuals[len(residuals) - 1], taps.last, a, b, reference.gap(a, b), units
    )
    if not parts:
        return None
    return {"target": asdict(reference.token(b)), **{k: v for k, v in parts.items() if k != "rows"}}


@contextmanager
def capture_depth(model, prefix):
    """Read the last position while the caller runs exactly one clean or edited pass."""
    blocks = model.model.model.layers
    residuals = {}
    inputs = []
    handles = []

    def entry(_module, args):
        inputs.append(args[0][0, -1].detach().clone())

    def record(i):
        def at_end(_module, _args, output):
            x = output[0] if isinstance(output, tuple) else output
            if x.shape != (1, len(prefix), model.model.config.hidden_size):
                raise Conflict("Layer output shape changed. Cannot align the layer readout.")
            residuals[i] = x[:, -1:, :].detach().clone()

        return at_end

    with model.lock:
        try:
            handles.append(blocks[0].input_layernorm.register_forward_pre_hook(entry))
            for i, block in enumerate(blocks):
                handles.append(block.register_forward_hook(record(i)))
            yield inputs, residuals
        finally:
            for handle in handles:
                handle.remove()
        if set(residuals) != set(range(len(blocks))) or len(inputs) != 1:
            raise Conflict("A decoder block did not run.")


def depth_logits(model, residual):
    # Keep the actual logits_to_keep=1 geometry, including when reading two fixed IDs.
    return model.model.lm_head(model.model.model.norm(residual))[0, 0].float()


@torch.inference_mode()
def layer_view(model, run, step, rival, targets=()):
    prefix = run.prefix(step)
    a = run.steps[step].token_id
    blocks = model.model.model.layers
    with model.lock:
        with capture_depth(model, prefix) as (inputs, residuals):
            reference, taps, error = model.replay(run, step, watch=model.sites)
        raw = torch.stack([depth_logits(model, residuals[i]) for i in range(len(blocks))]).cpu()
        attribution = decompose(
            model, inputs[0], residuals[len(blocks) - 1], taps.last, a, rival, reference.gap(a, rival)
        )
    end_error = float(np.max(np.abs(raw[-1].numpy() - reference.logits)))
    if end_error > 1e-4 or raw[-1].argmax().item() != reference.winner:
        raise Conflict("The final readout does not match this decision.")
    # Choose a single ID once at the clean output. Switching targets at each layer
    # would splice several words together and overstate the lead of the best one.
    focus = min(set(targets), key=lambda j: (-float(reference.logits[j]), j), default=None)
    track = {}
    if focus is not None and focus not in (a, rival):
        track["target"] = {"b": asdict(reference.token(focus)), "rows": [], "count": len(set(targets))}
    rows = []
    for i, vector in enumerate(raw):
        view = Distribution(vector, model.tokens)
        left, right = view.token(a), view.token(rival)
        leader = view.token(view.winner)
        rows.append(
            {
                "layer": i,
                "gap": view.gap(a, rival),
                "a_rank": left.rank,
                "b_rank": right.rank,
                "a_prob": left.probability,
                "b_prob": right.probability,
                "leader": leader.text,
                "winner": leader.id,
                "p": leader.probability,
            }
        )
        if track:
            token = view.token(focus)
            track["target"]["rows"].append(
                {
                    **rows[-1],
                    "gap": view.gap(a, focus),
                    "b_rank": token.rank,
                    "b_prob": token.probability,
                }
            )
    values = {k: v.float().cpu().numpy() for k, v in taps.last.items()}
    return {
        **track,
        "rows": rows,
        "attribution": attribution,
        "a": asdict(reference.token(a)),
        "b": asdict(reference.token(rival)),
        "position": len(prefix) - 1,
        "end_error": end_error,
        "replay_error": error,
    }, values


def log_probs(distribution):
    shifted = distribution.logits.astype(np.float64) - distribution.logits[distribution.winner]
    return shifted - math.log(float(np.exp(shifted).sum()))


def restoration(edit, before, after, readouts, shift):
    """Propose the largest aligned downstream change reachable via one legal gain.

    Rank before measuring any rescue. A same-layer attention write precedes its MLP.
    The ratio is applied only at this last site, after all primary hooks have run.
    """
    if not edit.flip or len(edit.applied) >= 4 or shift >= 0:
        return None
    last = max((a.unit.layer, a.unit.kind == "mlp") for a in edit.applied)
    keys = [k for k in readouts if (k[0], k[1] == "mlp") > last]
    if not keys:
        return None
    columns = [torch.stack((before.last[k], after.last[k], readouts[k])) for k in keys]
    source, changed, weights = torch.cat(columns, dim=1).cpu().numpy().astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        gains = source / changed
    pushes = (changed - source) * weights
    valid = (gains >= 0) & (gains <= 1.5) & (np.abs(changed - source) > 1e-6) & (pushes < -1e-7)
    if not valid.any():
        return None
    column = int(np.argmin(np.where(valid, pushes, np.inf)))
    site = (
        int(np.searchsorted(np.cumsum([0] + [a.shape[1] for a in columns]), column, side="right")) - 1
    )
    layer, kind = keys[site]
    offset = column - sum(x.shape[1] for x in columns[:site])
    return {
        "unit": {"layer": layer, "kind": kind, "channel": offset},
        "gain": float(gains[column]),
        "clean": float(source[column]),
        "changed": float(changed[column]),
        "contribution": float(pushes[column]),
        "eligible": int(valid.sum()),
    }


def account_change(model, edit, clean, changed, before, after, a, b, shift):
    """Partition the A−B change with the original final RMS held fixed.

    At a projection the altered input minus the original is the sum of the upstream
    response (before the hook) and the write injected by this hook. Count both once.
    Apply the exact change of final RMS to the edited residual as the last term.
    """
    head = model.model.lm_head
    norm = model.model.model.norm
    if (
        model.dtype != torch.float32
        or head.bias is not None
        or any(s.module.bias is not None for s in model.sites.values())
    ):
        return None
    direction = (head.weight[a] - head.weight[b]) * (1 + norm.weight.float())
    original_scale = torch.rsqrt(clean.flatten().square().mean() + norm.eps)
    changed_scale = torch.rsqrt(changed.flatten().square().mean() + norm.eps)
    correction = torch.dot(changed.flatten(), direction) * (changed_scale - original_scale)
    fixed = direction * original_scale
    n = len(model.model.model.layers)
    applied = torch.zeros(n, device=fixed.device)
    response = torch.zeros(n, device=fixed.device)
    by_site = {}
    for key, site in model.sites.items():
        read = torch.mv(site.module.weight.T, fixed)
        response[key[0]] += torch.dot(read, after.last[key] - before.last[key])
        by_site[key] = read
    for change in edit.applied:
        u = change.unit
        src, dst = after.actual[u]
        applied[u.layer] += (dst - src) * by_site[u.layer, u.kind][u.channel]
    terms = torch.stack((applied, response)).cpu().tolist()
    adjustment = float(correction)
    total_write = math.fsum(terms[0])
    total_response = math.fsum(terms[1])
    error = abs(total_write + total_response + adjustment - shift)
    if not math.isfinite(error) or error > 5e-4:
        return None
    return {
        "restore": restoration(edit, before, after, by_site, shift),
        "write": total_write,
        "response": total_response,
        "scale": adjustment,
        "error": error,
        "writes": terms[0],
        "responses": terms[1],
    }


def paired_depth(model, edit, clean, changed, before, after, original, modified):
    """Read both streams on the same prefix with one fixed pair of token IDs."""
    a = edit.a
    b = edit.winner if edit.flip else edit.b
    indices = sorted({c.unit.layer for c in edit.applied})
    n = len(clean)
    differences = (
        torch.stack([(changed[i] - clean[i]).float().flatten().norm() for i in range(n)]).cpu().tolist()
    )
    if any(differences[: indices[0]]) or not all(map(math.isfinite, differences)):
        raise Conflict("The residuals diverged before the first change or became non-finite.")

    # Keep the two scores and the argmax. Intermediate readouts are neither samples
    # nor a probability distribution restricted to a pair of tokens.
    def snapshot(x):
        v = depth_logits(model, x)
        return torch.stack((v[a], v[b], v.argmax().float()))

    rows = []
    for i in range(n):
        left = snapshot(clean[i])
        right = snapshot(changed[i]) if differences[i] else left
        rows.append(torch.stack((left, right)))
    readings = torch.stack(rows).cpu().tolist()
    points = []
    for i, ((x, y, w), (u, v, z)) in enumerate(readings):
        if not all(map(math.isfinite, (x, y, u, v))):
            raise Conflict("A paired layer projection was not finite.")
        points.append(
            {
                "layer": i,
                "before": x - y,
                "after": u - v,
                "distance": differences[i],
                "original_id": int(w),
                "edited_id": int(z),
                "original": model.tokens.text(int(w)),
                "edited": model.tokens.text(int(z)),
            }
        )
    end = points[-1]
    error = max(abs(end["before"] - original.gap(a, b)), abs(end["after"] - modified.gap(a, b)))
    if error > 1e-4 or end["original_id"] != a or end["edited_id"] != edit.winner:
        raise Conflict("The paired readouts did not recover both predictions.")
    shift = modified.gap(a, b) - original.gap(a, b)
    parts = account_change(model, edit, clean[n - 1], changed[n - 1], before, after, a, b, shift)
    return {
        "a": asdict(original.token(a)),
        "b": asdict(original.token(b)),
        "layers": indices,
        "points": points,
        "shift": shift,
        "end_error": error,
        "parts": parts,
    }


@torch.inference_mode()
def steer_view(model, run, edit):
    """Full-vocabulary controlled rerun at the same prefix. No forced vocabulary choices."""
    prefix = run.prefix(edit.step)
    changes = tuple(Change(x.unit, x.gain) for x in edit.applied)
    with model.lock:
        with capture_depth(model, prefix) as (a, clean):
            before, original, err = model.replay(run, edit.step, watch=model.sites)
        with capture_depth(model, prefix) as (b, changed):
            after, taps = model.forward(prefix, changes=changes, watch=model.sites)
        if not torch.equal(a[0], b[0]):
            raise Conflict("The input embeddings changed across replays.")
        paired = paired_depth(model, edit, clean, changed, original, taps, before, after)
    if (
        after.winner != edit.winner
        or abs(after.gap(edit.a, edit.b) - edit.margin_after) > 1e-4
        or any(taps.hits.get((a.unit.layer, a.unit.kind)) != 1 for a in edit.applied)
    ):
        raise Conflict("The measured effect could not be reproduced.")
    return {
        "paired": paired,
        **distribution_shift(model, before, after),
        "replay_error": err,
        "edit_id": edit.edit_id,
    }


def distribution_shift(model, before, after):
    """Measure the entire next-token distribution on one actual prefix."""
    delta = after.probs - before.probs
    dlog = log_probs(after) - log_probs(before)

    def most(direction):
        rows = []
        for j in np.argsort(-direction * delta, kind="stable")[:32].tolist():
            if delta[j] * direction <= 0:
                break
            rows.append(
                {
                    "id": j,
                    "text": model.tokens.text(j),
                    "delta": float(delta[j]),
                    "dlog": float(dlog[j]),
                }
            )
            if len(rows) == 5:
                break
        return rows

    moved = float(np.abs(delta).sum(dtype=np.float64) / 2)
    kl = max(0.0, float(-(np.exp(log_probs(before)) * dlog).sum()))
    return {
        "gains": most(1),
        "losses": most(-1),
        "tv": moved,
        "kl": kl,
    }


def phase_summary(rows):
    """Shared depth bands from the 2B reference, with measured endpoints only."""
    segments = []
    for start, finish in [(0, 4), (5, 11), (12, 13), (14, 23)]:
        group = rows[start : finish + 1]
        last = group[-1]
        segments.append(
            {
                "start": start,
                "end": finish,
                "gap": last["gap"],
                "leader": last["leader"],
                "a_rank": last["a_rank"],
                "b_rank": last["b_rank"],
            }
        )
    return segments
