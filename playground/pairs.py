"""Compare two actual replies at the first different token and test one-way transfer."""

from dataclasses import asdict, dataclass

import numpy as np

from . import advisor
from .contracts import PAIR_WINDOW as WINDOW
from .domain import Branch, Change, Conflict, Unit
from .hooks import check_changes
from .investigate import matched_control
from .lenses import capture_depth, distribution_shift
from .search import sensitivities
from .transports import describe
from .workspace import read_stack


@dataclass(frozen=True)
class Destination:
    token_id: int

    def score(self, dist):
        return asdict(dist.token(self.token_id))


def proposals(clean, donor, scores, ceiling):
    """Rank by estimated change in log odds. Keep simultaneous edits within one hook."""
    singles, groups = [], []
    eligible = 0
    for key in sorted(clean):
        a, b = clean[key].astype(np.float64), donor[key].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = b / a
            estimate = (gain - 1) * scores[key].astype(np.float64)
        ok = (
            (gain >= 0) & (gain <= ceiling) & np.isfinite(gain) & np.isfinite(estimate) & (estimate > 0)
        )
        eligible += int(ok.sum())
        best = []
        for j in np.argsort(-np.where(ok, estimate, -np.inf), kind="stable")[:6]:
            if not ok[j]:
                break
            term = (float(estimate[j]), Change(Unit(*key, int(j)), float(gain[j])))
            best.append(term)
            singles.append((term[0], (term[1],)))
        for n in range(2, min(4, len(best)) + 1):
            groups.append((sum(t[0] for t in best[:n]), tuple(t[1] for t in best[:n])))
    singles.sort(key=lambda x: -x[0])
    groups.sort(key=lambda x: -x[0])
    return eligible, singles[:6] + groups[:6]


def values(taps):
    out = {k: v.float().cpu().numpy() for k, v in taps.last.items()}
    if not all(np.isfinite(row).all() for row in out.values()):
        raise Conflict("A non-finite activation interrupted the comparison.")
    return out


def measure(model, bank, run, step, a, b):
    prefix = run.prefix(step)
    with capture_depth(model, prefix) as (_, residuals):
        dist, taps, err = model.replay(run, step, watch=model.sites)
    tracks = read_stack(model, bank, residuals, dist, a, b)
    return (
        {
            "position": len(prefix) - 1,
            "tracks": tracks,
            "a": asdict(dist.token(a)),
            "b": asdict(dist.token(b)),
            "replay_error": err,
        },
        values(taps),
        dist,
    )


def summary(model, run):
    return {
        "text": model.tokens.visible(run.ids),
        "ids": list(run.ids),
        "finish": run.finish,
        "prompt_ids": list(run.prompt.ids),
    }


def check_frozen(model, prompt, mode, prefix, target_id, changes, emit, stop):
    """Run unmodified C first. An ID mismatch excludes C. Never inject a prefix or fit new gains."""
    if not prompt.strip():
        raise ValueError("Enter a new prompt.")
    if not 0 <= target_id < model.model.config.vocab_size:
        raise ValueError("The target is outside the model vocabulary.")
    check_changes(model.sites, changes)
    advisor.check(stop)
    run = model.new_run(prompt, mode, WINDOW)
    for item in model.generate(run, stop):
        emit(
            "pair_progress",
            phase="generate",
            count=item.index + 1,
            total=WINDOW,
            text=model.tokens.visible(run.ids),
        )
    advisor.check(stop)
    step = len(prefix)
    compatible = len(run.ids) > step and run.ids[:step] == tuple(prefix)
    report = {"prompt": prompt, "original": summary(model, run), "compatible": compatible}
    if not compatible:
        return report

    def observe(before, after):
        report["before"] = asdict(before.token(target_id))
        report["after"] = asdict(after.token(target_id))

    emit("pair_progress", phase="test", count=0, total=1)
    edit = model.intervene(run, step, changes, observe=observe)
    report["edit"] = asdict(edit)
    advisor.check(stop)
    emit("pair_progress", phase="continue", count=0, total=WINDOW)
    branch = Branch(run.run_id, edit.edit_id, step, [], run.limit)
    list(model.continue_from(run, edit, branch, stop))
    advisor.check(stop)
    report["branch"] = {
        "ids": branch.ids,
        "text": model.tokens.visible(branch.ids),
        "finish": branch.finish,
    }
    return report


def replay(model, run, step, dest, clean, donor, options, emit, stop):
    attempts = []
    for i, (estimate, changes) in enumerate(options):
        advisor.check(stop)
        result = {}

        def score(_, after, record=result):
            record.update(dest.score(after))

        tested = model.intervene(run, step, changes, dest.token_id, observe=score)
        copied = []
        for item in tested.applied:
            u = item.unit
            k = u.layer, u.kind
            x = float(clean[k][u.channel])
            y = float(donor[k][u.channel])
            if (
                item.hits != 1
                or abs(item.hook_input - x) > 1e-4
                or abs(item.value - y) > 1e-4 * (1 + abs(y))
            ):
                raise Conflict("Could not reproduce the donor's activation on A.")
            copied.append(y)
        attempts.append((tested, result, copied, estimate))
        emit(
            "pair_progress",
            phase="test",
            count=i + 1,
            total=len(options),
            probability=result["probability"],
        )

    def preference(attempt):
        edit, score, _, _ = attempt
        match = edit.winner == dest.token_id
        return (not match, len(edit.applied) if match else 0, -score["probability"])

    return attempts, min(
        range(len(attempts)), key=lambda i: preference(attempts[i])
    ) if attempts else None


def transfer(model, run, step, dest, base, clean, donor, ceiling, emit, stop, label):
    gradients = sensitivities(model, run, step, targets=(dest.token_id,))
    eligible, options = proposals(clean, donor, gradients, ceiling)
    attempts, pick = replay(model, run, step, dest, clean, donor, options, emit, stop)
    result = {
        "eligible": eligible,
        "selected": pick,
        "trials": [
            {"edit": label(asdict(edit)), "target": target, "donor": vals, "estimate": estimate}
            for edit, target, vals, estimate in attempts
        ],
    }
    if pick is None:
        return result
    edit, measured, _, _ = attempts[pick]
    advisor.check(stop)
    controls = matched_control(model, run, edit, clean, dest)
    if controls:
        result["control"] = {"edit": label(asdict(controls[0])), "target": controls[1]["after"]}
    advisor.check(stop)
    identity = model.intervene(run, step, tuple(Change(x.unit, 1.0) for x in edit.applied), edit.b)
    if identity.flip or identity.max_logit_change > 1e-4:
        raise Conflict("The identity control failed.")
    result["identity_error"] = identity.max_logit_change
    after, taps = model.forward(
        run.prefix(step), changes=tuple(Change(x.unit, x.gain) for x in edit.applied)
    )
    if (
        after.winner != edit.winner
        or abs(after.gap(edit.a, edit.b) - edit.margin_after) > 1e-4
        or abs(after.logits[dest.token_id] - measured["logit"]) > 1e-4
        or any(taps.hits.get((x.unit.layer, x.unit.kind)) != 1 for x in edit.applied)
    ):
        raise Conflict("The repeated transfer did not reproduce the first result.")
    result["shift"] = distribution_shift(model, base, after)
    branch = Branch(run.run_id, edit.edit_id, step, [], run.limit)
    emit("pair_progress", phase="continue", count=0, total=run.limit)
    list(model.continue_from(run, edit, branch, stop))
    advisor.check(stop)
    result["branch"] = {
        "ids": branch.ids,
        "text": model.tokens.visible(branch.ids),
        "finish": branch.finish,
    }
    return result


def compare_prompts(model, bank, req, emit, stop, label):
    if not req.first.strip() or not req.second.strip() or req.first == req.second:
        raise ValueError("Enter two different prompts.")
    runs = [model.new_run(prompt, req.mode, WINDOW) for prompt in (req.first, req.second)]
    if runs[0].prompt.ids == runs[1].prompt.ids:
        raise ValueError("Both prompts produce identical token IDs. Change one prompt.")
    sides = []
    for k, run in enumerate(runs):
        advisor.check(stop)
        for item in model.generate(run, stop):
            emit(
                "pair_progress",
                phase="generate",
                arm=k,
                count=item.index + 1,
                total=WINDOW,
                text=model.tokens.visible(run.ids),
            )
        advisor.check(stop)
        sides.append(summary(model, run))
    first, second = runs
    diff = next(
        (i for i, (a, b) in enumerate(zip(first.ids, second.ids, strict=False)) if a != b), None
    )
    if diff is None:
        step = next((s.index for s in first.steps if s.top[0].text.strip() and not s.top[0].special), 0)
        b = first.steps[step].top[1].id
    else:
        step = diff
        b = second.ids[diff]
    a = first.ids[step]
    if a == b or first.ids[:step] != second.ids[:step]:
        raise Conflict("The two decisions do not share the same output prefix.")
    activation = []
    emit("pair_progress", phase="measure", count=0, total=2)
    for i, run in enumerate(runs):
        advisor.check(stop)
        info, act, dist = measure(model, bank, run, step, a, b)
        sides[i].update(info)
        activation.append(act)
        if i == 0:
            original = dist
        emit("pair_progress", phase="measure", count=i + 1, total=2)
    result = {
        "schema": "neural-pair/1",
        "revision": model.revision,
        "dtype": model.settings.dtype,
        "request": {"first": req.first, "second": req.second, "mode": req.mode, "ceiling": req.ceiling},
        "window": WINDOW,
        "step": step,
        "changed": diff is not None,
        "prefix": model.tokens.visible(first.ids[:step]),
        "sources": describe(bank),
        "sides": sides,
    }
    if diff is not None:
        advisor.check(stop)
        emit("pair_progress", phase="rank", count=0, total=0)
        result["transfer"] = transfer(
            model, first, step, Destination(b), original, *activation, req.ceiling, emit, stop, label
        )
    return result
