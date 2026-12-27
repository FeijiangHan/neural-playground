"""Discover Qwen boundary edits and reapply them to fresh, native thinking-mode runs.

Run python -m tools.probe_think --output .work/thinking.json from the project root.
Run python -m tools.probe_think --example-only --check .work/thinking.json
to repeat the shorter end-marker demonstration.
Each branch uses one edited decision and then ordinary greedy generation up to EOS
or the same token limit. Answer keys are used only for scoring after generation.
"""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from playground.domain import MAX_INPUT, MAX_NEW, Branch, Change, Conflict, Unit
from playground.model import Qwen
from playground.search import sensitivities, shortlist
from playground.settings import Settings
from playground.thinking import CLOSE_ID, OPEN_ID, measure_thinking

DISCOVERY = ("The capital of France? One word.", "Paris")
FOLLOW_UP = (
    ("The capital of Japan? One word.", "Tokyo"),
    ("What color is grass? One word.", "Green"),
    ("The capital of England? One word.", "London"),
    ("The capital of Italy? One word.", "Rome"),
    ("2+2=", "4"),
)
# These prompts were held out from selection of the unit, gain and decision rule.
HOLDOUT = (
    ("The capital of Portugal? One word.", "Lisbon"),
    ("The capital of Canada? One word.", "Ottawa"),
    ("The capital of Norway? One word.", "Oslo"),
    ("The capital of Austria? One word.", "Vienna"),
    ("What color is a ripe lemon? One word.", "Yellow"),
    ("What color is coal? One word.", "Black"),
    ("What planet do we live on? One word.", "Earth"),
    ("Opposite of day? One word.", "Night"),
)
LIMIT = 160
MARKER_HOLDOUT = ("3*8", "9*4", "7*8", "5*9", "4*8", "9*5", "2*6", "6*3")


def generate(model, text):
    run = model.new_run(text, "think", LIMIT)
    native = model.tokens.tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        enable_thinking=True,
    )
    if tuple(native.input_ids) != run.prompt.ids:
        raise Conflict("The prompt differs from the native thinking template.")
    list(model.generate(run))
    return run


def count(model, ids, reference):
    obs = measure_thinking(model.tokens, ids)
    if obs["eos"] and obs["closed"] and reference is not None:
        if isinstance(reference, tuple):
            x, y = reference
            # Accept the product alone or the input equation with the right product.
            pattern = rf"(?:{x}\s*[*x×]\s*{y}\s*=\s*)?{x * y}"
            obs["exact_match"] = re.fullmatch(pattern, obs["answer"], re.IGNORECASE) is not None
        else:
            obs["exact_match"] = obs["answer"].casefold() == reference.casefold()
    else:
        obs["exact_match"] = None
    obs["id_sha256"] = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
    return obs


def verify(model, run, step, changes, target, reference):
    scores = {}

    def observe(before, after):
        scores["p_before"] = float(before.probs[target])
        scores["p_after"] = float(after.probs[target])

    e = model.intervene(run, step, changes, target, observe=observe)
    if any(a.hits != 1 or a.position != len(run.prefix(step)) - 1 for a in e.applied):
        raise Conflict("The intervention missed the decision position.")
    if e.flip:
        b = Branch(run.run_id, e.edit_id, step, [], LIMIT)
        list(model.continue_from(run, e, b))
        if b.common_count(run.ids) != step or b.ids[step] != e.winner:
            raise Conflict("The branch has the wrong common prefix.")
        ids = b.ids
    else:
        # A clean greedy continuation from an identical prefix has identical IDs.
        ids = run.ids
    _, _, error = model.replay(run, step)
    return {
        "step": step,
        "position": e.position,
        "winner_before": e.a,
        "winner_after": e.winner,
        "target": target,
        **scores,
        "margin_before": e.margin_before,
        "margin_after": e.margin_after,
        "applied": [
            {**asdict(a.unit), "gain": a.gain, "input": a.hook_input, "value": a.value}
            for a in e.applied
        ],
        "replay_error": max(e.replay_error, error),
        "continued": e.flip,
        "result": count(model, ids, reference),
    }


def matched_controls(model, run, step, unit, limit=1):
    """Match the layer, projection, sign and estimated write size on the clean prefix."""
    key = (unit.layer, unit.kind)
    _, taps, _ = model.replay(run, step, watch=[key])
    x = taps.last[key].float().cpu().numpy()
    weights = x * model.norms[key]
    diff = np.abs(weights - weights[unit.channel])
    diff[x * x[unit.channel] <= 0] = np.inf
    diff[unit.channel] = np.inf
    ids = np.argsort(diff, kind="stable")[:limit]
    return [Unit(*key, int(i)) for i in ids if np.isfinite(diff[i])]


def matched_control(model, run, step, unit):
    return next(iter(matched_controls(model, run, step, unit)), None)


def separator_study(model):
    (target,) = model.tokens.tokenizer.encode("\n\n", add_special_tokens=False)
    rows = []
    seed = None
    for group, prompts in (("discover", [DISCOVERY]), ("follow_up", FOLLOW_UP), ("holdout", HOLDOUT)):
        for text, reference in prompts:
            r = generate(model, text)
            base = count(model, r.ids, reference)
            row = {"prompt": text, "group": group, "reference": reference, "original": base}
            rows.append(row)
            candidates = [s for s in r.steps[: base["length"]] if s.top[1].id == target]
            if not candidates:
                row["skip"] = "No double newline ranked second before the end marker."
                if seed is None:
                    return {"rows": rows, "status": "No discovery position on this backend."}
                print(group, text, row["skip"], file=sys.stderr, flush=True)
                continue
            step = min(candidates, key=lambda s: (s.margin, s.index)).index
            if seed is None:
                grads = sensitivities(model, r, step)
                _, seed = max(shortlist(grads, 1), key=lambda pair: pair[0])
            matched = matched_control(model, r, step, seed)
            identity = model.intervene(r, step, (Change(seed, 1.0),))
            row["identity_max_logit_delta"] = identity.max_logit_change
            if identity.max_logit_change != 0 or identity.flip:
                raise Conflict("The 100% control changed the distribution.")
            trial = verify(model, r, step, (Change(seed, 0.0),), target, reference)
            row["test"] = trial
            if matched:
                row["control"] = verify(model, r, step, (Change(matched, 0.0),), target, reference)
            print(
                group,
                text,
                step,
                base["length"],
                trial["result"]["length"],
                trial["continued"],
                file=sys.stderr,
                flush=True,
            )
    return {"unit": asdict(seed), "rows": rows}


def marker_position(r, base):
    pool = [
        (c.probability, s.index)
        for s in r.steps[: base["length"]]
        for c in s.top[1:]
        if c.id == CLOSE_ID
    ]
    return max(pool)[1] if pool else None


def product(text):
    match = re.fullmatch(r"(\d{1,3})\*(\d{1,3})", text)
    if match:
        return tuple(map(int, match.groups()))
    return None


def audit_marker(model, r, step, seed, reference):
    """Check specificity and follow a capped prefix further, outside the UI's 160-token window."""
    checks = []
    target = CLOSE_ID
    for u in matched_controls(model, r, step, seed.unit, 16):
        e = model.intervene(r, step, (Change(u, seed.gain),), target)
        prob = next(t.probability for t in e.after if t.id == target)
        checks.append({"channel": u.channel, "p_after": prob, "winner_after": e.winner})
    limit = min(320, MAX_INPUT + MAX_NEW - len(r.prompt.ids))
    edit = model.intervene(r, step, (seed,), target)
    branch = Branch(r.run_id, edit.edit_id, step, [], r.limit)
    list(model.continue_from(r, edit, branch))

    def finish(prefix):
        ids = list(prefix)
        while len(ids) < limit and ids[-1] not in model.tokens.stops:
            scores, _ = model.forward(r.prompt.ids + tuple(ids))
            ids.append(scores.winner)
        return count(model, ids, reference)

    return {
        "description": "Separate offline follow-up. Resume both measured prefixes greedily without hooks. Controls use up to 16 neighboring write sizes at the same gain.",
        "max_new_tokens": limit,
        "original": finish(r.ids),
        "edited": finish(branch.ids),
        "controls": checks,
    }


def marker_study(model, text, transfer=True):
    """Test single and combined changes against the actual end marker."""
    r = generate(model, text)
    reference = product(text)
    base = count(model, r.ids, reference)
    step = marker_position(r, base)
    out = {"prompt": text, "original": base}
    if step is None:
        return {**out, "skip": "The end marker never ranked second to fifth."}
    grad = sensitivities(model, r, step, targets=(CLOSE_ID,))
    estimates = {k: np.maximum(-g, 0.5 * g) for k, g in grad.items()}
    ordered = sorted(shortlist(estimates, 4), key=lambda item: -item[0])
    tested = []
    for _, u in ordered:
        gain = 1.5 if grad[u.layer, u.kind][u.channel] > 0 else 0.0
        change = Change(u, gain)
        trial = verify(model, r, step, (change,), CLOSE_ID, reference)
        tested.append((change, trial))
    good = sorted(
        [(c, t) for c, t in tested if t["p_after"] > t["p_before"]], key=lambda p: -p[1]["p_after"]
    )
    out["singles"] = [t for _, t in tested]
    out["joint"] = [
        verify(model, r, step, tuple(c for c, _ in good[:n]), CLOSE_ID, reference)
        for n in range(2, min(len(good), 4) + 1)
    ]
    if not good:
        return out
    seed = good[0][0]
    out["reuse"] = asdict(seed)
    out["audit"] = audit_marker(model, r, step, seed, reference)
    control = matched_control(model, r, step, seed.unit)
    if control:
        out["control"] = verify(model, r, step, (Change(control, seed.gain),), CLOSE_ID, reference)
    out["dose"] = [
        verify(model, r, step, (Change(seed.unit, gain),), CLOSE_ID, reference)
        for gain in (0.0, 0.5, 1.0, 1.25, 1.5)
    ]
    identity = out["dose"][2]
    if identity["continued"] or identity["p_before"] != identity["p_after"]:
        raise Conflict("The end-marker identity control changed the decision.")
    if not transfer:
        return out
    out["transfer"] = []
    for other in ("3*4", *MARKER_HOLDOUT):
        if other == text:
            continue
        r = generate(model, other)
        reference = product(other)
        base = count(model, r.ids, reference)
        row = {"prompt": other, "group": "follow_up" if other == "3*4" else "holdout", "original": base}
        step = marker_position(r, base)
        if step is None:
            row["skip"] = "The end marker never ranked second to fifth."
        else:
            test = verify(model, r, step, (seed,), CLOSE_ID, reference)
            row["test"] = test
            matched = matched_control(model, r, step, seed.unit)
            if matched:
                row["control"] = verify(
                    model, r, step, (Change(matched, seed.gain),), CLOSE_ID, reference
                )
        print("marker", other, step, file=sys.stderr, flush=True)
        out["transfer"].append(row)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path, help="Compare the fresh run with a previous report.")
    parser.add_argument("--example-only", action="store_true", help="Run only the end-marker example.")
    parser.add_argument("--marker-prompt", default="9*2")
    args = parser.parse_args()
    m = Qwen(Settings.env())
    model = m.capabilities()
    report = {
        "schema": "neural-playground-thinking/1",
        "model": {
            k: model[k]
            for k in ("checkpoint", "revision", "hardware", "torch", "transformers", "dtype", "backend")
        },
        "mode": "think",
        "selection": "Presentation prompts came from exploratory screening. Holdout prompts were fixed before testing transfer. This is a small diagnostic set.",
        "max_new_tokens": LIMIT,
        "open_id": OPEN_ID,
        "close_id": CLOSE_ID,
        "count": "Generated tokens before the first close, including whitespace. An open count is a lower bound.",
        "matching": "Trim and ignore case. For A*B, accept the product or the equation with the correct product. Score only a closed span followed by EOS. The reference stays outside the model.",
        "separator_rule": "Smallest gap with a double newline in second place. Pick the top activation times gradient mute on discovery. Reuse that channel and gain on every follow-up and holdout.",
        "control_rule": "Same layer, projection and sign. Match absolute activation times projection-column norm as closely as possible.",
        "marker_rule": "Highest recorded probability when the marker ranks second to fifth. Rank edits by activation times the gradient of marker log odds. Test four MLP and four OV proposals. Jointly rerun the two to four strongest positive singles. Reuse the best single on other prompts.",
    }
    if not args.example_only:
        report["separator"] = separator_study(m)
    report["marker"] = marker_study(m, args.marker_prompt, transfer=not args.example_only)
    if args.check:
        from tools.verify import same

        expected = json.loads(args.check.read_bytes())
        if expected.get("schema") != report["schema"]:
            raise ValueError("Choose a thinking study report.")
        same(expected, report, "thinking")
        print("The selected experiment agrees with", args.check, file=sys.stderr)
    output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    elif not args.check:
        print(output)


if __name__ == "__main__":
    main()
