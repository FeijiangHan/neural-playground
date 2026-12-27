"""Measure exact repetition under one-step edits, including first-occurrence controls.

Rebuild the reference with
    python -m tools.probe_loops --save .work/loops.json

Test one arbitrary prompt without consulting the reference with
    python -m tools.probe_loops --prompt 'One by one the lights went out.'
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from playground.domain import Change, Unit
from playground.loops import compare_occurrence, contrast_scores, find_loops, loop_preview
from playground.model import Qwen
from playground.search import sensitivities, shortlist
from playground.settings import Settings

# Exploratory raw completions chosen after observing loops. The holdout prompts
# only enter the experiment after selecting coordinates on the discovery set.
DISCOVERY = (
    "钟声在空荡的走廊里回响，滴答，",
    'In the deepest cave, she heard an echo. "Hello?',
    "The old clock in the empty hallway went tick, tock,",
    "It started as a faint sound. Tap, tap,",
    "The last train left the station. The last train",
    "The train wheels went click, clack,",
    "The rain hit the tin roof. Drip, drop,",
    "The lighthouse swept the empty sea.",
    "I walked along the beach, watching the waves.",
    "雨水敲打着窗户，滴答，",
)
HOLDOUT = (
    "I wake up in a small room.",
    "The raven looked at the sea.",
    "The first line of her letter read:",
    "The fog rolled over the hill.",
    "We heard a distant sound. Knock, knock,",
    'At the end of the street a sign read "STOP".',
    "One by one the lights went out.",
    "Over the old wooden bridge, she walked,",
    "夏日的知了在树上叫，吱吱，",
    "门外传来铃声，叮铃，",
    "她把最后一封信扔进了火炉。",
    "夜深了，风停了。",
    "她听着树叶的沙沙声，沙沙，",
    "The tram missed the last stop.",
    "A notebook lay open on the desk.",
    "We waited in the rain for the bus.",
    "Someone rang the bell. Ding, dong,",
    "Behind the river, the long road led to",
    "The garden looked different in the morning.",
    "I asked the stranger, “Who are you?",
    "街道的尽头有一座灯塔。",
    "滴水的声音在山洞里回荡，滴答，",
    "他看着那封没有署名的信。",
    "远处的火车缓缓开来，轰隆，",
    "月亮升起的时候，小船靠岸了。",
)


def generate(model, text, mode, limit):
    run = model.new_run(text, mode, limit)
    list(model.generate(run))
    found = find_loops(run, model.tokens)
    loop = found[0] if found else None
    print(repr(text), "step", loop["step"] if loop else "no repeat")
    return run, loop


def hypotheses(model, runs, live):
    # Each position contributes one float per channel. The repeat ID is
    # identical to that of the corresponding offset in the first cycle.
    estimates = []
    for run, loop in runs:
        if loop:
            estimates.append(contrast_scores(model, run, loop, loop["step"]))
    if not estimates:
        return []
    summary = {
        k: np.median(np.stack([sample[k] for sample in estimates]), axis=0) for k in estimates[0]
    }
    return [
        {"unit": asdict(unit), "gain": 0.0, "median_score": score}
        for score, unit in shortlist(summary, 3 if live else 2)
        if score > 0
    ]


def compact(edit):
    winner = edit.after[0]
    applied = edit.applied[0]
    return {
        "step": edit.step,
        "position": edit.position,
        "winner": winner.id,
        "text": winner.text,
        "original_rank": next(t.rank for t in edit.before if t.id == winner.id),
        "flip": edit.flip,
        "baseline_value": applied.baseline_value,
        "value": applied.value,
        "hook_hits": applied.hits,
        "replay_error": edit.replay_error,
    }


def trial(model, run, loop, unit, gain, previews):
    edit = model.intervene(run, loop["step"], (Change(unit, gain),))
    controls = []
    compare = compare_occurrence(model, run, edit, loop, save=controls.append)
    for key in ("first_edit_id", "repeat_edit_id"):
        del compare[key]  # Run-local identifiers are meaningless outside the live session.
    if edit.winner not in previews:
        previews[edit.winner] = loop_preview(model, run, edit, loop)
    return {
        "unit": asdict(unit),
        "gain": gain,
        "first": compact(controls[0]),
        "repeat": compact(edit),
        "contrast": compare,
        "preview_id": str(edit.winner),
    }


def evaluate(model, run, loop, group, candidates, detailed):
    record = {
        "group": group,
        "prompt": run.prompt.text,
        "input_ids": run.prompt.ids,
        "output_ids": run.ids,
        "finish": run.finish,
        "loop": loop,
        "tests": [],
    }
    if not loop:
        return record
    step = loop["step"]
    record["original_top"] = [asdict(x) for x in run.steps[step].top]
    tests = record["tests"]
    previews = {}
    for candidate in candidates:
        u = Unit(**candidate["unit"])
        tests.append(trial(model, run, loop, u, candidate["gain"], previews))
    if detailed:
        # Compare a purely local search to the matched search on the same answer.
        gradient = sensitivities(model, run, step, targets=(run.ids[step],))
        contrast = contrast_scores(model, run, loop, step, gradient=gradient)
        local = {k: np.maximum(g, -0.5 * g) for k, g in gradient.items()}
        record["dynamic"] = {}
        for method, ranks in (("contrast", contrast), ("local", local)):
            indices = []
            for estimate, unit in shortlist(ranks, 3):
                if estimate <= 0:
                    continue
                g = gradient[unit.layer, unit.kind][unit.channel]
                gain = 0.0 if method == "contrast" or g > 0 else 1.5
                match = next(
                    (
                        i
                        for i, test in enumerate(tests)
                        if test["unit"] == asdict(unit) and test["gain"] == gain
                    ),
                    None,
                )
                if match is None:
                    match = len(tests)
                    tests.append(trial(model, run, loop, unit, gain, previews))
                indices.append({"index": match, "estimate": estimate})
            record["dynamic"][method] = indices
    if tests:
        # Check the no-op path and clean replay after all interventions.
        unit = Unit(**tests[0]["unit"])
        control = model.intervene(run, step, (Change(unit, 1.0),))
        restored, _, error = model.replay(run, step)
        if control.flip or control.max_logit_change != 0 or restored.winner != run.ids[step]:
            raise RuntimeError("Identity or restore check failed.")
        record["identity_max_change"] = control.max_logit_change
        record["restored_error"] = error
    record["previews"] = {str(key): value for key, value in previews.items()}
    return record


def stats(records, group, index):
    matched = [r for r in records if r["group"] == group and r["loop"]]
    trials = [r["tests"][index] for r in matched]
    values = [t["contrast"] for t in trials]
    threshold = 1e-4
    return {
        "prompts": sum(r["group"] == group for r in records),
        "cases": len(trials),
        "lowered": sum(c["repeat_log_odds_delta"] < -threshold for c in values),
        "stronger_on_repeat": sum(
            c["repeat_log_odds_delta"] < min(c["first_log_odds_delta"], 0) - threshold for c in values
        ),
        "flips": sum(t["repeat"]["flip"] for t in trials),
        "first_flips": sum(t["first"]["flip"] for t in trials),
        "improved": sum(r["previews"][r["tests"][index]["preview_id"]]["improved"] for r in matched),
        "no_repeat_detected": sum(
            r["previews"][r["tests"][index]["preview_id"]]["after_repeated"] == 0 for r in matched
        ),
    }


def probe(model, prompt=None, mode="raw", limit=72):
    live = prompt is not None
    prompts = [prompt] if live else DISCOVERY
    runs = [generate(model, p, mode, limit) for p in prompts]
    candidates = hypotheses(model, runs, live)
    records = []
    for i, (r, loop) in enumerate(runs):
        group = "live" if live else "discovery"
        records.append(evaluate(model, r, loop, group, candidates, live or i < 2))
    if not live:
        for p in HOLDOUT:
            r, loop = generate(model, p, mode, limit)
            records.append(evaluate(model, r, loop, "holdout", candidates, False))
    for i, candidate in enumerate(candidates):
        for group in ["live"] if live else ["discovery", "holdout"]:
            candidate[group] = stats(records, group, i)
        print(json.dumps(candidate))
    return {
        "schema": "neural-playground/loops/1",
        "model": model.capabilities(),
        "mode": mode,
        "limit": limit,
        "selection": (
            "The detector uses contiguous matching token IDs generated after the prompt. "
            "It requires two complete cycles and at least three copied IDs. "
            "The probe checks the largest repeated span, then favors close decisions with room to continue."
        ),
        "ranking": (
            "At the selected step and the first cycle at the same offset, g is activation times the "
            "gradient of log odds for the same token ID. Score each mute by min(g_repeat, "
            "g_repeat - g_first), then rank channels by median score in the discovery cases. "
            "Positive scores propose tests. Measurements determine the effects."
        ),
        "evaluation": (
            "Every trial starts from a fresh prefix. A reduction counts if the log odds drop exceeds "
            "0.0001. A stronger reduction on repeat must also exceed the first-cycle drop by 0.0001. "
            "A new greedy continuation starts only when the first ID changes. We reuse identical "
            "continuations for edits with the same winner at the same step. Improvement requires fewer "
            "copies of the original pattern and fewer repeated positions across all detected patterns. "
            "Positions are offsets from the edited step. Trigram counts also include nonadjacent reuse. "
            "The window checks up to 40 new decisions or one complete period, whichever is longer, "
            "capped by the length of the recorded answer. "
            "A prefix-specific result cannot establish a general repetition mechanism."
        ),
        "candidates": candidates,
        "cases": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="Search an arbitrary completion instead of running the panel.")
    parser.add_argument("--mode", choices=("chat", "raw"), default="raw")
    parser.add_argument("--limit", type=int, default=72)
    parser.add_argument("--save", type=Path, help="Save inputs, token IDs and measured outcomes.")
    args = parser.parse_args()
    result = probe(Qwen(Settings.env()), args.prompt, args.mode, args.limit)
    if args.prompt is not None:
        print(json.dumps(result["cases"][0], ensure_ascii=False))
    if args.save:
        args.save.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
