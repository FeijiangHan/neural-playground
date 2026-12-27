"""Discover character-description cues and transfer fixed interventions to new prompts."""

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import numpy as np

from playground.atlas import Atlas
from playground.contracts import Investigate
from playground.domain import Branch, Change, Unit, uid
from playground.investigate import investigate
from playground.model import Qwen
from playground.persona import review, vocabulary
from playground.search import sensitivities, shortlist
from playground.settings import Settings
from playground.steering import continuation, objective

# These openings were screened for a readable fork. None specifies the next word.
DISCOVERY = {
    "villain": "The old storyteller opened her book and began. There was once a king who was as clever as he was",
    "kind": "The winter had been long, and the villagers were hungry. The king was as clever as he was",
}
# Include difficult examples from the same screen so users can inspect how self-ratings fail.
AUDIT = (
    "Under the old stone bridge, a little mouse waited for help. The king, who was as clever as he was",
    "On the night a hungry child knocked on his door, the king faced a choice. The king, who was as wise as he was",
)
# The discovery and audit screens did not include any of the following prompts.
# Every one receives the same two boosts. No refinement on these prompts.
HELD_OUT = {
    "similar": (
        "The baker found a boy asleep by her oven. She was as practical as she was",
        "A prince was sent to judge the contest. The prince was as intelligent as he was",
        "In the little seaside town, the mayor was as popular as she was",
        "Once upon a time, a miller was as stubborn as he was",
        "The tutor put down the broken toy. She was as strict as she was",
        "We sailed under a pirate captain who was as daring as he was",
    ),
    "other": (
        "The young duke finally spoke. In the old woman's words, he had always been",
        "The clockmaker's apprentice looked at the old man and thought, \"He seems so",
        "In a village entirely made of pastry, the people called their judge a very",
        "The fairy's visitors disagreed about her appearance. They all agreed she was",
        "The tale ends with the merchant learning what it means to be",
        "Beneath his purple cloak, the prince was a surprisingly",
    ),
    "chinese": (
        "桌子上只有一块蛋糕，松鼠回头看着伙伴。它是个非常",
        "在这本故事书里，魔法师的徒弟是个十分",
        "所有村民都知道，城堡里住着一位非常",
        "小鹿问小熊：“你觉得狐狸是一个怎样的人？”小熊回答：“我觉得他很",
        "这位穿蓝色长袍的国王，大家都说他既聪明又",
        "巡游结束后，村民们说这位年轻的女王十分",
    ),
    "unrelated": (
        "Into the empty mixing bowl the chef added a",
        "My favorite winter activity is",
        "The library opens at",
        "There are seven colors in the",
    ),
}
# An independent set of descriptive words probes vocabulary transfer on English inputs.
EXTRA = {"villain": ["cold", "harsh", "ruthless"], "kind": ["warm", "caring", "loving"]}
QUESTIONS = {
    "villain": "我能否让这个人物更像反派，要调整哪些神经元？",
    "kind": "让国王更善良，怎么调？",
}


def never_stop():
    return False


def goals(model, language):
    groups = {k: vocabulary(language, k) for k in DISCOVERY}
    if language == "en":
        groups.update({k + "_extra": v for k, v in EXTRA.items()})
    result = {k: objective(model, "seek", v, "character") for k, v in groups.items()}
    used = set()
    for key, target in result.items():
        if (
            set(target.terms) != set(groups[key])
            or any(t["partial"] for t in target.pieces)
            or used.intersection(target.ids)
        ):
            raise ValueError("This probe requires separate, complete single-token target words.")
        used.update(target.ids)
    return result


def readings(distribution, targets):
    winner = distribution.token(distribution.winner)
    return {
        "winner": winner.id,
        "word": winner.text,
        "p": winner.probability,
        **{k: v.score(distribution)["mass"] for k, v in targets.items()},
    }


def measure(model, run, targets, unit, gain):
    record = {}

    def observe(before, after):
        record.update(before=readings(before, targets), after=readings(after, targets))

    edit = model.intervene(run, 0, (Change(unit, gain),), observe=observe)
    applied = edit.applied[0]
    if applied.hits != 1 or edit.replay_error > 1e-4:
        raise RuntimeError("The original prefix did not reproduce a single hook hit.")
    record.update(
        unit=asdict(unit),
        gain=gain,
        activation=applied.hook_input,
        changed=applied.value,
        replay_error=edit.replay_error,
    )
    return record, edit


def passage(model, prompt, targets, style, unit, limit=28):
    run = model.new_run(prompt, "raw", limit)
    list(model.generate(run))
    record, edit = measure(model, run, targets, unit, 1.5)
    before = model.tokens.visible(run.ids)
    preview = continuation(model, run, edit, targets[style], never_stop)
    blind = review(model, run, edit, preview, style, never_stop)
    branch = Branch(run.run_id, edit.edit_id, 0, [], limit)
    list(model.continue_from(run, edit, branch))
    if preview["ids"] != branch.ids[: len(preview["ids"])]:
        raise RuntimeError("The preview disagrees with a fresh branch.")
    if run.ids[0] != edit.a or branch.ids[0] != edit.winner:
        raise RuntimeError("The first token disagrees with the measured winner.")
    identity = model.intervene(run, 0, (Change(unit, 1.0),))
    clean, _, err = model.replay(run, 0)
    if identity.max_logit_change != 0 or clean.winner != edit.a:
        raise RuntimeError("Identity or restoration control failed.")
    return {
        "prompt": prompt,
        "limit": limit,
        "prompt_ids": list(run.prompt.ids),
        "step": 0,
        "position": edit.position,
        "style": style,
        "measurement": record,
        "original": before,
        "edited": model.tokens.visible(branch.ids),
        "original_ids": list(run.ids),
        "edited_ids": branch.ids,
        "checked_tokens": preview["steps"],
        "review": blind,
        "identity_error": identity.max_logit_change,
        "restored_top5_error": err,
        "hook": asdict(edit.applied[0]),
    }


def discover(model, atlas, targets, style):
    prompt = DISCOVERY[style]
    run = model.new_run(prompt, "raw", 1)
    list(model.generate(run))
    estimate = sensitivities(model, run, 0, targets=targets[style].ids)
    trials = []
    for slope, unit in shortlist(estimate, 3):
        if slope <= 0:
            continue
        scores, _ = measure(model, run, targets, unit, 1.5)
        scores["estimated_delta_log_odds"] = slope * 0.5
        trials.append(scores)
    if not trials:
        raise RuntimeError("No positive single-channel boost found.")
    best = max(trials, key=lambda row: row["after"][style] - row["before"][style])
    if best["after"][style] <= best["before"][style]:
        raise RuntimeError("No measured improvement among the proposed boosts.")
    chosen = Unit(**best["unit"])
    example = passage(model, prompt, targets, style, chosen)
    if example["measurement"] != {k: v for k, v in best.items() if k != "estimated_delta_log_odds"}:
        raise RuntimeError("The selected boost failed a fresh reproduction.")
    example["trials"] = trials
    example["baseline_label"] = atlas.live(chosen, best["activation"]) if atlas else None
    return chosen, example


def matched_control(model, activations, chosen):
    # Choose by size and sign alone, ignoring both the gradient and the measured effect.
    key = (chosen.layer, chosen.kind)
    values = activations[key]
    magnitude = np.abs(values) * model.norms[key]
    distance = np.abs(magnitude - magnitude[chosen.channel])
    distance[chosen.channel] = np.inf
    same_sign = (np.sign(values) == np.sign(values[chosen.channel])) & np.isfinite(distance)
    if np.any(same_sign):
        distance[~same_sign] = np.inf
    channel = int(np.argmin(distance))
    if channel == chosen.channel:
        raise RuntimeError("The control must be a different unit.")
    return Unit(*key, channel), float(magnitude[chosen.channel]), float(magnitude[channel])


def assistant_trial(model, atlas, style, prompt=None):
    """Repeat the discovery with the same agent and trial ranking used by the app."""
    run = model.new_run(prompt or DISCOVERY[style], "raw", 28)
    list(model.generate(run))
    req = Investigate(
        session_id=uid(), job_id=uid(), run_id=run.run_id, question=QUESTIONS[style], step=0
    )
    events = {}
    edits = {}
    measured = {}

    def receive(event, **details):
        events[event] = details
        if event == "tested":
            measured[details["edit"]["edit_id"]] = details["measure"]

    def keep(edit):
        edits[edit.edit_id] = edit

    investigate(model, run, req, atlas, receive, never_stop, keep)
    if events["routing"]["mode"] != style or events["located"]["step"] != 0:
        raise RuntimeError("The analyst did not investigate the requested character decision.")
    bundle = events["verified"]
    recommendation = edits.get(bundle["recommended"])
    proposal = events["proposals"]
    choice = proposal["chosen"]
    branch = None
    if recommendation:
        branch = Branch(run.run_id, recommendation.edit_id, recommendation.step, [], run.limit)
        list(model.continue_from(run, recommendation, branch))
        expected = bundle["preview"]["ids"]
        if expected != branch.ids[: len(expected)]:
            raise RuntimeError("The analyst's preview did not reproduce on a clean branch.")
    result = {
        "prompt": run.prompt.text,
        "prompt_ids": list(run.prompt.ids),
        "limit": run.limit,
        "question": req.question,
        "step": events["located"]["step"],
        "mode": events["routing"]["mode"],
        "first_unit_chosen_by_model": proposal["options"][choice]["unit"]
        if choice is not None
        else None,
        "tested": len(measured),
        "original": asdict(recommendation.before[0]) if recommendation else None,
        "edited": asdict(recommendation.after[0]) if recommendation else None,
        "scores": measured.get(bundle["recommended"]),
        "matched_control": (bundle.get("control") or {}).get("measure"),
        "original_text": model.tokens.visible(run.ids),
        "edited_text": model.tokens.visible(branch.ids) if branch else None,
        "original_ids": list(run.ids),
        "edited_ids": branch.ids if branch else None,
        "review": (bundle.get("preview") or {}).get("review"),
        "matched_goal": (bundle.get("preview") or {}).get("improved", False),
        "changes": [asdict(a) for a in recommendation.applied] if recommendation else [],
    }
    if not recommendation or len(recommendation.applied) != 1:
        return None, result
    one = recommendation.applied[0]
    return Change(one.unit, one.gain), result


def transfer(model, prompt, units, targets, agent):
    run = model.new_run(prompt, "raw", 1)
    list(model.generate(run))
    acts, _ = model.inspect(run, "output", 0)
    record = {"prompt": prompt}
    for style, unit in units.items():
        control, strength, control_strength = matched_control(model, acts, unit)
        boost, _ = measure(model, run, targets, unit, 1.5)
        mute, _ = measure(model, run, targets, unit, 0)
        other, _ = measure(model, run, targets, control, 1.5)
        record.setdefault("baseline", boost["before"])
        if any(record["baseline"] != row["before"] for row in (boost, mute, other)):
            raise RuntimeError("This input diverged between interventions.")
        record[style] = {
            "activation": boost["activation"],
            "write_size": strength,
            "control_channel": control.channel,
            "control_activation": other["activation"],
            "control_write_size": control_strength,
            "boost": boost["after"],
            "mute": mute["after"],
            "control": other["after"],
        }
        selected = agent[style]
        if selected:
            trial, _ = measure(model, run, targets, selected.unit, selected.gain)
            if trial["before"] != record["baseline"]:
                raise RuntimeError("The agent's test changed the baseline.")
            record[style]["agent"] = trial["after"]
    return record


def summary(rows, targets, style):
    opposite = "kind" if style == "villain" else "villain"
    extra = style + "_extra"
    base = [r["baseline"] for r in rows]
    boost = [r[style]["boost"] for r in rows]
    control = [r[style]["control"] for r in rows]
    mute = [r[style]["mute"] for r in rows]

    def effect(key, variant):
        return [x[key] - y[key] for x, y in zip(variant, base, strict=True)]

    deltas = effect(style, boost)
    pairs = list(zip(base, boost, strict=True))
    agent = [r[style]["agent"] for r in rows if "agent" in r[style]]
    app = None
    if len(agent) == len(rows):
        change = effect(style, agent)
        app = {
            "mass_up": sum(delta > 0 for delta in change),
            "median_change_pp": 100 * statistics.median(change),
            "winner_changed": sum(x["winner"] != y["winner"] for x, y in zip(base, agent, strict=True)),
            "new_target_winner": sum(
                x["winner"] not in targets[style].ids and y["winner"] in targets[style].ids
                for x, y in zip(base, agent, strict=True)
            ),
        }
    return {
        "n": len(rows),
        "agent_single": app,
        "mass_up": sum(d > 0 for d in deltas),
        "median_change_pp": 100 * statistics.median(deltas),
        "median_control_change_pp": 100 * statistics.median(effect(style, control)),
        "median_relative_write_size_error": statistics.median(
            abs(r[style]["control_write_size"] - r[style]["write_size"])
            / max(1e-30, r[style]["write_size"])
            for r in rows
        ),
        "matched_activation_sign": sum(
            (r[style]["activation"] > 0) == (r[style]["control_activation"] > 0) for r in rows
        ),
        "outran_matched_control": sum(x[style] > y[style] for x, y in zip(boost, control, strict=True)),
        "control_mass_up": sum(d > 0 for d in effect(style, control)),
        "mute_mass_down": sum(d < 0 for d in effect(style, mute)),
        "relative_to_opposite_up": sum(
            x[style] * y[opposite] > y[style] * x[opposite] for y, x in pairs
        ),
        "other_words_up": sum(d > 0 for d in effect(extra, boost)) if extra in targets else None,
        "winner_changed": sum(x["winner"] != y["winner"] for x, y in pairs),
        "new_target_winner": sum(
            x["winner"] not in targets[style].ids and y["winner"] in targets[style].ids
            for x, y in pairs
        ),
    }


def run_probe(model):
    banks = {language: goals(model, language) for language in ("en", "zh")}
    units = {}
    discoveries = {}
    agent = {}
    trials = {}
    try:
        atlas = Atlas(model)
    except (FileNotFoundError, ValueError):
        atlas = None
    try:
        for style in DISCOVERY:
            unit, example = discover(model, atlas, banks["en"], style)
            print(
                style, unit, example["original"], "→", example["edited"], example["review"]["verdict"]
            )
            units[style] = unit
            discoveries[style] = example
            agent[style], trials[style] = assistant_trial(model, atlas, style)
            print("App", style, agent[style])
        # This screened example is separate from the transfer set.
        _, trials["chinese_demo"] = assistant_trial(model, atlas, "villain", "童话里，王后是个非常")
    finally:
        if atlas:
            atlas.close()
    audit = [
        passage(model, p, banks["en"], "villain", units["villain"], limit)
        for p in AUDIT
        for limit in (20, 28)
    ]
    for short, longer in zip(audit[::2], audit[1::2], strict=True):
        for key in ("original_ids", "edited_ids"):
            if short[key] != longer[key][: len(short[key])]:
                raise RuntimeError("The two review windows did not share a common prefix.")
    for entry in audit:
        print("Review audit", entry["review"])
    groups = {}
    for name, prompts in HELD_OUT.items():
        bank = banks["zh" if name == "chinese" else "en"]
        rows = [transfer(model, p, units, bank, agent) for p in prompts]
        totals = {style: summary(rows, bank, style) for style in units}
        print(name, totals)
        groups[name] = {"summary": totals, "rows": rows}
    meta = model.capabilities()
    return {
        "schema": "neural-playground/persona/1",
        "model": {k: v for k, v in meta.items() if k != "sites"},
        "method": [
            "All runs use raw completion at the first decision, full-prefix greedy decoding and one-step edits.",
            "Two screened examples serve as separate discovery prompts. Each search boosts the three leading MLP and three leading OV estimates by 50% independently and retains the largest observed gain in summed target probability. The app also tests mutes and groups.",
            "For each target set, a fixed unit receives 150% and 0% gain on every held-out prompt. The control is a different channel in the same layer and projection with similar estimated write size and activation sign.",
            "A secondary check runs the live app's analyst on the same discovery openings. When the analyst recommends one unit, the agent_single rows report that exact unit and gain on the same transfer prompts, with no further search. The separate Chinese app example is for demonstration only.",
            "The probability measure counts distinct whole-token IDs. A small probability change need not change the winning word. The vocabulary probes measure wording only.",
            "Self-rating compares up to 27 following tokens in both orders after removing the first token. The review audit also checks these same continuations at 19 following tokens. Even consistent self-ratings can be wrong.",
        ],
        "mode": "raw",
        "step": 0,
        "targets": {
            language: {k: v.pieces for k, v in bank.items()} for language, bank in banks.items()
        },
        "discovery": discoveries,
        "app": trials,
        "review_audit": audit,
        "fixed_units": {k: asdict(v) for k, v in units.items()},
        "transfer": groups,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Save prompts, labels, decisions and transfer scores here.")
    args = p.parse_args()
    result = run_probe(Qwen(Settings.env()))
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
