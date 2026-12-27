"""Guide experiments against native Qwen. Every run uses freshly generated IDs."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from playground import contracts as c
from playground.domain import Conflict, Unit, uid
from playground.reading import choose_steps, local_gradient, signal
from playground.service import Workbench
from tools.check_reading import build_contrast, build_reading, check_reading
from tools.check_study import collect
from tools.verify import same

pytestmark = pytest.mark.model


def start(model, prompt, mode="chat", budget=32, **extra):
    b = Workbench(model)
    sid = uid()
    b.run(
        c.Start(prompt=prompt, mode=mode, session_id=sid, job_id=uid(), max_new_tokens=budget, **extra),
        lambda event, **data: None,
        lambda: False,
    )
    r = b.sessions[sid].run
    return b, r, {"session_id": sid, "run_id": r.run_id}


def report(b, binding, **options):
    events = collect(b.reading, c.Reading(**binding, job_id=uid(), **options))
    json.dumps(events, allow_nan=False)
    return build_reading(events, options)


def clean(model):
    assert not model.model.get_input_embeddings()._forward_hooks
    assert not any(site.module._forward_pre_hooks for site in model.sites.values())
    assert not any(block._forward_hooks for block in model.model.model.layers)


def test_positions_prefix_and_context_are_distinct(qwen):
    b, r, binding = start(qwen, "I love you")
    state = json.dumps(asdict(r))
    s = report(b, binding)
    step = s["step"]
    assert s["signals"] and len(s["steps"]) <= 6 and s["steps"] == sorted(set(s["steps"]))
    if qwen.settings.dtype == "float32":
        assert s["reason"] == "echo" and qwen.tokens.text(r.ids[step]).strip() == "love"
    for row in s["signals"]:
        assert row["a"] == r.ids[row["step"]] and row["a"] != row["b"]
        assert len(row["values"]) == r.prompt.end - r.prompt.start
        assert row["error"] <= 1e-4
        assert all(np.isfinite(v) and v >= 0 for v in row["values"])
        if row["step"] == 0:
            assert row["history"] == 0
    assert s["view"]["rows"][-1]["winner"] == r.ids[step]
    assert s["identity_error"] <= 1e-4
    assert all(t["edit"]["position"] == len(r.prefix(step)) - 1 for t in s["trials"])
    best = next(t["edit"] for t in s["trials"] if t["edit"]["edit_id"] == s["recommended"])
    if s["control"]:
        for recorded, control in zip(best["applied"], s["control"]["applied"], strict=True):
            for key in ("layer", "kind"):
                assert recorded["unit"][key] == control["unit"][key]
            assert recorded["unit"]["channel"] != control["unit"]["channel"]
    i = s["input"]["index"]
    assert r.prompt.start <= i < r.prompt.end
    item = s["input"]["units"][0]
    assert item["activation"] == pytest.approx(item["values"][i - r.prompt.start], abs=1e-4)
    other = collect(
        b.reading, c.CompareInput(**binding, job_id=uid(), prompt="I love jazz", unit=item["unit"])
    )
    assert other[0]["prompt"]["ids"] != r.prompt.ids
    assert other[0]["curve"]["values"][:2] == pytest.approx(item["values"][:2], abs=1e-4)
    assert other[-1]["response"] == qwen.tokens.visible(
        [p["token_id"] for p in other if p["event"] == "comparison_token"]
    )
    assert json.dumps(asdict(r)) == state
    clean(qwen)


def test_byte_fragments_sampling_and_early_stops(qwen, monkeypatch):
    b, r, binding = start(
        qwen,
        "我会唱歌。🌟🌟",
        budget=6,
        sampling=c.Sampling(temperature=1.6, top_p=1.0, top_k=80, seed=56),
    )
    step = next((s.index for s in r.steps if s.token_id != s.top[0].id), 0)
    s = report(b, binding, step=step, index=r.prompt.end - 1)
    assert s["step"] == step and s["view"]["a"]["id"] == r.ids[step]
    assert s["view"]["rows"][-1]["winner"] == r.steps[step].top[0].id
    assert not s["trials"] and "recommended" not in s
    assert len(s["input"]["layers"]) == 24 and s["selection"] == "selected"
    assert choose_steps(qwen, r, step)[1] == step
    with pytest.raises(ValueError):
        b.read_input(c.ReadInput(**binding, index=r.prompt.start - 1))
    monkeypatch.setattr("playground.reading.BACKWARD_LENGTH", 1)
    assert signal(qwen, r, 0)["unavailable"]
    stopped = []
    b.reading(
        c.Reading(**binding, job_id=uid()), lambda event, **d: stopped.append([event, d]), lambda: True
    )
    assert stopped[-1][1]["finish"] == "stopped"
    with pytest.raises(Conflict):
        b.read_input(c.ReadInput(**{**binding, "run_id": uid()}, index=r.prompt.end - 1))
    clean(qwen)


def test_gradient_verifies_actual_scores_and_removes_failed_hooks(qwen, monkeypatch):
    _, r, _ = start(qwen, "from django.conf", mode="raw", budget=5)
    grad = local_gradient(qwen, r, 1)
    assert grad["frame"] == 0 and grad["history"] > 0
    original = qwen._logits

    def changed(ids):
        return original(ids) + 1.0

    monkeypatch.setattr(qwen, "_logits", changed)
    with pytest.raises(Conflict):
        local_gradient(qwen, r, 1)
    clean(qwen)


def dataset():
    sets = json.loads((Path(__file__).parents[1] / "web/src/contrasts.json").read_text())
    return {
        "concept": sets[0]["name"],
        "rows": [dict(zip(("target", "near", "other"), r, strict=True)) for r in sets[0]["rows"]],
        "controls": {"near": "I hate you", "other": "I love jazz"},
    }


def test_fixed_contrast_does_not_see_held_out_prompts(qwen):
    b, run, binding = start(qwen, "I love you")
    reading = report(b, binding)
    opts = dict(**dataset(), step=reading["step"], reference=reading["input"]["units"][0]["unit"])

    def experiment(options):
        events = collect(b.contrast, c.Contrast(**binding, job_id=uid(), **options))
        lock = next(i for i, e in enumerate(events) if e["event"] == "contrast_locked")
        assert sum(e["event"] == "contrast_row" for e in events[:lock]) == 8
        assert sum(e["event"] == "contrast_row" for e in events[lock:]) == 4
        json.dumps(events, allow_nan=False)
        return build_contrast(events, options)

    a = experiment(opts)
    assert a["width"] == 196608
    assert len(a["trials"]) == len(a["candidates"]) >= 4
    assert a["output_position"] == len(run.prefix(reading["step"])) - 1
    assert a["input_position"] == len(run.prompt.ids) - 1
    for candidate, data, trial in zip(a["candidates"], a["results"], a["trials"], strict=True):
        sign = candidate["direction"]
        assert data["input"] == data["probe"]["values"][0]
        assert trial["identity_error"] <= 1e-4
        assert trial["edit"]["applied"][0]["unit"] == candidate["unit"]
        assert trial["edit"]["applied"][0]["baseline_value"] == data["output"]
        for split in [candidate["discovery"], data["holdout"]]:
            wins = sum(
                sign * x > max(sign * y, sign * z) for x, y, z in (r["values"] for r in split["pairs"])
            )
            assert wins == split["wins"]
    changed = json.loads(json.dumps(opts))
    for row in changed["rows"][-4:]:
        row["target"], row["near"] = row["near"], row["target"]
    altered = experiment(changed)
    assert altered["cue"] == a["cue"]
    assert altered["candidates"] == a["candidates"]
    assert altered["results"] != a["results"]
    changed["rows"][-1]["other"] = run.prompt.text
    with pytest.raises(ValueError, match="repeats"):
        experiment(changed)
    # Recompute in a fresh workbench and reject a tampered held-out observation.
    record = b.export(c.Export(**binding, include_prompt=True))
    record["reading"] = {"report": reading, "contrast": a}
    check_reading(qwen, run, record, same)
    a["results"][0]["holdout"]["wins"] += 1
    with pytest.raises(ValueError, match="differs"):
        check_reading(qwen, run, record, same)
    clean(qwen)


def test_repeated_prompt_occurrences_have_their_own_prefix(qwen):
    b, r, binding = start(qwen, "hello love love", mode="raw", budget=4)
    a = b.read_input(c.ReadInput(**binding, index=r.prompt.end - 1))
    assert len(a["units"]) == 4
    assert r.prompt.ids[-1] == r.prompt.ids[-2]
    for item in a["units"]:
        u = Unit(**item["unit"])
        before, _ = qwen.inspect(r, "input", r.prompt.end - 2)
        assert item["values"][-2] == pytest.approx(float(before[u.layer, u.kind][u.channel]), abs=1e-4)
    clean(qwen)


def test_literal_presence_and_absence_rules_ignore_framing(qwen):
    from playground.contrast import apply_rule, sentences, token_rule

    def triple(*texts):
        return [qwen.tokens.prompt(t, "chat") for t in texts]

    rows = [triple("love", "yes", "no"), triple("love", "you", "me")]
    rule = token_rule(rows)
    assert rule["present"] and rule["discovery"] == 2
    assert qwen.tokens.text(rule["id"]) == "love"
    assert apply_rule([triple("love", "love", "me"), triple("love", "you", "me")], rule) == [
        False,
        True,
    ]
    reverse = token_rule([triple("yes", "love", "love"), triple("me", "love", "love")])
    assert reverse["present"] is False and reverse["discovery"] == 2
    assert token_rule([triple("love", "love", "love")]) is None
    assert sentences("1. Done.\nI\n4. 他\n123\n...\n谢谢你", set()) == ["Done.", "谢谢你"]
