"""Check the live projections and counterfactuals against independent full model passes."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from playground.contracts import Pair, PairCheck
from playground.distribution import Distribution
from playground.domain import Change, Conflict, Unit, uid
from playground.lenses import capture_depth
from playground.pairs import proposals
from playground.service import Workbench
from playground.settings import REVISION
from playground.transports import SOURCES, available
from playground.workspace import compare_lenses
from tools.verify import verify_pair


def test_unverified_model_and_damaged_maps_are_not_advertised(tmp_path):
    assert not available(SimpleNamespace(revision="local-unverified"))
    (tmp_path / "j.safetensors").write_bytes(b"not a readout")
    assert available(SimpleNamespace(revision=REVISION), tmp_path) == {}


def test_proposals_handle_zeros_sign_changes_and_caps():
    key = (12, "mlp")
    clean = {key: np.array([0.0, -2.0, 2.0, 1.0, -2.0, 3.0])}
    donor = {key: np.array([0.1, 1.0, 7.0, 1.0, -1.0, 9.0])}
    gradient = {key: np.array([8.0, -2.0, 4.0, 5.0, -4.0, 3.0])}
    eligible, candidates = proposals(clean, donor, gradient, 3)
    assert eligible == 2
    assert [tuple(x.unit.channel for x in row) for _, row in candidates] == [(5,), (4,), (5, 4)]
    assert [x.gain for x in candidates[-1][1]] == [3.0, 0.5]
    assert candidates[-1][0] == 8.0


def generate(qwen, text="I love you", n=4, sampling=None):
    run = qwen.new_run(text, "chat", n)
    run.sampling = sampling
    list(qwen.generate(run))
    return run


def clean_hooks(qwen):
    assert not any(site.module._forward_pre_hooks for site in qwen.sites.values())
    assert not any(block._forward_hooks for block in qwen.model.model.layers)
    assert not qwen.model.model.layers[0].input_layernorm._forward_pre_hooks
    assert not qwen.model.get_input_embeddings()._forward_hooks


@pytest.mark.model
@torch.inference_mode()
def test_four_projections_and_one_step_effect(qwen):
    bench = Workbench(qwen)
    assert bench.maps.keys() == SOURCES.keys()
    run = generate(qwen)
    step = 1
    a, b = (x.id for x in run.steps[step].top[:2])
    unit = Unit(23, "mlp", 4771)
    changes = (Change(unit, 0.0),)
    edit = qwen.intervene(run, step, changes)
    study = compare_lenses(qwen, bench.maps, bench.atlas, run, step, b, edit, unit)
    assert study["step"] == step and study["position"] == len(run.prefix(step)) - 1
    assert set(study["tracks"]) == {"logit", "r", "j", "jpp"}
    assert set(study["direction"]["reads"]) >= {"logit", "r", "j", "jpp"}
    with capture_depth(qwen, run.prefix(step)) as (_, hidden):
        original, _ = qwen.forward(run.prefix(step))
    edited, _ = qwen.forward(run.prefix(step), changes=changes)
    # Independently multiply the original matrix by a column. Transposition and
    # off-by-one errors at L15 would pass a last-block-only consistency test.
    for name, table in study["tracks"].items():
        assert len(table["rows"]) == 24
        after = study["steer"]["tracks"][name]
        assert after["rows"][: unit.layer] == table["rows"][: unit.layer]
        assert table["end_error"] <= 1e-4 and after["end_error"] <= 1e-4
        assert after["rows"][-1]["winner"] == edited.winner
        assert after["rows"][-1]["a_prob"] == pytest.approx(edited.probs[a])
        assert table["rows"][-1]["a_prob"] == pytest.approx(original.probs[a])
        vector = hidden[15].reshape(-1)
        if name != "logit":
            m = bench.maps[name][15].to(device=vector.device, dtype=torch.float32)
            vector = (m @ vector.float()).to(vector.dtype)
        actual = qwen.model.lm_head(qwen.model.model.norm(vector[None, None, :]))[0, 0]
        independent = Distribution(actual, qwen.tokens)
        row = table["rows"][15]
        assert [x["id"] for x in row["top"]] == list(independent.best[:3])
        assert row["gap"] == pytest.approx(independent.gap(a, b), abs=1e-4)
        assert row["a_rank"] == independent.token(a).rank
        assert row["b_rank"] == independent.token(b).rank
    assert study["tracks"]["r"]["rows"][22:] == study["tracks"]["logit"]["rows"][22:]
    assert study["steer"]["tv"] == pytest.approx(0.5 * np.abs(edited.probs - original.probs).sum())
    for term in study["steer"]["gains"] + study["steer"]["losses"]:
        i = term["id"]
        assert term["delta"] == pytest.approx(edited.probs[i] - original.probs[i])
    clean_hooks(qwen)


@pytest.mark.model
def test_sampling_unit_polarity_and_inconsistent_edits(qwen):
    bench = Workbench(qwen)
    options = {"temperature": 0.7, "top_k": 20, "top_p": 0.9, "seed": 42}
    run = generate(qwen, n=2, sampling=options)
    picked = run.steps[0].token_id
    rival = next(c.id for c in run.steps[0].top if c.id != picked)
    unit = Unit(19, "full", 1842)
    result = compare_lenses(qwen, bench.maps, bench.atlas, run, 0, rival, unit=unit)
    assert result["a"]["id"] == picked
    assert result["tracks"]["j"]["rows"][-1]["winner"] == run.steps[0].top[0].id
    reads = result["direction"]["reads"]
    assert reads["r"]["source"] == "catalog" and reads["s"]["source"] == "catalog"
    assert "j" not in reads and "jpp" not in reads
    base = generate(qwen)
    edit = qwen.intervene(base, 0, (Change(unit, 0.5),))
    with pytest.raises(Conflict):
        compare_lenses(qwen, {}, None, run, 0, rival, edit)
    with pytest.raises(Conflict):
        compare_lenses(qwen, {}, None, base, 1, base.steps[1].top[1].id, edit)
    with pytest.raises(Conflict):
        compare_lenses(
            qwen, {}, None, base, 0, edit.b, replace(edit, margin_after=edit.margin_after + 1.0)
        )
    with pytest.raises(ValueError):
        compare_lenses(qwen, {}, None, base, 0, edit.a)
    clean_hooks(qwen)


def pair(bench, first, second, stop=lambda: False, **settings):
    req = Pair(session_id=uid(), job_id=uid(), run_id=uid(), first=first, second=second, **settings)
    events = []
    bench.pairs(req, lambda event, **data: events.append((event, data)), stop)
    assert all(row["run_id"] == req.run_id for _, row in events)
    assert events[-1][0] == "done"
    return events[-1][1]


@pytest.mark.model
def test_pair_original_unchanged_control_and_reproduction(qwen):
    bench = Workbench(qwen)
    prefix = "Answer with just Calendar or Maps.\nDinner at the pier at 7. "
    r = pair(bench, prefix + "Get me there.", prefix + "Remind me.")["pair"]
    assert not bench.sessions
    step = r["step"]
    a, b = r["sides"]
    assert r["changed"] and a["ids"][:step] == b["ids"][:step]
    assert a["ids"][step] != b["ids"][step]
    states = []
    for x, k in [(a, "first"), (b, "second")]:
        source = qwen.new_run(r["request"][k], "chat", 24)
        assert x["prompt_ids"] == list(source.prompt.ids)
        ids = source.prompt.ids + tuple(x["ids"][:step])
        dist, taps = qwen.forward(ids, watch=qwen.sites)
        assert dist.winner == x["ids"][step]
        states.append(taps.last)
    t = r["transfer"]
    assert 1 <= len(t["trials"]) <= 12 and t["identity_error"] <= 1e-4
    pick = t["trials"][t["selected"]]
    applied = pick["edit"]["applied"]
    assert {tuple(x["unit"].values()) for x in applied}.isdisjoint(
        tuple(x["unit"].values()) for x in t["control"]["edit"]["applied"]
    )
    for item, other in zip(applied, t["control"]["edit"]["applied"], strict=True):
        assert other["gain"] == item["gain"]
        assert item["unit"]["layer"] == other["unit"]["layer"]
        assert item["unit"]["kind"] == other["unit"]["kind"]
        assert item["baseline_value"] * other["baseline_value"] > 0
    for trial in t["trials"]:
        assert trial["target"]["id"] == b["ids"][step]
        assert len(trial["edit"]["applied"]) <= 4
        for item, d in zip(trial["edit"]["applied"], trial["donor"], strict=True):
            u = Unit(**item["unit"])
            key = u.layer, u.kind
            assert item["hits"] == 1 and item["hook_input"] == float(states[0][key][u.channel])
            assert d == float(states[1][key][u.channel])
            assert item["value"] == pytest.approx(d, abs=1e-4, rel=1e-4)
    assert t["branch"]["ids"][step] == pick["edit"]["winner"]
    if qwen.settings.dtype == "float32" and qwen.device.type == "cuda":
        assert pick["target"]["rank"] == 1 and t["control"]["target"]["rank"] > 1
    clean_hooks(qwen)
    exported = json.loads(json.dumps(r, allow_nan=False))
    assert verify_pair(qwen, exported) == len(t["trials"])
    exported["transfer"]["trials"][0]["donor"][0] += 1
    with pytest.raises(ValueError, match="donor"):
        verify_pair(qwen, exported)
    clean_hooks(qwen)


@pytest.mark.model
def test_matching_outputs_cancel_and_invalid_pair(qwen):
    bench = Workbench(qwen)
    x = "What is 1 + 1? Reply with just the number."
    y = "What is 2 + 0? Reply with just the number."
    record = pair(bench, x, y)["pair"]
    assert not record["changed"] and "transfer" not in record
    assert record["sides"][0]["ids"] == record["sides"][1]["ids"]
    assert pair(bench, x, y, stop=lambda: True)["finish"] == "stopped"
    with pytest.raises(ValueError, match="different"):
        pair(bench, x, x)
    with pytest.raises(ValueError, match="different"):
        pair(bench, " ", y)
    assert not bench.sessions
    clean_hooks(qwen)


@pytest.mark.model
def test_outside_top_five_frozen_prompt_and_incompatible_prefix(qwen):
    bench = Workbench(qwen)
    prefix = "把句子翻译成英文，只输出翻译。\n我开了"
    r = pair(bench, prefix + "灯。", prefix + "车。")["pair"]
    t = r["transfer"]
    choice = t["trials"][t["selected"]]
    a = r["sides"][0]
    assert a["b"]["rank"] > 5 and choice["edit"]["b"] == a["b"]["id"]
    assert choice["target"] in choice["edit"]["after"] and a["b"] in choice["edit"]["before"]
    changes = [dict(**x["unit"], gain=x["gain"]) for x in choice["edit"]["applied"]]
    events = []
    checks = []
    for prompt in [prefix + "门。", "What is two plus three? Reply with just the number."]:
        req = PairCheck(
            prompt=prompt,
            mode="chat",
            run_id=uid(),
            job_id=uid(),
            session_id=uid(),
            prefix=a["ids"][: r["step"]],
            target_id=a["b"]["id"],
            changes=changes,
        )
        bench.pairs(req, lambda event, **data: events.append((event, data)), lambda: False)
        assert events[-1][0] == "done"
        checks.append(events[-1][1]["pair_check"])
    assert checks[0]["compatible"]
    assert checks[0]["before"]["id"] == checks[0]["after"]["id"] == a["b"]["id"]
    tested = [dict(**x["unit"], gain=x["gain"]) for x in checks[0]["edit"]["applied"]]
    assert tested == changes
    assert not checks[1]["compatible"] and "edit" not in checks[1]
    r["checks"] = checks
    assert verify_pair(qwen, r) == len(t["trials"])
    clean_hooks(qwen)
