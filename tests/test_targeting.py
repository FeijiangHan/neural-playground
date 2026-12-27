"""Exact-target checks use the same real model as the browser sessions."""

from math import log

import pytest
from pydantic import ValidationError

from playground import contracts as c
from playground.domain import Change, uid
from playground.search import target_slopes
from playground.service import Workbench
from playground.targeting import literal_plan, rank_units, requested_pair


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("让 “don” 变成 “hate”", ("don", "hate")),
        ("Can you change 'I' to '我'?", ("I", "我")),
        ("don → hate", ("don", "hate")),
        ("I->我", ("I", "我")),
        ("Why did it say 'I' instead of '我'?", None),
        ("我", None),
    ],
)
def test_explicit_pair(question, expected):
    assert requested_pair(question) == expected


def test_limit_is_opt_in_and_bounded():
    keys = {"session_id": uid(), "job_id": uid(), "run_id": uid(), "step": 0}
    assert c.Investigate(**keys).target_limit is None
    for value in (1, 101, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            c.Investigate(**keys, target_limit=value)


def session(qwen):
    bench = Workbench(qwen)
    sid = uid()
    bench.run(
        c.Start(session_id=sid, job_id=uid(), mode="chat", prompt="Do you love me?", max_new_tokens=24),
        lambda *args, **kwargs: None,
        lambda: False,
    )
    run = bench.sessions[sid].run
    binding = {"session_id": sid, "run_id": run.run_id}
    return bench, binding, run


@pytest.mark.model
def test_conditional_slope_at_same_prefix(qwen):
    _, keys, run = session(qwen)
    req = c.Investigate(
        **keys, job_id=uid(), mode="seek", step=0, question="don → hate", target_limit=20
    )
    plan = literal_plan(qwen, run, req, "seek", lambda: False)
    assert plan.step == 1 and plan.goal.pieces[0]["text"] == " hate"
    (target,) = plan.goal.ids
    first = rank_units(*target_slopes(qwen, run, 1, target, ()))[0]
    fixed = (Change(first, 2.0),)
    slopes, sizes = target_slopes(qwen, run, 1, target, fixed)
    assert slopes[first.layer, first.kind][first.channel] == 0
    other = rank_units(slopes, sizes)[0]
    assert other != first
    delta = 0.02

    def logp(gain):
        dist, _ = qwen.forward(run.prefix(1), changes=(*fixed, Change(other, gain)))
        return log(float(dist.probs[target]))

    derivative = (logp(1 + delta) - logp(1 - delta)) / (2 * delta)
    if qwen.settings.dtype == "float32":
        assert derivative == pytest.approx(
            float(slopes[other.layer, other.kind][other.channel]), rel=0.025, abs=1e-3
        )


@pytest.mark.model
def test_limit_and_cancel_keep_original_immutable(qwen):
    bench, keys, run = session(qwen)
    original = run.ids
    events = []

    def emit(kind, **data):
        events.append({"kind": kind, **data})

    req = c.Investigate(**keys, job_id=uid(), mode="replace", step=0, targets=["我"], target_limit=1.5)
    bench.investigate(req, emit, lambda: False)
    tests = [e for e in events if e["kind"] == "tested"]
    assert tests and all(a["gain"] <= 1.5 for e in tests for a in e["edit"]["applied"])
    result = next(e for e in events if e["kind"] == "verified")
    if qwen.settings.dtype == "float32":
        assert not result["preview"] or not result["preview"]["improved"]
    assert events[-1]["finish"] == "complete" and run.ids == original
    if result["recommended"]:
        goal = next(e for e in events if e["kind"] == "objective")["goal"]
        field = next(e for e in events if e["kind"] == "field")["field"]
        follow = c.Transfer(
            **keys,
            job_id=uid(),
            study_id=field["study_id"],
            edit_id=result["recommended"],
            prompt="Do you like music?",
            adapt=True,
        )
        bench.transfer(follow, emit, lambda: False)
        transfer = events[-2]
        if transfer["result"]:
            assert transfer["result"]["edit"]["b"] == goal["ids"][0]
            assert transfer["local"]["trials"]
            assert all(x["gain"] <= 1.5 for t in transfer["local"]["trials"] for x in t["changes"])
    events.clear()
    req = c.Investigate(
        **keys, job_id=uid(), mode="ask", step=0, question="“don”变成“hate”", target_limit=20
    )
    bench.investigate(
        req, emit, lambda: any(e.get("reason", "").startswith("adaptive") for e in events)
    )
    assert events[-1]["finish"] == "stopped"
    assert next(e for e in events if e["kind"] == "located")["step"] == 1
    assert not any(e["kind"] == "verified" for e in events)
    assert run.ids == original
    assert not qwen.model.get_input_embeddings()._forward_hooks
    assert not any(site.module._forward_pre_hooks for site in qwen.sites.values())


@pytest.mark.model
def test_balance_tracks_measured_effect_while_respecting_cap(qwen):
    import numpy as np
    import torch

    from playground.balance import derivatives, proposal

    _, keys, run = session(qwen)
    req = c.Investigate(**keys, job_id=uid(), mode="seek", step=1, question="hate", target_limit=20)
    plan = literal_plan(qwen, run, req, "seek", lambda: False)
    (token,) = plan.goal.ids
    original, _, _ = qwen.replay(run, 1)
    reference = torch.as_tensor(original.probs, device=qwen.device)
    units = rank_units(*target_slopes(qwen, run, 1, token, ()))[:3]
    gains = np.array([1.9, 2.3, 1.3])

    def changes(g):
        return tuple(Change(u, float(v)) for u, v in zip(units, g, strict=True))

    gaps, grads = derivatives(qwen, run.prefix(1), token, changes(gains), reference)
    assert np.isfinite(grads).all() and grads.shape == (4, 3)
    new = proposal(gains, gaps, grads, 0.22, 2.3)
    assert (new >= 0).all() and (new <= 2.3).all()

    def evaluate(g):
        d, _ = qwen.forward(run.prefix(1), changes=changes(g))
        margin = d.gap(token, next(t for t in d.best if t != token))
        tv = 0.5 * np.abs(d.probs - original.probs).sum(dtype=np.float64)
        return np.array([margin, tv])

    assert evaluate(gains)[0] == pytest.approx(float(gaps[0]), abs=2e-5)
    if qwen.settings.dtype == "float32":
        delta = np.array([0.01, 0, 0])
        slope = (evaluate(gains + delta) - evaluate(gains - delta)) / 0.02
        np.testing.assert_allclose(slope, grads[[0, -1], 0], rtol=0.04, atol=0.002)
    assert not any(site.module._forward_pre_hooks for site in qwen.sites.values())
