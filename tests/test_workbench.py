"""Use the same service as FastAPI, with actual text weights and no prerecorded predictions."""

from dataclasses import asdict

import numpy as np
import pytest

from playground import contracts as c
from playground.domain import Branch, Change, Conflict, uid
from playground.search import eligible, find, sensitivities
from playground.service import Workbench

pytestmark = pytest.mark.model


def record(events):
    return lambda kind, **packet: events.append((kind, packet))


def start(b, text, n=12):
    sid = uid()
    events = []
    b.run(
        c.Start(session_id=sid, job_id=uid(), mode="raw", prompt=text, max_new_tokens=n),
        record(events),
        lambda: False,
    )
    assert events[0][0] == "run" and events[-1][0] == "done"
    return {"session_id": sid, "run_id": events[0][1]["run_id"]}


def test_two_sessions_stale_requests_and_projection_browsing(qwen):
    b = Workbench(qwen)
    a = start(b, "echo echo\n  🚇")
    other = start(b, "from django.conf")
    inspect = c.Inspect(**a, index=2, layer=3, kind="full", limit=4)
    first = b.inspect(inspect)
    assert first["replay_error"] == 0
    assert first["total"] == 2048 and len(first["tracks"]) == 48
    assert len(first["items"]) == 4
    row = first["items"][0]
    assert all(r["layer"] == 3 and r["kind"] == "full" for r in first["items"])
    assert row["write"] == pytest.approx(abs(row["activation"]) * row["norm"])
    key = c.Coordinate(layer=3, kind="full", channel=row["channel"])
    view = b.inspect(c.Inspect(**a, index=2, focus=key, channel=12, kind="attention", limit=3))
    assert view["focus"] == row and view["total"] == 24 and view["items"][0]["channel"] == 12
    assert b.inspect(c.Inspect(**a, index=2, source="input"))["position"] == 2
    with pytest.raises(ValueError):
        b.inspect(c.Inspect(**a, index=2, layer=0, kind="full"))
    with pytest.raises(ValueError):
        b.inspect(c.Inspect(**a, index=2, channel=8191))
    joint = c.TestEdit(
        **a,
        step=2,
        changes=[
            c.Modification(**key.model_dump(), gain=0.0),
            c.Modification(layer=4, kind="linear", channel=55, gain=1.5),
            c.Modification(layer=5, kind="mlp", channel=12, gain=0.3),
            c.Modification(layer=5, kind="mlp", channel=33, gain=0.8),
        ],
    )
    edit = b.edit(joint)["edit"]
    second = b.edit(
        c.TestEdit(**other, step=2, changes=[c.Modification(**key.model_dump(), gain=1.0)])
    )["edit"]
    assert len(edit["applied"]) == 4 and second["max_logit_change"] == 0
    assert first == b.inspect(inspect)
    assert all(x["hits"] == 1 for x in edit["applied"])
    with pytest.raises(Conflict):
        b.branch(c.Create(**other, job_id=uid(), edit_id=edit["edit_id"]), record([]), lambda: False)
    new_session = c.Start(
        session_id=a["session_id"], job_id=uid(), prompt="另一段文字", max_new_tokens=2
    )
    b.run(new_session, record([]), lambda: False)
    with pytest.raises(Conflict):
        b.edit(joint)
    with pytest.raises(Conflict):
        b.search(c.Search(**a, job_id=uid()), record([]), lambda: False)
    assert (
        b.export(c.Export(**other, include_prompt=True))["run"]["prompt"]["text"] == "from django.conf"
    )
    b.clear(c.Request(session_id=other["session_id"]))
    with pytest.raises(Conflict):
        b.inspect(c.Inspect(**other, index=0))


def test_visible_flip_clean_branch_and_gradient_coverage(qwen):
    b = Workbench(qwen)
    ctx = start(b, "from django.conf", 22)
    search = c.Search(**ctx, job_id=uid(), positions=2, per_type=2, budget=8)
    r = b.session(search).run
    original = tuple(r.steps)
    events = []
    b.search(search, record(events), lambda: False)
    plan, complete = events[0][1], events[-1][1]
    assert plan["positions"] == eligible(r)[:2]
    assert complete["count"] == 8 and complete["visible"] >= 1
    tested = [data for name, data in events if name == "tested"]
    assert [t["count"] for t in tested] == list(range(1, 9))
    assert all(
        sum(e["edit"]["applied"][0]["unit"]["kind"] == "mlp" for e in tested if e["step"] == index) == 2
        for index in plan["positions"]
    )
    e = b.session(search).get_edit(complete["recommended"])
    assert e.flip and e.visible and e.winner == e.after[0].id and e.winner != e.a
    assert e.replay_error == 0 and e.b == r.steps[e.step].top[1].id
    assert e.delta_margin == pytest.approx(e.margin_after - e.margin_before)
    assert not qwen.model.get_input_embeddings()._forward_hooks
    assert all(p.grad is None for p in qwen.model.parameters())
    for test in tested:
        result = test["edit"]
        assert result["position"] == len(r.prompt.ids) - 1 + result["step"]
        assert len(result["applied"]) == 1 and result["applied"][0]["value"] == 0.0
        assert result["flip"] == (result["winner"] != result["a"])
    # A tiny gain change should have the sign predicted by this candidate's local gradient.
    unit = e.applied[0].unit
    derivative = sensitivities(qwen, r, e.step)[unit.layer, unit.kind][unit.channel]
    perturbed = qwen.intervene(r, e.step, (Change(unit, 0.99),))
    assert np.sign(perturbed.delta_margin) == -np.sign(derivative)
    assert np.isclose(perturbed.delta_margin, -0.01 * derivative, rtol=0.2, atol=0.001)
    packets = []
    b.branch(c.Create(**ctx, job_id=uid(), edit_id=e.edit_id), record(packets), lambda: False)
    terminal = packets[-1][1]
    ids = terminal["ids"]
    assert ids[: e.step] == list(r.ids[: e.step])
    assert ids[e.step] == e.winner
    assert terminal["common"] == e.step
    for i in range(e.step + 1, len(ids)):
        clean, _ = qwen.forward(r.prompt.ids + tuple(ids[:i]))
        assert clean.winner == ids[i]
    export = b.export(c.Export(**ctx, branch_id=terminal["branch_id"], include_prompt=True))
    assert export["edit"] == asdict(e) and export["branch"]["ids"] == ids
    assert original == tuple(r.steps)
    another = tested[-1]["edit"]["edit_id"]
    if another == e.edit_id:
        another = tested[0]["edit"]["edit_id"]
    with pytest.raises(Conflict):
        b.export(c.Export(**ctx, edit_id=another, branch_id=terminal["branch_id"], include_prompt=True))
    assert qwen.replay(r, e.step)[2] == 0


def test_cancel_search_and_branch_are_clean(qwen):
    r = qwen.new_run("A tiny river", "raw", 7)
    list(qwen.generate(r))
    saved = tuple(r.steps)
    events = []
    results = []
    search = c.Search(session_id=uid(), job_id=uid(), run_id=r.run_id, ranking="write")
    find(qwen, r, search, record(events), lambda: len(results) >= 1, results.append)
    assert events[-1][1]["finish"] == "stopped" and len(results) == 1
    e = results[0]
    b = Branch(r.run_id, e.edit_id, e.step, [], r.limit)
    list(qwen.continue_from(r, e, b, lambda: len(b.ids) > e.step))
    assert b.finish == "stopped" and b.ids[e.step] == e.winner
    assert all(not site.module._forward_pre_hooks for site in qwen.sites.values())
    fresh = qwen.new_run(r.prompt.text, "raw", 7)
    list(qwen.generate(fresh))
    assert saved == tuple(fresh.steps)
    limited = c.Search(session_id=uid(), job_id=uid(), run_id=r.run_id, ranking="write", budget=1)
    results = []
    find(qwen, r, limited, record([]), lambda: False, results.append)
    assert len(results) == 1
    # The first step has no visible suffix in a one-token run.
    tiny = qwen.new_run("The", "raw", 1)
    list(qwen.generate(tiny))
    events = []
    find(qwen, tiny, limited, record(events), lambda: False, results.append)
    assert events[-1][1]["count"] == 0 and not events[-1][1]["recommended"]


def test_budgeted_joint_search_and_no_flip_report(qwen):
    b = Workbench(qwen)
    ctx = start(b, "1, 2, 3, 4, 5,", 6)
    req = c.Search(**ctx, job_id=uid(), positions=1, per_type=2, budget=7, ranking="write", groups=True)
    events = []
    b.search(req, record(events), lambda: False)
    s = b.session(req)
    edits = list(s.edits.values())
    last = events[-1][1]
    assert last["count"] == 7 and last["flips"] == last["visible"] == 0
    assert [len(e.applied) for e in edits] == [1, 1, 1, 1, 2, 3, 4]
    assert last["recommended"] == min(edits, key=lambda e: e.delta_margin).edit_id
    for group in edits[4:]:
        direct = qwen.intervene(s.run, group.step, tuple(Change(a.unit, 0.0) for a in group.applied))
        assert direct.after == group.after and direct.delta_margin == group.delta_margin
        assert all(a.hits == 1 and a.value == 0 for a in group.applied)


def test_manual_stop_is_also_the_branch_horizon(qwen):
    b = Workbench(qwen)
    packet = []
    req = c.Start(
        session_id=uid(), job_id=uid(), mode="raw", prompt="The cat and the dog", max_new_tokens=14
    )
    b.run(req, record(packet), lambda: len(packet) >= 5)
    run = b.sessions[req.session_id].run
    assert len(run.steps) == 4 and run.finish == "stopped"
    ctx = {"session_id": req.session_id, "run_id": run.run_id}
    edit = b.edit(
        c.TestEdit(**ctx, step=1, changes=[c.Modification(layer=0, kind="mlp", channel=4, gain=1.0)])
    )["edit"]
    events = []
    b.branch(c.Create(**ctx, job_id=uid(), edit_id=edit["edit_id"]), record(events), lambda: False)
    assert events[0][1]["limit"] == len(run.steps)
    assert tuple(events[-1][1]["ids"]) == run.ids
