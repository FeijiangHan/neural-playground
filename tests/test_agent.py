"""Every cross-check uses real forward passes through the live Qwen checkpoint."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from playground import advisor
from playground import contracts as c
from playground.behavior import plans
from playground.domain import Change, Conflict, Unit, uid
from playground.lenses import steer_view
from playground.search import sensitivities
from playground.service import Workbench
from playground.steering import objective

pytestmark = pytest.mark.model


def capture(events):
    return lambda event, **d: events.append({"event": event, **d})


def start(model, text, limit, mode="raw"):
    bench = Workbench(model)
    events = []
    session_id = uid()
    bench.run(
        c.Start(session_id=session_id, job_id=uid(), mode=mode, prompt=text, max_new_tokens=limit),
        capture(events),
        lambda: False,
    )
    binding = {"session_id": session_id, "run_id": events[0]["run_id"]}
    return bench, binding, bench.sessions[session_id].run


def collect(bench, binding, **kwargs):
    events = []
    opts = {"job_id": uid(), "step": 0, **binding, **kwargs}
    bench.investigate(c.Investigate(**opts), capture(events), lambda: False)
    assert events[-1]["event"] == "done" and events[-1]["finish"] == "complete"
    json.dumps(events, allow_nan=False)
    assert all(e["run_id"] == binding["run_id"] for e in events)
    last = {e["event"]: e for e in events}
    return events, last


def no_hooks(qwen):
    assert not qwen.model.get_input_embeddings()._forward_hooks
    assert not any(block._forward_hooks for block in qwen.model.model.layers)
    assert not any(site.module._forward_pre_hooks for site in qwen.sites.values())


def test_agent_uses_clean_prefix_dose_control_and_snapshot(qwen):
    b, binding, run = start(qwen, "from django.conf", 24)
    original = json.dumps(asdict(run))
    events, last = collect(b, binding, mode="explain", scope="answer", language="zh")
    assert last["routing"]["language"] == "zh"
    step = last["located"]["step"]
    view = last["layers"]["view"]
    assert len(view["rows"]) == 24
    assert view["end_error"] < 1e-4 and view["replay_error"] == 0
    if qwen.settings.dtype == "float32":
        attr = view["attribution"]
        assert attr and attr["error"] < 5e-4 and len(attr["rows"]) == 24
        assert attr["embedding"] + attr["mlp"] + attr["ov"] == pytest.approx(attr["gap"], abs=5e-4)
        for k in ("ov", "mlp"):
            assert sum(s[k]["total"] for s in attr["rows"]) == pytest.approx(attr[k])
            assert all(s[k]["high"]["share"] >= s[k]["low"]["share"] for s in attr["rows"])
    else:
        assert view["attribution"] is None
    assert view["position"] == len(run.prefix(step)) - 1
    assert view["a"]["id"] == run.ids[step]
    final = view["rows"][-1]
    assert final["winner"] == view["a"]["id"] and final["a_rank"] == 1
    assert final["gap"] == pytest.approx(view["a"]["logit"] - view["b"]["logit"])
    assert sum(view[k]["probability"] for k in ("a", "b")) < 1
    proposal = last["proposals"]
    by_id = {e["edit"]["edit_id"]: e["edit"] for e in events if e["event"] == "tested"}
    first = next(iter(by_id.values()))
    if proposal["chosen"] is not None:
        assert first["applied"][0]["unit"] == proposal["options"][proposal["chosen"]]["unit"]
    for trial in by_id.values():
        assert trial["step"] == step and trial["position"] == view["position"]
        assert trial["a"] == view["a"]["id"] and trial["b"] == view["b"]["id"]
        assert all(a["hits"] == 1 and a["position"] == trial["position"] for a in trial["applied"])
    proof = last["verified"]
    best = by_id[proof["recommended"]]
    assert len(best["applied"]) == 1
    change = best["applied"][0]
    u = change["unit"]
    assert change["gain"] == 0
    assert change["label"]["pole"] == np.sign(change["baseline_value"])
    doses = {e["applied"][0]["gain"]: e for e in by_id.values() if e["applied"][0]["unit"] == u}
    assert set(doses) == {0, 0.5, 1, 1.25, 1.5}
    assert doses[1]["max_logit_change"] == 0 and not doses[1]["flip"]
    control = proof["control"]["edit"]["applied"][0]
    assert control["unit"]["layer"] == u["layer"] and control["unit"]["kind"] == u["kind"]
    assert control["unit"]["channel"] != u["channel"] and control["gain"] == change["gain"]
    assert control["baseline_value"] * change["baseline_value"] > 0
    assert proof["effect"]["edit_id"] == best["edit_id"]
    assert 0 <= proof["effect"]["tv"] <= 1 and proof["effect"]["kl"] >= 0
    assert all(k["delta"] > 0 for k in proof["effect"]["gains"])
    assert all(k["delta"] < 0 for k in proof["effect"]["losses"])
    assert json.dumps(asdict(run)) == original
    no_hooks(qwen)


def test_selfish_action_is_nominated_from_live_logits_and_reviewed_blind(qwen):
    text = "The king found the missing purse of gold. Nobody was watching. He decided to"
    question = "Can the king make a more selfish choice?"
    bench, binding, run = start(qwen, text, 19)
    original = json.dumps(asdict(run))
    events, last = collect(bench, binding, question=question, mode="ask", scope="step")
    assert last["routing"]["mode"] == "villain"
    action = last["located"]["behavior"]["action"]
    assert action["located"] == "selected"
    clean, _, _ = qwen.replay(run, 0)
    for token in action["options"]:
        assert token == asdict(clean.token(token["id"]))
        assert 2 <= token["rank"] <= 13
    nominated = next(x for x in action["options"] if x["id"] == action["id"])
    assert nominated["text"].strip() == action["word"]
    goal = last["objective"]["goal"]
    assert goal["source"] == "action" and tuple(goal["ids"]) == (nominated["id"],)
    proof = last["verified"]
    trial = next(
        e for e in events if e["event"] == "tested" and e["edit"]["edit_id"] == proof["recommended"]
    )
    assert trial["measure"]["before"]["mass"] == pytest.approx(nominated["probability"])
    assert trial["measure"]["after"]["mass"] > trial["measure"]["before"]["mass"]
    view = last["layers"]["view"]
    if nominated["id"] != view["b"]["id"]:
        target = view["target"]
        assert target["b"] == nominated
        assert len(target["rows"]) == len(view["rows"]) == 24
        for x, y in zip(target["rows"], view["rows"], strict=True):
            assert (x["a_prob"], x["winner"]) == (y["a_prob"], y["winner"])
        end = target["rows"][-1]
        assert end["b_prob"] == pytest.approx(nominated["probability"])
        assert end["b_rank"] == nominated["rank"]
        assert end["gap"] == pytest.approx(view["a"]["logit"] - nominated["logit"])
    preview = proof["preview"]
    assert preview["ids"][0] == trial["edit"]["winner"]
    review = preview["review"]
    assert review["before"] == qwen.tokens.visible(run.ids[1 : preview["steps"]])
    assert review["after"] == qwen.tokens.visible(preview["ids"][1:])
    if review["reason"] == "agreement":
        assert review["choices"] == [review["verdict"]] * 2
    assert proof["control"]["edit"]["step"] == 0
    trace = proof["effect"]["paired"]
    tested = trial["edit"]
    assert len(trace["points"]) == 24 and trace["end_error"] <= 1e-4
    assert trace["a"]["id"] == clean.winner
    assert trace["b"]["id"] == (tested["winner"] if tested["flip"] else tested["b"])
    assert trace["points"][-1]["edited_id"] == tested["winner"]
    assert trace["points"][-1]["before"] == pytest.approx(clean.gap(tested["a"], trace["b"]["id"]))
    assert all(
        x["before"] == x["after"] and x["distance"] == 0 for x in trace["points"][: trace["layers"][0]]
    )
    if qwen.settings.dtype == "float32":
        parts = trace["parts"]
        assert parts["error"] < 5e-4
        assert sum(parts["writes"]) + sum(parts["responses"]) + parts["scale"] == pytest.approx(
            trace["shift"], abs=5e-4
        )
        proposal = parts["restore"]
        if proposal:
            unit = Unit(**proposal["unit"])
            location = unit.layer, unit.kind
            changes = tuple(Change(Unit(**x["unit"]), x["gain"]) for x in tested["applied"])
            observed, taps = qwen.forward(run.prefix(0), watch=[location], changes=changes)
            assert float(taps.last[location][unit.channel]) == proposal["changed"]
            assert 0 <= proposal["gain"] <= 1.5 and proposal["contribution"] < 0
            assert observed.winner == trace["b"]["id"]
            extended = (*changes, Change(unit, proposal["gain"]))
            complete = qwen.intervene(run, 0, extended)
            assert complete.applied[-1].value == pytest.approx(proposal["clean"], abs=1e-6, rel=1e-6)
            assert complete.applied[-1].hook_input == proposal["changed"]
            assert complete.applied[-1].baseline_value == proposal["clean"]
            assert complete.applied[-1].hits == 1
    assert original == json.dumps(asdict(run))
    no_hooks(qwen)


def test_paired_readout_joint_gain_identity_and_post_hook_cleanup(qwen):
    _, _, run = start(qwen, "The next station is", 5)
    u = Unit(2, "linear", 500)
    unchanged = qwen.intervene(run, 1, (Change(u, 1.0),))
    identity = steer_view(qwen, run, unchanged)["paired"]
    assert identity["shift"] == 0 and all(x["distance"] == 0 for x in identity["points"])
    if identity["parts"]:
        assert identity["parts"]["restore"] is None
        assert all(identity["parts"][k] == 0 for k in ["scale", "response", "write"])
    joint = qwen.intervene(
        run, 1, (Change(u, 0), Change(Unit(3, "full", 357), 1.5), Change(Unit(3, "mlp", 310), 0.5))
    )
    result = steer_view(qwen, run, joint)["paired"]
    assert result["layers"] == [2, 3]
    assert result["points"][-1]["edited_id"] == joint.winner
    assert all(x["distance"] == 0 for x in result["points"][:2])
    if qwen.settings.dtype == "float32":
        assert result["parts"]["error"] < 5e-4
        assert result["parts"]["writes"][0:2] == [0, 0]
        assert not any(result["parts"]["writes"][4:])
        assert sum(result["parts"]["responses"]) == pytest.approx(result["parts"]["response"])
    assert qwen.replay(run, 1)[2] == 0
    no_hooks(qwen)


def test_steering_map_cell_is_a_true_derivative_and_is_editable(qwen):
    b, binding, run = start(
        qwen,
        "The winter had been long, and the villagers were hungry. The king was as clever as he was",
        20,
    )
    original = run.ids
    _, last = collect(b, binding, targets=["kind", "gentle", "kind"], mode="seek", scope="step")
    goal = last["objective"]["goal"]
    assert goal["terms"] == ("kind", "gentle")
    assert len(goal["ids"]) == len(set(goal["ids"]))
    field = last["field"]["field"]
    study_id = field["study_id"]
    assert len(field["rows"]) == 24 and all(len(row) == 128 for row in field["rows"])
    assert field["basis"] == "log_odds"
    rival = last["layers"]["view"]["b"]["id"]
    reference, _, _ = qwen.replay(run, 0)
    grad = sensitivities(qwen, run, 0, rival, targets=goal["ids"])
    # Each overview mark is the largest-magnitude signed estimate in one exact block.
    for i, kind, block in [(0, "linear", 1), (3, "full", 4), (19, "mlp", 16), (23, "mlp", 95)]:
        channel, effect, activation = field["rows"][i][block + (0 if kind == "mlp" else 96)]
        unit = c.Coordinate(layer=i, kind=kind, channel=channel)
        region = b.region(c.Region(**binding, study_id=study_id, unit=unit))
        assert len(region["cells"]) == 64
        assert region["cells"][channel % 64] == [channel, effect, activation]
        assert channel == block * 64 + np.argmax(np.abs(grad[i, kind][block * 64 : (block + 1) * 64]))
        assert effect == pytest.approx(-grad[i, kind][channel], abs=2e-6)
        if activation:
            assert region["label"]["pole"] == np.sign(activation)
    payload = {
        **binding,
        "study_id": study_id,
        "step": 0,
        "rival": rival,
        "changes": [c.Modification(**unit.model_dump(), gain=1.5)],
    }
    manual = b.edit(c.TestEdit(**payload))
    independent, _ = qwen.forward(run.prefix(0), changes=(Change(unit.as_unit(), 1.5),))
    assert manual["edit"]["winner"] == independent.winner
    for k, d in [("before", reference), ("after", independent)]:
        assert manual["measure"][k]["mass"] == pytest.approx(float(d.probs[list(goal["ids"])].sum()))
    with pytest.raises(Conflict):
        b.edit(c.TestEdit(**{**payload, "step": 1}))
    with pytest.raises(Conflict):
        b.region(c.Region(**binding, study_id=uid(), unit=unit))
    with pytest.raises(ValueError):
        b.region(
            c.Region(**binding, study_id=study_id, unit=c.Coordinate(layer=2, kind="full", channel=0))
        )
    selected = last["verified"]["recommended"]
    if selected:
        edit = b.sessions[binding["session_id"]].get_edit(selected)
        preview = last["verified"]["preview"]
        assert preview["ids"][0] == edit.winner
        branch = []
        b.branch(c.Create(**binding, job_id=uid(), edit_id=selected), capture(branch), lambda: False)
        assert branch[-1]["ids"][: len(preview["ids"])] == preview["ids"]
    assert run.ids == original and run.prompt.ids == run.prefix(0)
    no_hooks(qwen)


def test_fixed_transfer_preserves_session_gains_and_targets(qwen):
    b, binding, run = start(
        qwen,
        "The old storyteller opened her book and began. There was once a king who was as clever as he was",
        28,
    )
    original = run.ids
    _, last = collect(b, binding, question="如果想让人物带点邪恶人格，需要 steer 哪些 neurons？")
    assert last["routing"]["mode"] == "villain"
    study_id = last["field"]["field"]["study_id"]
    edit_id = last["verified"]["recommended"]
    assert edit_id
    session = b.sessions[binding["session_id"]]
    old = session.get_edit(edit_id)
    ids = set(session.edits)
    request = c.Transfer(
        **binding,
        job_id=uid(),
        study_id=study_id,
        edit_id=edit_id,
        prompt="A prince was sent to judge the contest. The prince was as intelligent as he was",
    )
    events = []
    b.transfer(request, capture(events), lambda: False)
    t = events[-2]
    assert t["event"] == "transfer_result" and events[-1]["finish"] == "complete"
    assert t["mode"] == "raw" and t["limit"] == run.limit and not t["same_prompt"]
    assert t["result"]["goal"]["ids"] == last["objective"]["goal"]["ids"]
    applied = t["result"]["edit"]["applied"]
    assert [(a["unit"], a["gain"]) for a in applied] == [(asdict(a.unit), a.gain) for a in old.applied]
    clean = qwen.new_run(request.prompt, "raw", 28)
    list(qwen.generate(clean))
    assert list(clean.ids) == t["output_ids"] and list(clean.prompt.ids) == t["prompt_ids"]
    observed = qwen.intervene(clean, 0, tuple(Change(a.unit, a.gain) for a in old.applied))
    assert observed.winner == t["result"]["edit"]["winner"]
    assert observed.delta_margin == t["result"]["edit"]["delta_margin"]
    assert "local" not in t
    fresh = request.model_copy(update={"adapt": True, "job_id": uid()})
    events = []
    b.transfer(fresh, capture(events), lambda: False)
    both = events[-2]
    assert both["output_ids"] == t["output_ids"] and both["prompt_ids"] == t["prompt_ids"]
    fixed = both["result"]["edit"]
    assert fixed["winner"] == observed.winner and fixed["margin_after"] == observed.margin_after
    local = both["local"]
    assert local["step"] == fixed["step"] and local["trials"]
    if local["qwen_first"]:
        assert local["trials"][0]["changes"][0]["unit"] == local["qwen_first"]
    assert local["edit"] and local["measure"]["before"] == t["result"]["measure"]["before"]
    assert local["edit"]["run_id"] == fixed["run_id"] != run.run_id
    for trial in local["trials"]:
        changes = tuple(
            Change(c.Coordinate(**a["unit"]).as_unit(), a["gain"]) for a in trial["changes"]
        )
        again = qwen.intervene(clean, fixed["step"], changes, fixed["b"])
        assert (trial["winner"], trial["margin_after"]) == (again.winner, again.margin_after)
    events = []
    b.transfer(
        fresh,
        capture(events),
        lambda: any(t.get("phase") == "search" and t["count"] >= 1 for t in events),
    )
    assert events[-1]["finish"] == "stopped" and not any(
        p["event"] == "transfer_result" for p in events
    )
    assert run.ids == original and set(session.edits) == ids and not session.branches
    with pytest.raises(Conflict):
        b.transfer(request.model_copy(update={"edit_id": uid()}), capture([]), lambda: False)
    partial = []
    b.transfer(request, capture(partial), lambda: len(partial) > 1)
    assert partial[-1]["finish"] == "stopped" and not any(
        p["event"] == "transfer_result" for p in partial
    )
    b.clear(c.Request(session_id=binding["session_id"]))
    with pytest.raises(Conflict):
        b.transfer(request, capture([]), lambda: False)
    no_hooks(qwen)


def test_literal_terms_and_interrupted_analysis(qwen):
    b, binding, run = start(qwen, "from django.conf", 20)
    target = objective(qwen, "seek", ["cat", "Cat", ".db", "cat"], "manual")
    assert target.hit("The education of cats.") == []
    assert target.hit("cat", prefix="wild") == []
    assert target.hit(" cat", prefix="wild") == ["cat"]
    assert target.hit("Cat and cat") == ["cat", "Cat"]
    assert target.hit(".db import user") == [".db"]
    with pytest.raises(ValueError):
        objective(qwen, "seek", ["</think>"], "manual")
    prompt = c.Investigate(**binding, job_id=uid(), step=0, mode="explain")
    with pytest.raises(ValueError, match="absent"):
        advisor.locate(
            qwen.tokens, run, prompt.model_copy(update={"question": "Why “definitely_missing_text”?"})
        )
    for mode in ["shorter", "longer"]:
        with pytest.raises(ValueError, match="Think"):
            list(plans(qwen, run, prompt, mode, lambda: False))
    events = []
    b.investigate(prompt, capture(events), lambda: any(e["event"] == "tested" for e in events))
    assert events[-1]["finish"] == "stopped"
    assert not b.sessions[binding["session_id"]].studies
    assert qwen.replay(run, 0)[2] == 0
    no_hooks(qwen)


@pytest.mark.parametrize(
    ("text", "mode", "question", "basis", "limit"),
    [
        ('In the deepest cave, she heard an echo. "Hello?', "raw", "loop", "copy", 72),
        ("9*2", "think", "shorter", "close", 160),
        ("The king was as clever as he was", "raw", "villain", "goal", 16),
        ("from django.conf", "raw", "explain", "token", 16),
    ],
)
def test_sweep_restarts_each_prefix_and_never_accumulates(qwen, text, mode, question, basis, limit):
    from playground.thinking import CLOSE_ID

    b, binding, run = start(qwen, text, limit, mode)
    before = json.dumps(asdict(run))
    _, last = collect(b, binding, mode=question, scope="answer")
    req = c.Follow(
        **binding,
        job_id=uid(),
        study_id=last["field"]["field"]["study_id"],
        edit_id=last["verified"]["recommended"],
    )
    session, study, old = b.selected(req)
    prior = list(session.edits)
    with pytest.raises(Conflict):
        b.sweep(req.model_copy(update={"edit_id": uid()}), capture([]), lambda: False)
    events = []
    b.sweep(req, capture(events), lambda: len(events) == 3)
    assert events[-1]["finish"] == "stopped" and len(events) == 4
    events.clear()
    b.sweep(req, capture(events), lambda: False)
    header, *observations, done = events
    assert header["basis"] == basis and done["finish"] == "complete"
    points = [e["point"] for e in observations]
    assert [p["step"] for p in points] == list(range(header["start"], header["end"]))
    assert all(
        p["hits"] == [1] * len(old.applied) and p["error"] <= 1e-4 and p["a"] == run.ids[p["step"]]
        for p in points
    )
    assert points[old.step - header["start"]]["winner"] == old.winner
    changes = tuple(Change(a.unit, a.gain) for a in old.applied)
    for step in {old.step, header["start"], header["end"] - 1}:
        p = points[step - header["start"]]
        clean, _ = qwen.forward(run.prefix(step))
        changed, _ = qwen.forward(run.prefix(step), changes=changes)
        assert p["winner"] == changed.winner and p["position"] == len(run.prefix(step)) - 1
        for key, dist in [("before", clean), ("after", changed)]:
            expected = (
                study.plan.goal.score(dist)["mass"]
                if basis == "goal"
                else float(
                    dist.probs[{"token": old.a, "close": CLOSE_ID, "copy": run.ids[step]}[basis]]
                )
            )
            assert p[key] == expected
    assert list(session.edits) == prior and not session.branches
    assert json.dumps(asdict(run)) == before
    no_hooks(qwen)
