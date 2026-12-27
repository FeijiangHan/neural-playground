"""A changed token is insufficient evidence of a corrected answer."""

import json
from dataclasses import asdict

import pytest

from playground import checks
from playground import contracts as c
from playground.domain import uid
from playground.service import Workbench
from tools.check_study import collect

pytestmark = pytest.mark.model


def experiment(model, prompt, mode, step=0, targets=()):
    b = Workbench(model)
    session = uid()
    b.run(
        c.Start(session_id=session, job_id=uid(), mode="chat", prompt=prompt, max_new_tokens=192),
        lambda *a, **kw: None,
        lambda: False,
    )
    r = b.sessions[session].run
    state = asdict(r)
    binding = {"session_id": session, "run_id": r.run_id}
    events = collect(
        b.investigate,
        c.Investigate(**binding, job_id=uid(), step=step, mode=mode, audit=True, targets=list(targets)),
    )
    json.dumps(events, allow_nan=False)
    proof = next(e for e in events if e["event"] == "verified")
    study = next(e["field"] for e in events if e["event"] == "field")
    e = next(
        e["edit"]
        for e in events
        if e["event"] == "tested" and e["edit"]["edit_id"] == proof["recommended"]
    )
    audit = proof["audit"]
    rows = audit["rows"]
    n = len(e["applied"])
    assert len(rows) == 2**n == len({tuple(r["included"]) for r in rows})
    for row in rows:
        if 0 < len(row["included"]) < n and row["winner"] != e["a"]:
            subset = b.sessions[session].get_edit(row["edit"]["edit_id"])
            assert subset.winner == row["winner"]
            assert [a.unit for a in subset.applied] == [
                type(subset.applied[0].unit)(**e["applied"][j]["unit"]) for j in row["included"]
            ]
        else:
            assert "edit" not in row
    assert rows[0]["winner"] == e["a"] and rows[0]["max_change"] == 0
    assert rows[-1]["winner"] == e["winner"] and rows[-1]["lead"] == pytest.approx(e["margin_after"])
    assert len([ev for ev in events if ev["event"] == "auditing"]) == len(rows)
    if model.settings.dtype == "float32":
        direct = audit["direct"]
        assert len(direct["selected"]) == n
        assert direct["gap"] == pytest.approx(
            sum(direct[k] for k in ("embedding", "mlp", "ov")), abs=5e-4
        )
        assert rows[0]["target_gap"] == pytest.approx(direct["gap"], abs=1e-4)
    assert asdict(r) == state
    assert proof["preview"]["ids"][0] == e["winner"]
    return b, {**binding, "study_id": study["study_id"], "edit_id": e["edit_id"]}, r, e, proof


def control(b, binding, prompt):
    record = collect(b.recheck, c.Recheck(**binding, prompt=prompt, job_id=uid()))
    return next(e for e in record if e["event"] == "rechecked")


def test_repair_leaves_success_and_failure_distinct(qwen):
    if qwen.settings.dtype != "float32":
        pytest.skip("Development examples were selected on the pinned FP32 model.")
    for p, correct in [("2047 + 958", True), ("123 * 456", False)]:
        b, binding, r, e, proof = experiment(
            qwen, "What is " + p + "? Reply with just the number.", "calculation"
        )
        assert checks.arithmetic(r, qwen.tokens)["step"] == e["step"]
        assert proof["preview"]["improved"] is correct
        assert e["flip"]
        answer = qwen.tokens.visible(r.ids[: e["step"]] + tuple(proof["preview"]["ids"]))
        assert checks.correct_number(answer, checks.calculate(r.prompt.text)) is correct
        if correct:
            original = asdict(r)
            neg = control(b, binding, "What is 1100 + 920? Reply with just the number.")
            assert neg["status"] == "kept" and neg["before"] == neg["after"] == "2020"
            assert neg["identity_error"] == 0
            assert (
                control(b, binding, "What is 2047 + 953? Reply with just the number.")["status"]
                == "skipped"
            )
            with pytest.raises(ValueError, match="different prompt"):
                control(b, binding, r.prompt.text)
            assert asdict(r) == original


def test_count_joint_probe_aligned_by_letter_not_absolute_index(qwen):
    if qwen.settings.dtype != "float32":
        pytest.skip("The counterexample was selected on the pinned FP32 model.")
    b, key, r, e, proof = experiment(qwen, "How many r's are in strawberrry?", "count")
    assert proof["preview"]["improved"] and proof["audit"]["direct"]["target"]["text"].strip() == "r"
    assert proof["audit"]["direct"]["target"]["rank"] > 2
    assert len(e["applied"]) > 1
    assert min(len(p["included"]) for p in proof["audit"]["rows"] if p["winner"] == e["winner"]) == 2
    baseline = asdict(r)
    neg = control(b, key, "How many r's are in strawberry?")
    assert neg["status"] == "kept" and neg["reported"] == neg["expected"] == "3"
    assert neg["edit"]["step"] != e["step"]
    for source, other in zip(e["applied"], neg["edit"]["applied"], strict=True):
        assert source["unit"] == other["unit"] and source["gain"] == other["gain"]
    assert neg["original"][: neg["edit"]["step"]] == neg["edited"][: neg["edit"]["step"]]
    assert asdict(r) == baseline
    stopped = []
    b.recheck(
        c.Recheck(**key, prompt="How many r's are in strawberry?", job_id=uid()),
        lambda k, **data: stopped.append((k, data)),
        lambda: True,
    )
    assert stopped[-1][1]["finish"] == "stopped"
    assert not any(site.module._forward_pre_hooks for site in qwen.sites.values())


def test_replacement_uses_user_reference_only_at_clicked_step(qwen):
    b, key, r, e, proof = experiment(qwen, "I love you", "replace", step=1, targets=["'m"])
    assert proof["preview"]["improved"] == proof["preview"]["after"].lstrip().startswith("'m")
    assert r.prompt.text == "I love you"
    assert e["step"] == 1
    with pytest.raises(ValueError, match="Only counting"):
        control(b, key, "I hate you")
