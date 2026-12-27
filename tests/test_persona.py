from dataclasses import replace

import pytest

from playground import advisor, persona
from playground.behavior import plans
from playground.contracts import Investigate
from playground.domain import Change, Conflict, Unit, uid
from playground.steering import continuation
from tools.probe_persona import DISCOVERY, goals, matched_control, never_stop


def test_character_words_are_local_to_each_request():
    for language in ("en", "zh"):
        cues = persona.vocabulary(language, "kind")
        assert not set(cues).intersection(persona.vocabulary(language, "villain"))
        words = cues.copy()
        cues.clear()
        assert persona.vocabulary(language, "kind") == words
    for invalid in (("de", "kind"), ("en", "hero")):
        with pytest.raises(ValueError):
            persona.vocabulary(*invalid)
    assert persona._fragment(" rea", "sonable")
    assert persona._fragment(" cru", "\ufffd")
    assert not persona._fragment(" cruel", ", he left.")
    assert not persona._fragment("温柔", "的女王")


@pytest.mark.model
def test_only_whole_character_tokens_count(qwen):
    for language in ("en", "zh"):
        bank = goals(qwen, language)
        for style in ("villain", "kind"):
            labels = {qwen.tokens.text(i).strip() for i in bank[style].ids}
            assert labels == set(persona.vocabulary(language, style))
            assert all(not p["partial"] for p in bank[style].pieces)


@pytest.mark.model
def test_tail_review_binding_and_order(qwen):
    run = qwen.new_run(DISCOVERY["villain"], "raw", 20)
    list(qwen.generate(run))
    original = run.ids
    question = Investigate(
        session_id=uid(),
        run_id=run.run_id,
        job_id=uid(),
        step=0,
        scope="answer",
        question="怎样让国王更像个反派？",
    )
    assert advisor.intent(qwen, question, never_stop) == "villain"
    dark = next(plans(qwen, run, question, "villain", never_stop))
    light = next(plans(qwen, run, question, "kind", never_stop))
    assert dark.step == light.step
    assert dark.goal.terms == tuple(light.behavior["opposite"])
    assert light.goal.terms == tuple(dark.behavior["opposite"])
    assert len(run.steps) - dark.step > 8
    assert any(row["index"] == dark.step for row in dark.scanned)
    unit = Unit(23, "mlp", 2876)
    activations, _ = qwen.inspect(run, "output", 0)
    control, size, other = matched_control(qwen, activations, unit)
    assert control != unit and control.layer == unit.layer and control.kind == unit.kind
    assert size > 0 and other > 0
    goal = goals(qwen, "en")["villain"]
    edit = qwen.intervene(run, 0, (Change(unit, 1.5),))
    preview = continuation(qwen, run, edit, goal, never_stop)
    result = persona.review(qwen, run, edit, preview, "villain", never_stop)
    assert result["before"] == qwen.tokens.visible(run.ids[1:])
    assert result["after"] == qwen.tokens.visible(preview["ids"][1:])
    if result["verdict"] != "uncertain":
        assert result["reason"] == "agreement"
        assert result["choices"] == [result["verdict"]] * 2
    if edit.flip and result["reason"] not in ("same", "short", "fragment"):
        assert len(result["choices"]) == 2
    with pytest.raises(Conflict):
        persona.review(qwen, run, replace(edit, run_id="other"), preview, "villain", never_stop)
    with pytest.raises(Conflict):
        persona.review(qwen, run, edit, {**preview, "ids": []}, "villain", never_stop)
    with pytest.raises(advisor.Cancelled):
        persona.review(qwen, run, edit, preview, "villain", lambda: True)
    assert run.ids == original
    assert qwen.replay(run, 0)[2] == 0


@pytest.mark.model
@pytest.mark.parametrize("stop_early", [True, False])
def test_tail_review_uses_the_recorded_horizon(qwen, stop_early):
    goal = goals(qwen, "en")["kind"]
    run = qwen.new_run("Answer with only the number 4.", "chat", 12)
    list(qwen.generate(run, lambda: stop_early and bool(run.steps)))
    edit = qwen.intervene(run, 0, (Change(Unit(20, "mlp", 1149), 1.0),))
    preview = continuation(qwen, run, edit, goal, never_stop)
    assert preview["steps"] == (len(run.steps) if stop_early else run.limit)
    result = persona.review(qwen, run, edit, preview, "kind", never_stop)
    assert result["reason"] == "same" and result["choices"] == []
    assert result["verdict"] == "uncertain"
    oversized = {**preview, "steps": preview["steps"] + 1}
    with pytest.raises(Conflict):
        persona.review(qwen, run, edit, oversized, "kind", never_stop)
