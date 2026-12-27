import pytest

from playground.thinking import CLOSE_ID, OPEN_ID, measure_thinking

pytestmark = pytest.mark.model


def test_native_thinking_template(qwen):
    tok = qwen.tokens.tokenizer
    text = "  ¿Cómo se traduce 'apple' al chino? 用中文回答。  "
    prompt = qwen.new_run(text, "think", 160).prompt
    ids = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
        return_dict=True,
    ).input_ids
    assert prompt.ids == tuple(ids)
    assert prompt.rendered.endswith("<|im_start|>assistant\n<think>\n")
    assert tok.encode("<think>", add_special_tokens=False) == [OPEN_ID]
    assert tok.encode("</think>", add_special_tokens=False) == [CLOSE_ID]
    assert CLOSE_ID not in qwen.tokens.stops
    assert qwen.tokens.visible(prompt.ids[prompt.start : prompt.end]) == text.strip()
    assert qwen.new_run(text, "chat", 1).prompt.rendered.endswith("<think>\n\n</think>\n\n")


def test_end_marker_count_and_limit(qwen):
    tokens = qwen.tokens

    def encode(s):
        return tokens.tokenizer.encode(s, add_special_tokens=False)

    head = encode("one\n\ntwo\n")
    tail = encode("\n\n苹果")
    eos = tokens.tokenizer.eos_token_id
    before = measure_thinking(tokens, head)
    assert before["length"] == len(head)
    assert before["answer"] == "" and before["close_step"] is None
    assert not before["closed"] and not before["eos"]
    after = measure_thinking(tokens, head + [CLOSE_ID] + tail + [eos])
    assert after == {
        "length": len(head),
        "closed": True,
        "close_step": len(head),
        "answer_start": len(head) + 1,
        "answer_tokens": len(tail),
        "answer": "苹果",
        "eos": True,
    }
    assert measure_thinking(tokens, [])["length"] == 0
    assert measure_thinking(tokens, [CLOSE_ID])["close_step"] == 0
    assert measure_thinking(tokens, [CLOSE_ID, CLOSE_ID])["close_step"] == 0
    assert not measure_thinking(tokens, head + [eos, CLOSE_ID])["closed"]


def test_live_thinking_timing_and_replay(qwen):
    from playground.domain import Branch, Change, Unit

    run = qwen.new_run("9*2", "think", 160)
    list(qwen.generate(run))
    before = measure_thinking(qwen.tokens, run.ids)
    for i in (0, 10, len(run.steps) - 1):
        scores, _, _ = qwen.replay(run, i)
        assert run.steps[i].close_probability == float(scores.probs[CLOSE_ID])
    eligible = [
        (t.probability, s.index)
        for s in run.steps[: before["length"]]
        for t in s.top[1:]
        if t.id == CLOSE_ID
    ]
    if not eligible:
        pytest.skip("No runner-up end marker on this backend.")
    _, step = max(eligible)
    unit = Unit(23, "mlp", 5068)
    identity = qwen.intervene(run, step, (Change(unit, 1.0),), CLOSE_ID)
    assert identity.max_logit_change == 0 and not identity.flip
    edit = qwen.intervene(run, step, (Change(unit, 1.5),), CLOSE_ID)
    assert edit.applied[0].hits == 1
    assert edit.position == len(run.prefix(step)) - 1
    branch = Branch(run.run_id, edit.edit_id, step, [], run.limit)
    list(qwen.continue_from(run, edit, branch))
    after = measure_thinking(qwen.tokens, branch.ids)
    assert tuple(branch.ids[:step]) == run.ids[:step]
    assert branch.ids[step] == edit.winner
    assert (after["close_step"] == step) == (edit.winner == CLOSE_ID)
    if not edit.flip:
        assert after == before
    if after["closed"]:
        assert after["answer"] == qwen.tokens.visible(branch.ids[after["answer_start"] :]).strip()
    assert measure_thinking(qwen.tokens, run.ids) == before
    assert qwen.replay(run, step)[2] == 0
