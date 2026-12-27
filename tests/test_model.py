from dataclasses import replace

import numpy as np
import pytest
import torch

from playground.domain import Branch, Change, Conflict, Unit

pytestmark = pytest.mark.model


def generated(model, text="A small fox", n=7, mode="raw"):
    r = model.new_run(text, mode, n)
    list(model.generate(r))
    return r


def test_native_frames_and_byte_ranges(qwen):
    for text in (
        " repeat repeat\n  return 🚇",
        "用中文和 English 解释 τ",
        "x = x + x\n    # 你好\n    ",
    ):
        for mode in ["chat", "raw"]:
            p = qwen.tokens.prompt(text, mode)
            if mode == "raw":
                assert text == p.rendered
            else:
                tokenized = qwen.tokens.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=True,
                )
                assert p.rendered.endswith("<think>\n\n</think>\n\n")
                assert tuple(tokenized.input_ids) == p.ids
            view = qwen.tokens.prompt_view(p)
            assert "".join(g["text"] for g in view["groups"]) == (
                text.strip() if mode == "chat" else text
            )
    with pytest.raises(ValueError, match="tokens"):
        qwen.new_run(" x" * 600, "raw", 1)


def test_reference_and_all_three_paths(qwen):
    r = generated(qwen)
    for t in {0, len(r.steps) // 2, len(r.steps) - 1}:
        clean, _, error = qwen.replay(r, t)
        assert error == 0 and clean.winner == r.ids[t]
        assert clean.total == pytest.approx(1, abs=1e-5)
        reference = torch.from_numpy(clean.logits).double().softmax(0).numpy()
        np.testing.assert_allclose(clean.probs, reference, rtol=4e-6, atol=1e-9)
    acts, _ = qwen.inspect(r, "output", 0)
    changes = []
    for k in [(10, "mlp"), (7, "full"), (16, "linear")]:
        u = Unit(*k, int(np.argmax(abs(acts[k]))))
        assert acts[k][u.channel] != 0
        ident = qwen.intervene(r, 0, (Change(u, 1.0),))
        assert ident.max_logit_change == 0 and not ident.flip
        mute = qwen.intervene(r, 0, (Change(u, 0.0),), r.steps[0].top[3].id)
        assert mute.applied[0].value == 0 and mute.applied[0].hits == 1
        assert mute.applied[0].baseline_value == acts[k][u.channel]
        assert mute.applied[0].shape[1] == len(r.prompt.ids)
        assert mute.b == r.steps[0].top[3].id
        changes.append(Change(u, 0.3))
    joint = qwen.intervene(r, 0, tuple(changes))
    assert len(joint.applied) == 3
    for a in joint.applied:
        assert a.value == pytest.approx(a.hook_input * 0.3, rel=0.01)
    assert qwen.replay(r, 0)[2] == 0
    with pytest.raises(ValueError):
        qwen.intervene(r, 0, (Change(Unit(0, "full", 0), 1.0),))
    with pytest.raises(ValueError):
        qwen.intervene(r, -1, tuple(changes))
    corrupted = replace(r, steps=[replace(r.steps[0], token_id=-1)])
    with pytest.raises(Conflict):
        qwen.intervene(corrupted, 0, tuple(changes))


def test_cancel_restore_and_sibling_isolation(qwen):
    r = generated(qwen)
    t = 1
    first = generated(qwen, "Red, blue, green", 2)
    assert first.steps[0].position == len(first.prompt.ids) - 1
    c = Change(Unit(3, "full", 100), 1.0)
    e = qwen.intervene(r, t, (c,))
    b = Branch(r.run_id, e.edit_id, t, [], r.limit)
    list(qwen.continue_from(r, e, b))
    assert tuple(b.ids) == r.ids
    b_bad = replace(b, ids=[], run_id=first.run_id)
    with pytest.raises(Conflict):
        list(qwen.continue_from(r, e, b_bad))
    stopped = qwen.new_run("A small fox", "raw", 7)
    list(qwen.generate(stopped, lambda: len(stopped.steps) >= 3))
    assert stopped.finish == "stopped" and stopped.ids == r.ids[:3]
    assert qwen.replay(stopped, 2)[2] == 0
    interrupted = qwen.sites[2, "mlp"].module

    def fail(*_):
        raise RuntimeError("test error after edited projection")

    handle = interrupted.register_forward_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="test error"):
            qwen.forward(r.prefix(0), changes=(Change(Unit(0, "mlp", 4), 0.0),))
    finally:
        handle.remove()
    assert all(not site.module._forward_pre_hooks for site in qwen.sites.values())
    assert r.steps == generated(qwen).steps


def test_single_unit_alignment(qwen):
    r = generated(qwen, "凌晨的地铁里", 10)
    original = tuple(r.steps)
    for key in [(21, "mlp"), (3, "full"), (1, "linear")]:
        u = Unit(*key, 117)
        trace = qwen.trace(r, u)
        values = trace["values"]
        assert trace["peak"] == int(np.argmax(np.abs(values)))
        for t in range(len(r.steps)):
            _, taps = qwen.forward(r.prefix(t), watch=[key])
            assert float(taps.last[key][117]) == pytest.approx(values[t], abs=1e-4, rel=1e-4)
    assert original == tuple(r.steps)
    one, _ = qwen.inspect(r, "input", 0)
    assert len(one) == 48
