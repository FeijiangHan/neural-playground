from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from playground.advisor import Cancelled
from playground.domain import Branch, Change, Conflict, Unit
from playground.loops import (
    _count,
    _coverage,
    _periods,
    _reused_trigrams,
    compare_occurrence,
    find_loops,
    loop_candidates,
    loop_preview,
)
from playground.search import sensitivities

pytestmark = pytest.mark.model


def generated_repeat(qwen, prompt, limit):
    # Different precisions can choose different words at a close decision.
    # Find a real repeated completion on the backend under test.
    for text in (
        prompt,
        "The train wheels went click, clack,",
        "The last train left the station. The last train",
    ):
        run = qwen.new_run(text, "raw", limit)
        list(qwen.generate(run))
        for loop in find_loops(run, qwen.tokens):
            if len(loop["positions"]) >= 2:
                return run, loop
    pytest.fail("No usable repeated completion on this backend.")


def test_coverage_agrees_with_enumerating_all_matching_spans(qwen):
    tokens = qwen.tokens
    alphabet = tuple(tokens.tokenizer.encode(" one two", add_special_tokens=False))
    assert len(alphabet) == 2
    for ids in product(alphabet, repeat=9):
        # Independent brute force over all possible exact repeated substrings.
        covered = set()
        for i in range(len(ids)):
            for j in range(i + 2, len(ids) + 1):
                for p in range(1, (j - i) // 2 + 1):
                    if j - i - p >= 3 and ids[i : j - p] == ids[i + p : j]:
                        covered.update(range(i + p, j))
        assert _coverage(ids, tokens, 0)[0] == sorted(covered)
        assert _coverage(ids, tokens, 4)[0] == sorted(i - 4 for i in covered if i >= 4)


def test_repeat_measure_uses_ids_and_counts_each_token_once(qwen):
    tokens = qwen.tokens
    motif = tuple(tokens.tokenizer.encode(" one two three", add_special_tokens=False))
    n = len(motif)
    assert n >= 3 and len(set(motif)) == n
    ids = motif * 4 + motif[:1]
    assert list(_periods(ids, tokens)) == [(0, len(ids), n)]
    assert _count(ids, motif) == 4
    assert _coverage(ids, tokens, 0) == (list(range(n, len(ids))), tokens.visible(motif))
    assert _coverage(ids, tokens, n + 2)[0] == list(range(len(ids) - n - 2))
    # A special ID breaks a chain. Repeating a word once is too short.
    stop = min(tokens.stops)
    assert not list(_periods(motif + (stop,) + motif, tokens))
    assert not list(_periods((motif[0],) * 2, tokens))
    assert list(_periods((motif[0],) * 7, tokens)) == [(0, 7, 1)]
    fragment = tuple(tokens.tokenizer.encode("🚇", add_special_tokens=False))
    assert _coverage(fragment * 5, tokens, 0) == (list(range(len(fragment), 5 * len(fragment))), "🚇")
    gap = tuple(tokens.tokenizer.encode(" elsewhere", add_special_tokens=False))
    separated = motif + gap + motif
    assert _coverage(separated, tokens, 0) == ([], None)
    assert _reused_trigrams(separated, tokens, 0) == 1
    assert _reused_trigrams(separated, tokens, len(separated)) == 0
    assert _reused_trigrams(motif + (stop,) + motif, tokens, 0) == 1


def test_repeat_analysis_and_matched_control_use_fresh_prefixes(qwen):
    prompt = "钟声在空荡的走廊里回响，滴答，"
    r, loop = generated_repeat(qwen, prompt, 56)
    original = r.ids
    start, end, p = loop["start"], loop["end"], loop["period"]
    assert original[start:end] == tuple(loop["ids"]) * loop["copies"]
    assert loop["pattern"] == qwen.tokens.visible(loop["ids"])
    assert loop["positions"][0] == loop["step"]
    assert all(start + p <= t < end for t in loop["positions"])
    step = loop["step"]
    proposal = loop_candidates(qwen, r, loop, step)[0]
    change = Change(Unit(**proposal["unit"]), proposal["gain"])
    edited = qwen.intervene(r, step, (change,))
    preview = loop_preview(qwen, r, edited, loop)
    branch = Branch(r.run_id, edited.edit_id, step, [], step + preview["steps"])
    list(qwen.continue_from(r, edited, branch))
    assert branch.ids[step:] == preview["ids"]
    assert preview["after"] == qwen.tokens.visible(branch.ids[preview["start"] :])
    assert preview["before_count"] >= 1
    for name, length in [("before", preview["steps"]), ("after", len(preview["ids"]))]:
        positions = preview[name + "_positions"]
        assert positions == sorted(set(positions))
        assert len(positions) == preview[name + "_repeated"]
        assert all(0 <= i < length for i in positions)
    assert 0 <= preview["after_trigrams"] <= len(preview["ids"])
    assert 0 <= preview["before_trigrams"] <= preview["steps"]
    assert preview["improved"] == (
        len(preview["ids"]) == preview["steps"]
        and preview["after_count"] < preview["before_count"]
        and preview["after_repeated"] < preview["before_repeated"]
    )
    if r.prompt.text == prompt and qwen.settings.dtype == "float32" and qwen.device.type == "cuda":
        assert edited.flip and preview["improved"]
    controls = []
    result = compare_occurrence(qwen, r, edited, loop, save=controls.append)
    assert len(controls) == 1 and controls[0].edit_id == result["first_edit_id"]
    for name, test in [("first", controls[0]), ("repeat", edited)]:
        assert test.a == result["token_id"] == original[step]
        assert test.position == len(r.prefix(test.step)) - 1
        before = test.before[0].probability
        after = next(x.probability for x in test.after if x.id == test.a)
        assert result[name + "_before"] == before
        assert result[name + "_after"] == after
        expected = np.log(after / (1 - after)) - np.log(before / (1 - before))
        assert result[name + "_log_odds_delta"] == pytest.approx(expected, abs=2e-5)
    assert result["step"] == start + (step - start) % p
    assert r.ids == original and qwen.replay(r, step)[2] == 0
    assert all(not s.module._forward_pre_hooks for s in qwen.sites.values())

    other = loop["positions"][1]
    identity = qwen.intervene(r, other, (Change(change.unit, 1.0),))
    same = loop_preview(qwen, r, identity, loop)
    assert not same["generated"] and not same["improved"]
    assert same["before"] == same["after"]
    assert same["before_repeated"] == same["after_repeated"]
    with pytest.raises(Cancelled):
        loop_preview(qwen, r, edited, loop, lambda: True)
    with pytest.raises(Conflict):
        loop_preview(qwen, r, replace(edited, run_id="wrong"), loop)
    with pytest.raises(Conflict):
        compare_occurrence(qwen, r, edited, {**loop, "period": 0})
    with pytest.raises(Conflict):
        compare_occurrence(qwen, r, replace(edited, margin_after=edited.margin_after + 1), loop)


def test_matched_gradient_proposes_live_mutes(qwen):
    r, loop = generated_repeat(qwen, 'In the deepest cave, she heard an echo. "Hello?', 48)
    t = loop["step"]
    target = (r.ids[t],)
    g = sensitivities(qwen, r, t, targets=target)
    first = loop["start"] + (t - loop["start"]) % loop["period"]
    g0 = sensitivities(qwen, r, first, targets=target)
    choices = loop_candidates(qwen, r, loop, t, gradient=g)
    assert 1 <= len(choices) <= 6
    for c in choices:
        u = Unit(**c["unit"])
        key = (u.layer, u.kind)
        x = g[key][u.channel]
        assert c["gain"] == 0
        assert c["estimate"] == pytest.approx(min(x, x - g0[key][u.channel]))
    with pytest.raises(Cancelled):
        loop_candidates(qwen, r, loop, t, lambda: True)
    with pytest.raises(Conflict):
        loop_candidates(qwen, r, loop, first)
    assert all(not s.module._forward_pre_hooks for s in qwen.sites.values())
