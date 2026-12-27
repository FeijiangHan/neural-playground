"""Small algebra and boundary tests. No test weights are exposed to the app."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from playground.distribution import Distribution
from playground.domain import Change, Prompt, Run, Step, Unit
from playground.hooks import Site, capture
from playground.model import compare
from playground.settings import Settings
from playground.tokens import Tokens


@pytest.mark.parametrize("length", [1, 2, 5])
def test_rewind_never_includes_target(length):
    p = Prompt("x", "chat", "frame", (5, 18, 7), 1, 2)
    r = Run(p, 48)
    ys = (50, 50, 2, 3, 4)[:length]
    r.steps = [Step(i, 2 + i, v, (), 0, 1) for i, v in enumerate(ys)]
    r.finish = "stopped"
    for t in range(length):
        assert r.prefix(t) == p.ids + ys[:t]
        assert len(r.prefix(t)) - 1 == r.steps[t].position
    assert r.input_prefix(1) == (5, 18)
    for t in (-1, length):
        with pytest.raises(ValueError):
            r.prefix(t)
    with pytest.raises(ValueError):
        r.input_prefix(len(p.ids))


def test_hook_edits_last_position_only_and_cleans_up_on_exception():
    projection = nn.Linear(6, 6, bias=False)
    projection.weight = nn.Parameter(torch.eye(6), requires_grad=False)
    sites = {(0, "mlp"): Site((0, "mlp"), "projection", projection, 6)}
    x = torch.arange(-18, 0, dtype=torch.float32).view(1, 3, 6)
    original = x.clone()
    a, b = Unit(0, "mlp", 0), Unit(0, "mlp", 4)
    with capture(sites, 3, changes=(Change(a, 0.0), Change(b, 1.5))) as taps:
        out = projection(x)
    expected = original.clone()
    expected[0, -1, 0] = 0
    expected[0, -1, 4] *= 1.5
    assert torch.equal(out, expected) and torch.equal(x, original)
    assert taps.hits == {(0, "mlp"): 1} and not projection._forward_pre_hooks
    with pytest.raises(RuntimeError, match="simulate"), capture(sites, 3, changes=(Change(a, 0.0),)):
        projection(x)
        raise RuntimeError("simulate failing layer")
    assert not projection._forward_pre_hooks
    with pytest.raises(RuntimeError, match="expected"), capture(sites, 2, changes=(Change(a, 0.0),)):
        projection(x)
    assert not projection._forward_pre_hooks and torch.equal(projection(x), original)
    for changes in [
        (Change(a, float("nan")),),
        (Change(a, 0.0), Change(a, 1.0)),
        (Change(replace(a, channel=6), 1.0),),
    ]:
        with pytest.raises(ValueError), capture(sites, 3, changes=changes):
            projection(x)


def test_real_normalization_ties_and_fixed_rival():
    class Vocab:
        special = frozenset()
        text = piece = staticmethod(str)

    d = Distribution(torch.tensor([5, 4, 3, 2, 1, 0, -1]), Vocab())
    swap = Distribution(torch.tensor([6, 2, 5, 4, 1, 0, 7]), Vocab())
    r = Run(Prompt("x", "raw", "x", (8,), 0, 1), 1, steps=[d.step(0, 0)])
    edit = compare(r, 0, d, swap, 1, 0, ())
    assert edit.flip and edit.winner == 6 and edit.margin_after == 4
    assert edit.b == 1 and edit.margin_before == 1 and edit.delta_margin == 3
    assert edit.before[-1].rank == 7 and edit.before[-1].id == 6
    assert d.total == pytest.approx(1) and sum(t.probability for t in d.candidates()) < 1
    tie = Distribution(torch.zeros(8), Vocab())
    assert tie.best == (0, 1, 2, 3, 4) and tie.token(7).rank == 8
    assert tie.winner == 0 and tie.probs[0] == 0.125


def test_fragment_display_keeps_token_offsets():
    class Bytes(Tokens):
        special = frozenset({6})

        def __init__(self):
            pass

        def raw(self, token):
            return [b"\xf0", b"\x9f", b"\x9a\x87", b"\n", b"  ", b"x", b"END"][token]

    tok = Bytes()
    assert tok.groups([0, 1], final=False) == []
    items = tok.groups([0, 1, 2, 3, 4, 5, 5, 6])
    assert items[0] == {"start": 0, "end": 3, "text": "🚇"}
    assert [item["start"] for item in items] == [0, 3, 4, 5, 6]
    assert tok.visible([0, 1, 2, 3, 4, 5, 5, 6]) == "🚇\n  xx"


def test_wrong_folder_fails_closed(tmp_path):
    with pytest.raises(ValueError, match="NP_MODEL_DIR"):
        Settings(model_dir=str(tmp_path)).resolve()
