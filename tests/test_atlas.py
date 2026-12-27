"""The offline library must align to the actual model and never invent a sign."""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
import torch

from playground.atlas import FAMILIES, ROOT, STRIDE, Atlas, coordinate, key, width
from playground.domain import Unit
from playground.settings import PINNED_FILES, REVISION, Settings


def test_signed_catalog_integrity_and_counts():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    assert manifest["verification"]["files"] == PINNED_FILES
    assert len(manifest["layers"]) == 24
    totals = {k: 0 for k in FAMILIES}
    for i, layer in enumerate(manifest["layers"]):
        path = ROOT / f"L{i:02}.sqlite"
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == layer["sha256"]
        db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            assert db.execute("PRAGMA quick_check").fetchone() == ("ok",)
            for j, family in enumerate(FAMILIES):
                n = db.execute(
                    "select count(*) from units where id>=? and id<?", (j * STRIDE, (j + 1) * STRIDE)
                ).fetchone()[0]
                assert n == width(family, i) * (1 if family == "head" else 2)
                totals[family] += n
        finally:
            db.close()
    assert {k: v["rows"] for k, v in manifest["counts"].items()} == totals
    assert sum(totals.values()) == 467280
    assert sum(v["nonempty"] for v in manifest["counts"].values()) == 467048
    for family, layer, channel, pole in (
        ("head", 7, 8, 1),
        ("ov", 2, 2048, -1),
        ("qk", 3, 0, 1),
        ("mlp", 1, 3, 0),
        ("head", 0, 1, -1),
    ):
        with pytest.raises(ValueError):
            key(family, layer, channel, pole)


@pytest.mark.model
def test_live_sign_reference_and_fts(qwen):
    atlas = Atlas(qwen)
    try:
        u = Unit(18, "mlp", 4348)
        assert atlas.live(u, 0.0) is None
        neg = atlas.live(u, -1.0)
        assert neg["pole"] == -1 and "start" in neg["writes"]
        assert atlas.live(u, 1.0)["writes"] != neg["writes"]
        for family, l, i, sign in (
            ("ov", 2, 934, 1),
            ("mlp", 18, 4348, -1),
            ("qk", 2, 2047, -1),
            ("head", 23, 7, 1),
            ("ov", 23, 2047, -1),
        ):
            coord = coordinate(l, key(family, l, i, sign))
            detail = atlas.detail(**coord)
            assert coord.items() <= detail["label"].items()
            assert all(qwen.tokens.text(index) == t for index, t in detail["tokens"].items())
            ranks = detail["evidence"]["ranks"]
            assert ("logit" in ranks) == (family in ("mlp", "ov"))
            if family == "ov":
                block = 256 if l % 4 == 3 else 128
                assert detail["parent"]["channel"] == i // block
                assert detail["label"]["within"] == i % block
            if (family, i) == ("mlp", 4348):
                assert any("开始" in detail["tokens"][t] for t in ranks["write_R"])
        assert neg in atlas.lookup("开始", family="mlp", layer=18, field="r", limit=256)
        assert atlas.lookup('"""""""*') == []
        assert atlas.lookup("eight", family="ov", layer=2)
        assert atlas.lookup("word", family="qk", layer=2)
        assert not atlas.lookup("word", family="qk", layer=3)
        assert not atlas.lookup("notafoundword' OR 1=1 --", layer=23)
        with pytest.raises(sqlite3.OperationalError):
            atlas.connection(1).execute("DELETE FROM units")
    finally:
        atlas.close()


@pytest.mark.model
@torch.inference_mode()
def test_direct_lens_agrees_with_both_actual_signed_columns(qwen):
    if qwen.settings.dtype != "float32":
        pytest.skip("The supplied ranks were built at FP32.")
    atlas = Atlas(qwen)
    try:
        for l, kind, c in [(18, "mlp", 4348), (2, "linear", 934), (23, "full", 2047)]:
            column = qwen.sites[l, kind].module.weight[:, c].float()
            for sign in (-1, 1):
                logits = qwen.model.lm_head(qwen.model.model.norm(sign * column))
                ids = atlas.detail("mlp" if kind == "mlp" else "ov", l, c, sign)["evidence"]["ranks"][
                    "logit"
                ]
                assert len(ids) == 8
                torch.testing.assert_close(logits[ids], logits.topk(8).values, rtol=1e-5, atol=1e-4)
    finally:
        atlas.close()


@pytest.mark.model
def test_manifest_and_local_file_identity(qwen, tmp_path):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    manifest["revision"] = "other"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="do not match"):
        Atlas(qwen, tmp_path)
    snapshot = Path(Settings.env().resolve()[0])
    destination = tmp_path / REVISION
    destination.mkdir()
    for name in PINNED_FILES:
        (destination / name).symlink_to(snapshot / name)
    # A directory named after the pinned revision cannot claim its provenance.
    assert Settings(model_dir=str(destination)).resolve()[1] == "local-unverified"
