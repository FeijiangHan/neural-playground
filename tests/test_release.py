"""Release checks that need neither a model nor a network connection."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from playground.atlas import ROOT, matches_manifest
from tools.prepare import catalog_ready

PROJECT = Path(__file__).resolve().parents[1]
DOCS = PROJECT / "docs"


def test_local_links_and_screenshots():
    files = [PROJECT / "README.md", *DOCS.glob("*.md")]
    linked = set()
    for page in files:
        source = page.read_text(encoding="utf-8")
        assert source.count("<details>") == source.count("</details>"), page
        for link in re.findall(r"\]\(([^)\n]+)\)", source):
            if link.startswith(("https://", "http://")):
                continue
            rel, _, anchor = link.partition("#")
            path = (page.parent / rel).resolve() if rel else page
            assert path.is_relative_to(PROJECT) and path.exists(), (page, link)
            if anchor:
                headings = re.findall(
                    r"^#+ +(.+)$", path.read_text(encoding="utf-8"), flags=re.MULTILINE
                )
                slugs = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings]
                assert anchor in slugs, (page, link)
            if path.suffix == ".png":
                with path.open("rb") as f:
                    assert f.read(8) == b"\x89PNG\r\n\x1a\n", path
                if page.name == "GUIDE.md":
                    linked.add(path)
    assert linked and linked == set((DOCS / "screenshots").glob("*.png"))


def test_guide_covers_built_in_experiments():
    guide = (DOCS / "GUIDE.md").read_text(encoding="utf-8")
    for file, key in (("cases.json", "name"), ("contrasts.json", "short")):
        examples = json.loads((PROJECT / "web" / "src" / file).read_bytes())
        for example in examples:
            assert example[key] in guide


@pytest.mark.parametrize("option", [("--port",), ("--port", "65536"), ("--host",), ("--unknown",)])
def test_invalid_launch_options_stop_before_setup(tmp_path, option):
    result = subprocess.run(
        [PROJECT / "run.sh", *option], check=False, cwd=tmp_path, capture_output=True
    )
    assert result.returncode == 2
    assert result.stderr
    assert not list(tmp_path.iterdir())


def test_installer_rejects_missing_and_broken_catalogs(tmp_path):
    assert not catalog_ready(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{")
    assert not catalog_ready(tmp_path)
    manifest.write_text("[]")
    assert not catalog_ready(tmp_path)
    assert not matches_manifest({"format": 1, "layers": []})


def test_installed_shards_are_required_for_offline_use(tmp_path):
    if not (ROOT / "manifest.json").exists():
        pytest.skip("Requires the compiled catalog")
    metadata = json.loads((ROOT / "manifest.json").read_bytes())
    assert matches_manifest(metadata)
    assert not matches_manifest({**metadata, "revision": "wrong"})
    assert not matches_manifest({**metadata, "layers": metadata["layers"][:-1]})
    (tmp_path / "manifest.json").write_text(json.dumps(metadata))
    assert not catalog_ready(tmp_path)
    for path in ROOT.glob("L*.sqlite"):
        (tmp_path / path.name).symlink_to(path)
    assert catalog_ready(tmp_path)
    metadata["layers"][0]["sha256"] = ""
    (tmp_path / "manifest.json").write_text(json.dumps(metadata))
    assert not catalog_ready(tmp_path)
