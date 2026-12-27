"""Prepare the same model, signed index and layer readouts used by the web app."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from playground.atlas import ROOT, matches_manifest
from playground.settings import MODEL, REVISION, Settings, verified_local
from tools.fetch_lenses import digest


def catalog_ready(root: Path) -> bool:
    """Check the manifest and every shard, including copies moved between machines."""
    try:
        meta = json.loads((root / "manifest.json").read_bytes())
        if not matches_manifest(meta):
            return False
        for i, layer in enumerate(meta["layers"]):
            shard = root / f"L{i:02d}.sqlite"
            if shard.stat().st_size != layer["bytes"] or digest(shard) != layer["sha256"]:
                return False
    except (OSError, ValueError, TypeError, KeyError):
        return False
    return True


def run(tool, *args, **env):
    subprocess.run(
        [sys.executable, "-m", f"tools.{tool}", *args], env={**os.environ, **env}, check=True
    )


def prepare(settings: Settings, model_only: bool):
    print(f"[1/3] Checking {MODEL} at {REVISION[:12]} …", flush=True)
    folder, revision = settings.resolve()
    if model_only:
        print("Skipping reference setup. Missing labels or layer maps will be unavailable.")
        return
    if revision != REVISION or (not settings.model_dir and not verified_local(Path(folder))):
        raise ValueError(
            "The full setup needs the pinned Qwen3.5-2B files. Check NP_MODEL_DIR and your "
            "Hugging Face cache. Use --model-only for an unverified local checkpoint."
        )

    print("[2/3] Checking 24 layer indexes …", flush=True)
    if not catalog_ready(ROOT):
        if settings.offline:
            raise RuntimeError(
                "The signed catalog is missing, incomplete or stale. Run ./run.sh --prepare-only "
                "online or copy the full catalog/ directory from a verified installation."
            )
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE VIRTUAL TABLE probe USING fts5(x)")
        print("Downloading and verifying the Neuron Lens tables (about 3.6 GiB) …", flush=True)
        run("fetch_lenses")
        print("Computing signed readouts for 196,608 channels in FP32 …", flush=True)
        run("logit_lens", NP_DTYPE="float32")
        print("Indexing labels, ranks and activation statistics …", flush=True)
        run("compile_atlas")
        if not catalog_ready(ROOT):
            raise RuntimeError("Catalog verification failed. Check disk space and retry setup.")

    print("[3/3] Checking J, R and J++ maps …", flush=True)
    run("fetch_maps", *(["--check"] if settings.offline else []))
    print("The model, signed index and all three fitted lenses are ready.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-only", action="store_true", help="Skip reference data setup")
    args = parser.parse_args()
    try:
        prepare(Settings.env(), args.model_only)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Setup failed. {exc}\nSee docs/SETUP.md for recovery steps.") from exc


if __name__ == "__main__":
    main()
