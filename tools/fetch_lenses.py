"""Download only the signed reads and evidence for the post-trained Qwen3.5-2B."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from playground.atlas import DATA_REV as REVISION
from playground.atlas import SOURCE as DATASET

PREFIX = "qwen3.5-2b/"
KINDS = ("mlp_neurons", "ov_neurons", "qk_neurons", "heads")
TABLES = ("labels", "reads", "acts", "drivers")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(root, spec):
    path = root / spec["rfilename"]
    path.parent.mkdir(exist_ok=True, parents=True)
    expected = spec["lfs"]["sha256"]
    if path.exists() and path.stat().st_size == spec["size"] and digest(path) == expected:
        return
    partial = path.with_suffix(".part")
    for trial in range(4):
        try:
            with httpx.stream(
                "GET",
                f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{spec['rfilename']}",
                follow_redirects=True,
                timeout=90,
            ) as stream:
                stream.raise_for_status()
                with partial.open("wb") as f:
                    for block in stream.iter_bytes(1024 * 1024):
                        f.write(block)
            if partial.stat().st_size != spec["size"] or digest(partial) != expected:
                raise ValueError(f"Checksum failed for {path}")
            partial.replace(path)
            return
        except (ValueError, httpx.HTTPError) as exc:
            print(f"{path.name} attempt {trial + 1}: {str(exc)[:130]}", flush=True)
            partial.unlink(missing_ok=True)
            if trial == 3:
                raise
            time.sleep(2**trial)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(".work/upstream"))
    cli.add_argument("--tables", nargs="+", choices=TABLES, default=TABLES)
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / "hfdata.json"
    if not manifest.is_file():
        res = httpx.get(
            f"https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}?blobs=true",
            timeout=30,
            follow_redirects=True,
        )
        res.raise_for_status()
        manifest.write_bytes(res.content)
    meta = json.loads(manifest.read_bytes())
    if meta["sha"] != REVISION or meta["id"] != DATASET or meta["cardData"]["license"] != "cc-by-4.0":
        raise ValueError("The model catalog or license does not match.")
    available = {row["rfilename"]: row for row in meta["siblings"]}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for table in args.tables:
            files = [f"{PREFIX}heads/{table}.parquet"]
            for layer in [2, 18, 23] + [n for n in range(24) if n not in (2, 18, 23)]:
                for kind in KINDS[:-1]:
                    if kind == "qk_neurons" and layer % 4 == 3:
                        continue
                    files.append(f"{PREFIX}{kind}/{table}/L{layer:02d}.parquet")
            results = pool.map(lambda f: download(root, available[f]), files)
            for count, _ in enumerate(results, 1):
                if count % 10 == 0 or count == len(files):
                    print(f"{table} {count}/{len(files)}", flush=True)


if __name__ == "__main__":
    main()
