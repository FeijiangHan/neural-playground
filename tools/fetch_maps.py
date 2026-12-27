"""Install or verify pinned, unmodified projections as data-only safetensors files."""

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import torch
from safetensors.torch import save_file

from playground.settings import MODEL
from playground.transports import ROOT, SOURCES, checksum


def convert(name, path, output):
    source = SOURCES[name]
    if checksum(path) != source.digest:
        raise ValueError(f"Unexpected source checksum for {name}")
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    meta = data["provenance"]
    checkpoint = meta.get("model_id", meta.get("source_config", {}).get("hf_model_name"))
    if (
        checkpoint != MODEL
        or data["d_model"] != 2048
        or data["n_prompts"] != source.prompts
        or meta.get("capture_point", "block_output") != "block_output"
        or meta.get("target_layer", source.target) != source.target
    ):
        raise ValueError("Lens metadata do not match the model and capture point.")
    matrices = data["J"]
    count = 24 if name == "r" else 23
    if sorted(matrices) != list(range(count)):
        raise ValueError("Incorrect map keys")
    for l, matrix in matrices.items():
        if (
            matrix.shape != (2048, 2048)
            or matrix.dtype != (torch.float32 if name == "r" else torch.float16)
            or not torch.isfinite(matrix).all()
        ):
            raise ValueError("Invalid map shape or entries")
        if l >= source.target and not torch.equal(matrix, torch.eye(2048)):
            raise ValueError("The expected identity map changed.")
    save_file({"J": torch.stack([matrices[i] for i in range(source.target)])}, output)
    digest = checksum(output)
    if digest != source.packed:
        raise ValueError(f"Unexpected converted map for {name} ({digest})")
    return digest


def download(source, path):
    """Restart an interrupted transfer without overwriting an installed map."""
    for trial in range(4):
        try:
            with httpx.stream("GET", source.url, follow_redirects=True, timeout=90) as stream:
                stream.raise_for_status()
                with path.open("wb") as out:
                    for chunk in stream.iter_bytes(1024 * 1024):
                        out.write(chunk)
            return
        except httpx.HTTPError as exc:
            path.unlink(missing_ok=True)
            if trial == 3:
                raise RuntimeError(f"Could not fetch {source.name} from {source.repo}.") from exc
            print(f"Retrying {source.name} after {type(exc).__name__} …", flush=True)
            time.sleep(2**trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local", type=Path, help="Folder with the pinned j.pt, jpp.pt and r.pt downloads"
    )
    parser.add_argument(
        "--check", action="store_true", help="Verify installed files without downloading"
    )
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, source in SOURCES.items():
        out = ROOT / f"{name}.safetensors"
        if out.is_file() and checksum(out) == source.packed:
            print(f"Verified {name}")
            continue
        if args.check:
            raise ValueError(f"Missing or corrupt {out.name}")
        with TemporaryDirectory(dir=ROOT) as where:
            path = Path(where) / f"{name}.pt"
            if args.local:
                path = args.local / path.name
            else:
                print("Fetching", source.url, flush=True)
                download(source, path)
            tmp = Path(where) / out.name
            digest = convert(name, path, tmp)
            tmp.replace(out)
            print("Installed", name, digest, flush=True)


if __name__ == "__main__":
    main()
