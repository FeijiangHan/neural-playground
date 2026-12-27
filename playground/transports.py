"""Qwen3.5-2B block-output workspace lenses. Maps are read-only, never installed as hooks."""

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file

from .settings import REVISION

ROOT = Path(__file__).resolve().parents[1] / "catalog" / "maps"
J_SHA = "d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33"
R_SHA = "a15b6563e325bfef94531da3180747e8b66b2d34"


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    revision: str
    filename: str
    digest: str
    target: int
    prompts: int
    packed: str

    @property
    def url(self):
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/qwen3.5-2b/{self.filename}"


SOURCES = {
    "j": Source(
        "J-lens",
        "neuronpedia/jacobian-lens",
        J_SHA,
        "jlens/Salesforce-wikitext/Qwen3.5-2B_jacobian_lens.pt",
        "69e02a9794c340da7a69cfaa1638c0267192f25a64e7f4fa23f3021e72393c82",
        23,
        283,
        "34081f7b812291d866c91a9ef4df8e2c6c88a929e51408133819c677e915d621",
    ),
    "r": Source(
        "R-lens",
        "stdlogits/rs-lenses-qwen3.5",
        R_SHA,
        "r-lens/lens.pt",
        "ffae75fad7acf0448d427ecf9265eec66ad7f273d322606da15106defff4f3d2",
        22,
        1000,
        "0150250c94d7f380cc1947bb01269253cfc4bf7d8ae382bbd298f8a28e874a32",
    ),
    "jpp": Source(
        "J++ lens",
        "neuronpedia/jacobian-lens",
        J_SHA,
        "jpp/Salesforce-wikitext/Qwen3.5-2B_jpp_lens.pt",
        "fbaa6ecd00a718370a658f4778c23b647a4b295ffc3f4a4836e5850784b1a649",
        23,
        96,
        "29b9bf132197a99f5d5a7fa96389027f6ebd49ff818adea7548e4032c7cb0b3c",
    ),
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=4)
def read_maps(root, signature):
    bank = {}
    for name, *_ in signature:
        path = root / f"{name}.safetensors"
        source = SOURCES[name]
        if checksum(path) != source.packed:
            continue
        matrix = load_file(path)["J"]
        if matrix.shape != (source.target, 2048, 2048) or matrix.dtype != (
            torch.float32 if name == "r" else torch.float16
        ):
            continue
        bank[name] = matrix
    return bank


def available(model, root=ROOT):
    if getattr(model, "revision", None) != REVISION:
        return {}
    signature = []
    for name in SOURCES:
        try:
            stat = (root / f"{name}.safetensors").stat()
            signature.append((name, stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            continue
    return read_maps(root, tuple(signature))


def describe(bank):
    return {
        k: {
            "name": SOURCES[k].name,
            "target": SOURCES[k].target,
            "prompts": SOURCES[k].prompts,
            "source": SOURCES[k].repo,
            "revision": SOURCES[k].revision,
            "sha256": SOURCES[k].digest,
        }
        for k in bank
    }


@torch.inference_mode()
def transport(bank, vectors, layers):
    """Rows are block outputs. Apply J[layer] @ h in FP32, preserving each source's identity tail."""
    if (
        vectors.ndim != 2
        or vectors.shape != (len(layers), 2048)
        or any(not 0 <= i < 24 for i in layers)
    ):
        raise ValueError("Expected one Qwen3.5-2B residual for every requested layer.")
    yield "logit", vectors
    for name, matrices in bank.items():
        selected = [(j, l) for j, l in enumerate(layers) if l < len(matrices)]
        out = vectors.float().clone()
        if selected:
            # Keep peak working memory bounded, including on small inference hosts.
            for first in range(0, len(selected), 4):
                chunk = selected[first : first + 4]
                where, indices = zip(*chunk, strict=True)
                subset = (
                    matrices[indices[0] : indices[-1] + 1]
                    if list(indices) == list(range(indices[0], indices[-1] + 1))
                    else matrices[list(indices)]
                )
                block = subset.to(device=vectors.device, dtype=torch.float32)
                out[list(where)] = torch.bmm(block, out[list(where)].unsqueeze(2)).squeeze(2)
        if not torch.isfinite(out).all():
            raise ValueError("A workspace lens returned a non-finite value.")
        yield name, out.to(vectors.dtype)
