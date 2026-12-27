"""Check every output column against the catalog. Read both signs with Qwen's own output head."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from playground.model import Qwen
from playground.settings import PINNED_FILES, REVISION, Settings
from tools.fetch_lenses import PREFIX, digest

TOP = 8
EXPECTED = PINNED_FILES


def snapshot(settings):
    root, rev = settings.resolve()
    if rev != REVISION or settings.dtype != "float32":
        raise ValueError("Use the pinned FP32 setup to rebuild the direct lens.")
    for name, sha in EXPECTED.items():
        if digest(Path(root) / name) != sha:
            raise ValueError(f"Unexpected file in the checkpoint: {name}")
    return Path(root)


@torch.inference_mode()
def direct(adapter, columns, chunk):
    # RMSNorm is odd, and the tied output head has no bias. Test this
    # in every layer before taking negative ranks from the same matrix.
    model = adapter.model
    result = []
    errors = []
    for i, rows in enumerate(columns.T.split(chunk)):
        values = model.lm_head(model.model.norm(rows)).float()
        if i == 0:
            reverse = model.lm_head(model.model.norm(-rows[:1])).float()[0]
            drift = (values[0] + reverse).abs().max().item()
            if drift > 1e-4:
                raise ValueError("Unexpected sign asymmetry at the direct readout.")
            errors.append(drift)
        if not values.isfinite().all().item():
            raise ValueError("Invalid direct readout.")
        result.append(
            torch.stack([values.topk(TOP, dim=1, largest=pos).indices for pos in (True, False)])
            .int()
            .cpu()
        )
    return torch.cat(result, dim=1).numpy(), max(errors)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(".work/upstream"))
    cli.add_argument("--chunk", type=int, default=256)
    args = cli.parse_args()
    settings = Settings.env()
    snapshot(settings)
    adapter = Qwen(settings)
    output = args.root / "direct"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "revision": REVISION,
        "files": EXPECTED,
        "widths": {},
        "compared_columns": 0,
        "max_norm_error": 0.0,
        "max_sign_error": 0.0,
        "vocabulary": adapter.model.config.vocab_size,
        "depth": TOP,
        "hardware": adapter.capabilities()["hardware"],
    }
    for (layer, kind), site in sorted(adapter.sites.items()):
        family = "mlp" if kind == "mlp" else "ov"
        name = f"{family}{layer}"
        ref = pq.read_table(
            args.root / PREFIX / (family + "_neurons") / "reads" / f"L{layer:02d}.parquet",
            columns=["layer", "neuron", "pole", "w_norm"],
        )
        norm = adapter.norms[layer, kind]
        width = len(norm)
        if (
            not np.all(ref["layer"].to_numpy() == layer)
            or not np.array_equal(ref["neuron"].to_numpy(), np.tile(np.arange(width), 2))
            or not np.array_equal(ref["pole"].to_numpy(), np.repeat([1, -1], width))
        ):
            raise ValueError(f"Coordinate mismatch on {name}")
        err = float(np.abs(ref["w_norm"].to_numpy() - np.tile(norm, 2)).max())
        if err > 2e-5:
            raise ValueError(f"Checkpoint mismatch at {name}: {err}")
        result, drift = direct(adapter, site.module.weight, args.chunk)
        report["compared_columns"] += width
        report["widths"][name] = width
        report["max_norm_error"] = max(report["max_norm_error"], err)
        report["max_sign_error"] = max(report["max_sign_error"], drift)
        np.save(output / f"{name}.npy", result, allow_pickle=False)
        if kind == "mlp":
            print("Completed layer", layer, "norm drift", err, "sign drift", drift, flush=True)
    if report["compared_columns"] != 196608:
        raise RuntimeError("Unexpected projection count.")
    (output / "check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
