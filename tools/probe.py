"""Verify projection sites, identity controls and one-step interventions on real weights."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from playground.domain import Change, Unit
from playground.model import Qwen
from playground.settings import Settings


def examine(qwen, prompt, mode, length, step):
    run = qwen.new_run(prompt, mode, length)
    list(qwen.generate(run))
    if not 0 <= step < len(run.steps):
        raise ValueError(f"Choose step 0 to {len(run.steps) - 1} for this response.")
    prefix = run.prefix(step)
    base, _ = qwen.forward(prefix)
    print("Model", qwen.capabilities()["checkpoint"], qwen.revision, qwen.device, qwen.dtype)
    print("Output", repr(qwen.tokens.visible(run.ids)))
    print("Step", step, "absolute position", len(prefix) - 1)
    print("Candidates", [(c.id, c.text, round(c.probability, 6)) for c in base.candidates()])
    assert abs(base.total - 1) < 1e-5
    acts, _ = qwen.inspect(run, "output", step)
    results = []
    for kind in ["mlp", "full", "linear"]:
        key = max((k for k in acts if k[1] == kind), key=lambda k: np.max(abs(acts[k]) * qwen.norms[k]))
        u = Unit(*key, int(np.argmax(abs(acts[key]) * qwen.norms[key])))
        identity = qwen.intervene(run, step, (Change(u, 1.0),))
        mute = qwen.intervene(run, step, (Change(u, 0.0),))
        restored, _ = qwen.forward(prefix)
        drift = float(abs(restored.logits - base.logits).max())
        assert identity.max_logit_change == 0 and not identity.flip
        assert mute.applied[0].hits == identity.applied[0].hits == 1
        assert mute.applied[0].value == 0 and mute.applied[0].hook_input != 0
        assert drift == 0 and restored.winner == base.winner
        assert all(not s.module._forward_pre_hooks for s in qwen.sites.values())
        print(
            "Mute",
            u,
            "value",
            mute.applied[0].hook_input,
            "Δ gap",
            mute.delta_margin,
            "flip",
            mute.flip,
            "hits",
            mute.applied[0].hits,
            "identity",
            identity.max_logit_change,
            "restore",
            drift,
        )
        results.append(
            {"mute": asdict(mute), "identity": asdict(identity), "restored_max_error": drift}
        )
    return {
        "schema": "neural-playground/probe/1",
        "model": qwen.capabilities(),
        "run": asdict(run),
        "experiments": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--prompt",
        default="Write a three-sentence mystery about a scientist who opens a box at midnight. Surprise me.",
    )
    p.add_argument("--mode", choices=["chat", "raw"], default="chat")
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--length", type=int, default=12)
    p.add_argument("--save", type=Path, help="Explicitly save the prompt, token IDs and results.")
    args = p.parse_args()
    data = examine(Qwen(Settings.env()), args.prompt, args.mode, args.length, args.step)
    if args.save:
        args.save.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
