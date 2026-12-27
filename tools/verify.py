"""Recompute one or more exported experiments with the original model."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from playground.domain import Branch, Change, Unit
from playground.model import Qwen
from playground.settings import Settings


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def same(expected, observed, where, strict=False):
    if isinstance(observed, float):
        require(
            math.isclose(expected, observed, rel_tol=0, abs_tol=1e-4),
            f"{where} differs ({expected} vs {observed}).",
        )
    elif isinstance(observed, dict):
        if strict:
            require(
                expected.keys() == observed.keys(),
                f"{where} fields differ {set(expected).symmetric_difference(observed)}.",
            )
        for key, value in observed.items():
            if not strict and key in {"close_probability", "sampling"} and key not in expected:
                continue  # Version 1 recordings predate the optional native thinking trace.
            if strict or key not in {"edit_id", "branch_id", "run_id"}:
                same(expected[key], value, f"{where}.{key}", strict)
    elif isinstance(observed, (tuple, list)):
        require(len(expected) == len(observed), f"{where} has a different length.")
        for i, (x, y) in enumerate(zip(expected, observed, strict=True)):
            same(x, y, f"{where}[{i}]", strict)
    else:
        require(observed == expected, f"{where} differs ({expected!r} vs {observed!r}).")


def reproduce(model, record):
    require(record["schema"] == "neural-playground/1", "Unsupported experiment format.")
    caps = model.capabilities()
    for key in ["checkpoint", "revision", "dtype", "vocab_size", "sites"]:
        require(
            record["model"][key] == caps[key],
            f"Use the same model, revision and dtype ({key} differs).",
        )
    saved = record["run"]
    prompt = saved["prompt"]
    run = model.new_run(prompt["text"], prompt["mode"], saved["limit"])
    run.sampling = saved.get("sampling")
    same(prompt, asdict(run.prompt), "rendered input")
    # Only cut off a genuinely stopped stream. Normal runs must also match their stop reason.
    stop = lambda: saved["finish"] == "stopped" and len(run.steps) >= len(saved["steps"])
    list(model.generate(run, stop))
    same(saved, asdict(run), "original")

    def retry(details, label):
        require(details["run_id"] == saved["run_id"], "Stale edit in record.")
        changes = tuple(Change(Unit(**a["unit"]), a["gain"]) for a in details["applied"])
        measured = model.intervene(run, details["step"], changes, details["b"])
        same(details, asdict(measured), label)
        return measured

    edit = retry(record["edit"], "one-step edit") if record["edit"] else None
    original_branch = record.get("branch")
    if original_branch:
        require(
            edit
            and original_branch["edit_id"] == record["edit"]["edit_id"]
            and original_branch["run_id"] == saved["run_id"],
            "Mismatched branch.",
        )
        branch = Branch(run.run_id, edit.edit_id, edit.step, [], original_branch["limit"])
        list(
            model.continue_from(
                run,
                edit,
                branch,
                lambda: (
                    original_branch["finish"] == "stopped"
                    and len(branch.ids) >= len(original_branch["ids"])
                ),
            )
        )
        same(original_branch, asdict(branch), "one-step continuation")
        require(branch.ids[edit.step] == edit.winner, "First token differs from the measured argmax.")
        require(
            tuple(branch.ids[: edit.step]) == run.ids[: edit.step],
            "Branch suffix leaked into the shared prefix.",
        )
    notes = record.get("notes")
    if notes:
        require(notes["original"] == model.tokens.visible(run.ids), "Original text changed.")
        require(notes["continuation"] == model.tokens.visible(branch.ids), "Branch text changed.")
        identity = retry(notes["identity"], "restoration")
        require(identity.max_logit_change == 0, "Gain 100% was not an identity.")
        control = retry(notes["high_activation_control"]["edit"], "high activation control")
        act, _ = model.inspect(run, "output", control.step)
        u = control.applied[0].unit
        vector = act[u.layer, u.kind]
        require(
            abs(vector[u.channel]) == np.abs(vector).max(), "Control is not the most active channel."
        )
        trace = model.trace(run, Unit(**notes["trace"]["unit"]))
        same(notes["trace"]["values"], trace["values"], "pinned trace")
        require(notes["trace"]["peak"] == trace["peak"], "Peak differs.")
        for t in notes["search"]["tests"]:
            measured = model.intervene(
                run, t["step"], tuple(Change(Unit(**u), 0.0) for u in t["units"])
            )
            same(
                t,
                {k: getattr(measured, k) for k in ["winner", "delta_margin", "flip", "visible"]},
                "search",
            )
        require(
            all(not site.module._forward_pre_hooks for site in model.sites.values()),
            "Hook still installed.",
        )
    if "investigation" in record:
        from tools.check_study import check_study

        check_study(model, run, record, same)
    if "independent_checks" in record:
        from playground.behavior import diagnostics

        same(record["independent_checks"], diagnostics(model, run), "independent checks", strict=True)
    if "reading" in record:
        from tools.check_reading import check_reading

        check_reading(model, run, record, same)
    if "lenses" in record:
        from playground.service import Workbench
        from playground.workspace import compare_lenses
        from tools.check_study import canonical

        inputs = record["lenses"]
        require(inputs["run_id"] == saved["run_id"], "Stale lens readout.")
        if "steer" in inputs:
            require(
                edit is not None and inputs["steer"]["edit_id"] == record["edit"]["edit_id"],
                "Stale lens test.",
            )
        else:
            require(edit is None, "Missing edited readouts.")
        bench = Workbench(model)
        unit = Unit(**inputs["direction"]["unit"]) if "direction" in inputs else None
        maps = {name: bench.maps[name] for name in inputs["sources"]}
        computed = compare_lenses(
            model, maps, bench.atlas, run, inputs["step"], inputs["b"]["id"], edit, unit
        )
        same(canonical(inputs), canonical({"run_id": run.run_id, **computed}), "lenses", strict=True)
    return len(run.steps), edit


def verify_pair(model, record):
    """Replay the search, controls, complete lens tables and continuation from the two texts."""
    from playground.contracts import Pair
    from playground.domain import uid
    from playground.pairs import check_frozen, compare_prompts
    from playground.service import Workbench
    from tools.check_study import canonical

    require(record.get("schema") == "neural-pair/1", "Unsupported comparison.")
    require(record["revision"] == model.revision, "Use the recorded checkpoint revision.")
    require(record["dtype"] == model.settings.dtype, "Use the recorded precision.")
    bench = Workbench(model)
    require(record["sources"].keys() <= bench.maps.keys(), "Install the recorded lenses first.")
    bank = {key: bench.maps[key] for key in record["sources"]}
    request = Pair(session_id=uid(), run_id=uid(), job_id=uid(), **record["request"])
    computed = compare_prompts(
        model, bank, request, lambda *_a, **_kw: None, lambda: False, bench.label_edit
    )
    if "checks" in record:
        t = computed.get("transfer", {})
        require(t.get("selected") is not None, "No selected settings for a frozen check.")
        settings = t["trials"][t["selected"]]["edit"]["applied"]
        changes = tuple(Change(Unit(**e["unit"]), e["gain"]) for e in settings)
        a = computed["sides"][0]
        computed["checks"] = [
            check_frozen(
                model,
                c["prompt"],
                request.mode,
                a["ids"][: computed["step"]],
                a["b"]["id"],
                changes,
                lambda *_a, **_kw: None,
                lambda: False,
            )
            for c in record["checks"]
        ]
    same(canonical(record), canonical(computed), "paired prompts", strict=True)
    return len(computed.get("transfer", {}).get("trials", []))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "records",
        nargs="+",
        type=Path,
        help="JSON files exported from Neural Playground",
    )
    args = p.parse_args()
    model = Qwen(Settings.env())
    for path in args.records:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") == "neural-pair/1":
            n = verify_pair(model, record)
            print("PASS", path, "· both prompts ·", n, "transfer trials · layers verified")
            continue
        n, edit = reproduce(model, record)
        print(
            "PASS",
            path,
            "·",
            n,
            "steps",
            f"· t {edit.step} · flip {edit.flip} · Δ {edit.delta_margin:.6f}" if edit else "",
            "· investigation verified" if "investigation" in record else "",
            "· lens projections verified" if "lenses" in record else "",
            "· reading verified" if "reading" in record else "",
        )


if __name__ == "__main__":
    main()
