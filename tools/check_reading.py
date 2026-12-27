"""Recreate optional Guide measurements from the recorded prompt IDs and requests."""

from playground import contracts as c
from playground.domain import uid
from playground.service import Session, Workbench

from .check_study import canonical, collect


def pick(item, *fields):
    return {field: item[field] for field in fields if field in item}


def build_reading(events, request):
    last = {e["event"]: e for e in events}
    return {
        "status": "complete",
        "request": request,
        **pick(last["reading_start"], "run_id", "step", "steps", "reason"),
        "signals": [e["signal"] for e in events if e["event"] == "reading_signal"],
        "input": last["reading_input"]["reading"],
        "selection": last["reading_input"]["selection"],
        "view": last["reading_layers"]["view"],
        "trials": [pick(e, "reason", "edit") for e in events if e["event"] == "reading_trial"],
        **pick(last["done"], "role", "recommended", "control", "identity_error"),
    }


def build_contrast(events, request):
    last = {e["event"]: e for e in events}
    return {
        "status": "complete",
        "request": request,
        **pick(last["contrast_start"], "run_id", "width"),
        "observed": [pick(e, "positions", "tokens") for e in events if e["event"] == "contrast_row"],
        **pick(last["contrast_locked"], "candidates", "cue"),
        **pick(last["contrast_check"], "results", "cue_outcomes", "input_position", "output_position"),
        "trials": [
            pick(e, "edit", "control", "identity_error")
            for e in events
            if e["event"] == "contrast_trial"
        ],
    }


def check_reading(model, run, record, compare):
    """Check all saved measurements, not a fresh choice of favorable examples."""
    reading = record["reading"]
    stored = reading["report"]
    if stored["run_id"] != record["run"]["run_id"]:
        raise ValueError("Reading is for a different answer.")
    bench = Workbench(model)
    sid = uid()
    bench.sessions[sid] = Session(run)
    binding = {"session_id": sid, "run_id": run.run_id}
    req = stored["request"]
    events = collect(bench.reading, c.Reading(**binding, job_id=uid(), **req))
    report = build_reading(events, req)
    expected = {"report": report}
    if "inspection" in reading:
        expected["inspection"] = bench.read_input(
            c.ReadInput(**binding, index=reading["inspection"]["index"])
        )
    if "comparison" in reading:
        example = reading["comparison"]
        other = collect(
            bench.reading,
            c.CompareInput(**binding, job_id=uid(), prompt=example["text"], unit=example["unit"]),
        )
        header = next(e for e in other if e["event"] == "comparison_input")
        expected["comparison"] = {
            "status": "complete",
            "text": example["text"],
            **pick(header, "unit", "prompt", "curve"),
            "answer": other[-1]["response"],
            "end": other[-1]["end"],
            "ids": [e["token_id"] for e in other if e["event"] == "comparison_token"],
        }
    if "contrast" in reading:
        study = reading["contrast"]
        if study["run_id"] != stored["run_id"] or study["request"]["step"] != stored["step"]:
            raise ValueError("The comparison did not use the same original decision.")
        contrast = collect(bench.contrast, c.Contrast(**binding, job_id=uid(), **study["request"]))
        expected["contrast"] = build_contrast(contrast, study["request"])
    compare(canonical(reading), canonical(expected), "reading", strict=True)
    if record.get("edit"):
        for item in [stored, reading.get("contrast", {})]:
            for t in item.get("trials", []):
                if t["edit"]["edit_id"] == record["edit"]["edit_id"]:
                    compare(t["edit"], record["edit"], "applied Guide test")
