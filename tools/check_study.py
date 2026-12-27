"""Recreate an opt-in investigation from its original request and compare the saved evidence."""

from collections.abc import Mapping

from playground import contracts as c
from playground.domain import uid
from playground.service import Session, Workbench


def collect(worker, request):
    events = []
    worker(request, lambda event, **data: events.append(dict(event=event, **data)), lambda: False)
    if not events or events[-1].get("finish") != "complete":
        raise ValueError("Replay did not complete.")
    return events


def build_report(events):
    report = {"tests": [], "status": "complete", "stage": "done"}
    for packet in events:
        kind = packet["event"]
        if kind == "located":
            if report["tests"]:
                old = [row for row in report.get("previous", []) if row["step"] != packet["step"]]
                report["previous"] = [*old, {"step": report["step"], "tests": report["tests"]}]
                report["tests"] = []
            report.pop("goal", None)
        if kind == "tested":
            report["tests"].append({k: packet[k] for k in ("edit", "estimate", "measure", "reason")})
        elif kind in {
            "routing",
            "objective",
            "located",
            "layers",
            "field",
            "proposals",
            "neighbors",
            "verified",
            "done",
        }:
            report.update({k: v for k, v in packet.items() if k not in {"event", "finish", "order"}})
    return report


def canonical(data):
    # IDs change between processes. Preserve all links and distinct identities across evidence.
    ids = {}

    def visit(value, key=""):
        if isinstance(value, Mapping):
            return {k: visit(value[k], k) for k in sorted(value) if k not in {"request_id", "job_id"}}
        if isinstance(value, (tuple, list)):
            return [visit(item) for item in value]
        if isinstance(value, str) and key in {
            "run_id",
            "edit_id",
            "first_edit_id",
            "repeat_edit_id",
            "study_id",
            "source_edit",
            "recommended",
            "selected",
        }:
            return ids.setdefault(value, len(ids))
        return value

    return visit(data)


def check_study(model, run, record, compare):
    stored = record["investigation"]
    if stored.get("run_id") != record["run"]["run_id"]:
        raise ValueError("Investigation belongs to another generation.")
    if not stored.get("request"):
        raise ValueError(
            "Missing the original investigation request. Export again with the latest web build."
        )
    bench = Workbench(model)
    sid = uid()
    bench.sessions[sid] = Session(run)
    binding = {"session_id": sid, "run_id": run.run_id}
    request = c.Investigate(**binding, job_id=uid(), **stored["request"])
    events = collect(bench.investigate, request)
    report = build_report(events)
    report.update(
        start=request.step, scope=request.scope, question=request.question, request=stored["request"]
    )
    study_id = report["field"]["study_id"]
    manual = stored.get("manualTests", [])
    if len(manual) > 32 or len(stored.get("transfers", [])) > 6:
        raise ValueError("Too many reports for a single investigation.")
    for row in manual:
        edit = row["edit"]
        changes = [{**a["unit"], "gain": a["gain"]} for a in edit["applied"]]
        actual = bench.edit(
            c.TestEdit(
                **binding, study_id=study_id, step=report["step"], rival=edit["b"], changes=changes
            )
        )
        report.setdefault("manualTests", []).append(
            {**actual, "estimate": None, "reason": row["reason"]}
        )
    chosen = {**binding, "study_id": study_id, "edit_id": report["recommended"]}
    if len(stored.get("rechecks", [])) > 6:
        raise ValueError("Too many controls.")
    for item in stored.get("rechecks", []):
        events = collect(bench.recheck, c.Recheck(**chosen, job_id=uid(), prompt=item["prompt"]))
        result = next(e for e in events if e["event"] == "rechecked")
        report.setdefault("rechecks", []).append(
            {k: v for k, v in result.items() if k not in ("run_id", "event")}
        )
    if stored.get("sweep") is not None:
        scan = collect(bench.sweep, c.Follow(**chosen, job_id=uid()))
        header = scan[0]
        report["sweep"] = {k: header[k] for k in ("study_id", "source_edit", "start", "end", "basis")}
        report["sweep"]["points"] = [p["point"] for p in scan if p["event"] == "sweep_point"]
    if stored.get("follow") is not None:
        follow = collect(bench.follow, c.Follow(**chosen, job_id=uid()))
        report["follow"] = next(e for e in follow if e["event"] == "follow_result")
    for item in stored.get("transfers", []):
        transfer = collect(
            bench.transfer,
            c.Transfer(**chosen, job_id=uid(), prompt=item["prompt"], adapt="local" in item),
        )
        report.setdefault("transfers", []).append(
            next(e for e in transfer if e["event"] == "transfer_result")
        )
    # UI progress and cancellation notices contain no scientific measurements.
    relevant = {
        k: v
        for k, v in stored.items()
        if k
        not in {
            "transferMessage",
            "transferProgress",
            "followMessage",
            "followProgress",
            "sweepMessage",
            "sweepProgress",
            "recheckProgress",
            "recheckMessage",
        }
    }
    compare(canonical(relevant), canonical(report), "investigation", strict=True)
    if record.get("edit") and record["edit"]["edit_id"] == stored.get("recommended"):
        selected = next(
            t["edit"] for t in stored["tests"] if t["edit"]["edit_id"] == stored["recommended"]
        )
        compare(selected, record["edit"], "applied recommendation")
    if record.get("edit") and stored.get("audit"):
        for row in stored["audit"]["rows"]:
            subset = row.get("edit")
            if subset and subset["edit_id"] == record["edit"]["edit_id"]:
                compare(subset, record["edit"], "applied subset")
