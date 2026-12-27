"""Session state lives exclusively on one model worker. No implicit prompt logging."""

import sqlite3
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field

from . import contracts as api
from .atlas import Atlas
from .behavior import diagnostics
from .domain import Branch, Conflict, Edit, Run, Unit
from .inspection import summary
from .thinking import measure_thinking
from .transports import available, describe


def put_bounded(mapping, key, value, capacity):
    mapping[key] = value
    mapping.move_to_end(key)
    while len(mapping) > capacity:
        mapping.popitem(last=False)


@dataclass
class Session:
    run: Run
    touched: float = field(default_factory=time.monotonic)
    edits: OrderedDict[str, Edit] = field(default_factory=OrderedDict)
    branches: OrderedDict[str, Branch] = field(default_factory=OrderedDict)
    inspected: OrderedDict = field(default_factory=OrderedDict)
    studies: OrderedDict = field(default_factory=OrderedDict)

    def remember(self, study):
        put_bounded(self.studies, study.study_id, study, 3)

    def study(self, study_id):
        if study_id not in self.studies:
            raise Conflict("This study has expired. Ask Qwen to test this answer again.")
        return self.studies[study_id]

    def save(self, edit: Edit):
        self.edits[edit.edit_id] = edit
        if len(self.edits) > 384:
            protected = {b.edit_id for b in self.branches.values()}
            oldest = next(key for key in self.edits if key not in protected)
            del self.edits[oldest]

    def get_edit(self, edit_id):
        if edit_id not in self.edits:
            raise Conflict("This edit is no longer available. Test it again.")
        return self.edits[edit_id]


class Workbench:
    """Serial execution lets a clean replay and its intervention form an atomic pair."""

    def __init__(self, model):
        self.model = model
        self.sessions = OrderedDict()
        self.maps = available(model)
        self.atlas = None
        try:
            self.atlas = Atlas(model)
        except (OSError, ValueError, sqlite3.Error, KeyError, TypeError):
            # A missing or incompatible reference never replaces measurements.
            self.atlas = None

    def features(self):
        info = (
            {k: v for k, v in self.atlas.meta.items() if k not in {"layers", "verification"}}
            if self.atlas
            else None
        )
        return {
            "agent": True,
            "target_search": True,
            "atlas": info,
            "reading": True,
            "lenses": describe(self.maps),
            "pairs": True,
            "pair_check": True,
        }

    def pairs(self, req: api.Pair | api.PairCheck, emit, stop):
        from .advisor import Cancelled
        from .pairs import check_frozen, compare_prompts

        def send(kind, **data):
            emit(kind, run_id=req.run_id, **data)

        try:
            if isinstance(req, api.PairCheck):
                check = check_frozen(
                    self.model,
                    req.prompt,
                    req.mode,
                    req.prefix,
                    req.target_id,
                    tuple(c.as_change() for c in req.changes),
                    send,
                    stop,
                )
                send("done", finish="complete", pair_check=check)
            else:
                result = compare_prompts(self.model, self.maps, req, send, stop, self.label_edit)
                send("done", finish="complete", pair=result)
        except Cancelled:
            send("done", finish="stopped")

    def lenses(self, req: api.LensRequest):
        from .workspace import compare_lenses

        s = self.session(req)
        edit = s.get_edit(req.edit_id) if req.edit_id else None
        unit = req.unit.as_unit() if req.unit else None
        return compare_lenses(self.model, self.maps, self.atlas, s.run, req.step, req.rival, edit, unit)

    def reference(self, req: api.Reference):
        if not self.atlas:
            raise Conflict("No matching offline catalog is installed.")
        return self.atlas.detail(req.family, req.layer, req.channel, req.pole)

    def concepts(self, req: api.Concepts):
        if not self.atlas:
            raise Conflict("No matching offline catalog is installed.")
        return {"items": self.atlas.lookup(req.query, req.family, req.layer, req.field)}

    def label_edit(self, edit):
        if self.atlas:
            for change in edit["applied"]:
                change["label"] = self.atlas.live(Unit(**change["unit"]), change["baseline_value"])
        return edit

    def reading(self, req: api.Reading | api.CompareInput, emit, stop):
        from .advisor import Cancelled
        from .reading import context, reading

        session = self.session(req)

        def send(kind, **data):
            emit(kind, run_id=session.run.run_id, **data)

        try:
            if isinstance(req, api.CompareInput):
                context(self.model, session.run, req, send, stop)
            else:
                reading(
                    self.model, session.run, req, self.atlas, send, stop, session.save, self.label_edit
                )
        except Cancelled:
            send("done", finish="stopped")

    def read_input(self, req: api.ReadInput):
        from .reading import read_input

        return read_input(self.model, self.session(req).run, req.index, self.atlas, lambda: False)

    def contrast(self, req: api.Contrast | api.Draft, emit, stop):
        from .advisor import Cancelled
        from .contrast import contrast, draft

        session = self.session(req)

        def send(kind, **data):
            emit(kind, run_id=session.run.run_id, **data)

        try:
            if isinstance(req, api.Draft):
                draft(self.model, session.run, req, send, stop)
            else:
                contrast(
                    self.model, session.run, req, self.atlas, send, stop, session.save, self.label_edit
                )
        except Cancelled:
            send("done", finish="stopped")

    def investigate(self, req: api.Investigate, emit, stop):
        from .investigate import investigate

        session = self.session(req)

        def send(kind, **data):
            if kind == "neighbors":
                for suggestion in data["neighbors"]:
                    for t in suggestion["tests"]:
                        self.label_edit(t["edit"])
            if kind == "tested":
                self.label_edit(data["edit"])
            if kind == "verified":
                if data.get("control"):
                    self.label_edit(data["control"]["edit"])
                if (data.get("preview") or {}).get("occurrence"):
                    self.label_edit(data["preview"]["occurrence"]["edit"])
            emit(kind, run_id=session.run.run_id, **data)

        investigate(
            self.model, session.run, req, self.atlas, send, stop, session.save, session.remember
        )

    def region(self, req: api.Region):
        from .hooks import validate

        study = self.session(req).study(req.study_id)
        unit = req.unit.as_unit()
        validate(self.model.sites, unit)
        return study.region(unit, self.atlas)

    def selected(self, req: api.Follow):
        session = self.session(req)
        study = session.study(req.study_id)
        if study.recommended != req.edit_id:
            raise Conflict("Select the verified edit for this study.")
        edit = session.get_edit(req.edit_id)
        return session, study, edit

    def sweep(self, req: api.Follow, emit, stop):
        from .sweep import sweep

        session, study, edit = self.selected(req)

        def send(kind, **data):
            emit(kind, run_id=session.run.run_id, **data)

        sweep(self.model, session.run, study, edit, send, stop)

    def follow(self, req: api.Follow, emit, stop):
        from .thinking import follow

        session, study, edit = self.selected(req)

        def send(kind, **data):
            emit(kind, run_id=session.run.run_id, **data)

        follow(self.model, session.run, study, edit, send, stop)

    def transfer(self, req: api.Transfer, emit, stop):
        from .transfer import transfer

        session, study, edit = self.selected(req)

        def send(kind, **data):
            if data.get("result"):
                self.label_edit(data["result"]["edit"])
            if data.get("local") and data["local"].get("edit"):
                self.label_edit(data["local"]["edit"])
            emit(kind, run_id=session.run.run_id, **data)

        transfer(
            self.model,
            session.run,
            study,
            edit,
            req.prompt,
            send,
            stop,
            adapt=req.adapt,
            atlas=self.atlas,
        )

    def recheck(self, req: api.Recheck, emit, stop):
        from .advisor import Cancelled
        from .specificity import recheck

        session, study, edit = self.selected(req)

        def send(kind, **data):
            emit(kind, run_id=session.run.run_id, **data)

        try:
            result = recheck(self.model, session.run, study, edit, req.prompt, send, stop)
            send("rechecked", study_id=study.study_id, source_edit=edit.edit_id, **result)
            send("done", finish="complete")
        except Cancelled:
            send("done", finish="stopped")

    def expire(self):
        for sid, s in list(self.sessions.items()):
            if time.monotonic() - s.touched > 3600:
                del self.sessions[sid]

    def session(self, req):
        self.expire()
        s = self.sessions.get(req.session_id)
        if not s or s.run.run_id != req.run_id:
            raise Conflict("This answer has expired. Generate again in this tab.")
        if s.run.sampling and not isinstance(
            req,
            (
                api.Export,
                api.Inspect,
                api.Trace,
                api.Reading,
                api.ReadInput,
                api.CompareInput,
                api.Contrast,
                api.Draft,
            ),
        ):
            raise Conflict("Run with Greedy to test causal edits.")
        s.touched = time.monotonic()
        self.sessions.move_to_end(req.session_id)
        return s

    def clear(self, req: api.Request):
        self.sessions.pop(req.session_id, None)
        return {"cleared": True}

    def run(self, req: api.Start, emit, stop):
        run = self.model.new_run(req.prompt, req.mode, req.max_new_tokens)
        run.sampling = req.sampling.model_dump() if req.sampling else None
        self.expire()
        put_bounded(self.sessions, req.session_id, Session(run), 8)

        def send(kind, **values):
            emit(kind, run_id=run.run_id, **values)

        send("run", prompt=self.model.tokens.prompt_view(run.prompt), limit=run.limit)
        for step in self.model.generate(run, stop):
            send("token", step=asdict(step), groups=self.model.tokens.groups(run.ids, final=False))
        send(
            "done",
            finish=run.finish,
            groups=self.model.tokens.groups(run.ids),
            diagnostics=diagnostics(self.model, run),
        )

    def inspect(self, req: api.Inspect):
        s = self.session(req)
        key = (req.source, req.index)
        if key not in s.inspected:
            put_bounded(s.inspected, key, self.model.inspect(s.run, *key), 4)
        values, error = s.inspected[key]
        s.inspected.move_to_end(key)
        result = {
            "source": req.source,
            "index": req.index,
            "position": len(s.run.prefix(req.index)) - 1 if req.source == "output" else req.index,
            "replay_error": error,
            **summary(
                values,
                self.model.norms,
                self.model.sites,
                layer=req.layer,
                kind=req.kind,
                channel=req.channel,
                offset=req.offset,
                limit=req.limit,
                focus=req.focus.as_unit() if req.focus else None,
            ),
        }

        if self.atlas:
            for item in [*result["items"], result["focus"]]:
                if item:
                    unit = Unit(item["layer"], item["kind"], item["channel"])
                    item["label"] = self.atlas.live(unit, item["activation"])
        return result

    def trace(self, req: api.Trace):
        return self.model.trace(self.session(req).run, req.unit.as_unit())

    def edit(self, req: api.TestEdit):
        s = self.session(req)
        measure = {}
        study = s.study(req.study_id) if req.study_id else None
        if study and (study.plan.step != req.step or study.rival != req.rival):
            raise Conflict("That study belongs to a different decision.")

        def observe(before, after):
            if study and study.plan.goal:
                goal = study.plan.goal
                measure.update(before=goal.score(before), after=goal.score(after))

        result = self.model.intervene(
            s.run,
            req.step,
            tuple(c.as_change() for c in req.changes),
            req.rival,
            observe=observe if study else None,
        )
        s.save(result)
        return {
            "edit": self.label_edit(asdict(result)),
            **({"measure": measure or None} if study else {}),
        }

    def search(self, req: api.Search, emit, stop):
        from .search import find

        s = self.session(req)

        def send(kind, **values):
            if kind == "tested":
                self.label_edit(values["edit"])
            emit(kind, run_id=s.run.run_id, **values)

        find(self.model, s.run, req, send, stop, s.save)

    def branch(self, req: api.Create, emit, stop):
        s = self.session(req)
        r = s.run
        parent = s.get_edit(req.edit_id)
        # A manual stop is a comparison boundary. A natural EOS is a model
        # decision and the edited branch may legitimately end somewhere else.
        limit = len(r.steps) if r.finish == "stopped" else r.limit
        b = Branch(r.run_id, parent.edit_id, parent.step, [], limit)
        put_bounded(s.branches, b.branch_id, b, 24)

        def send(kind, **values):
            emit(kind, run_id=r.run_id, branch_id=b.branch_id, edit_id=b.edit_id, **values)

        send("branch", step=b.step, limit=b.limit)
        for i, token in self.model.continue_from(r, parent, b, stop):
            send(
                "token",
                index=i,
                token_id=token,
                groups=self.model.tokens.groups(b.ids, final=False),
                common=b.common_count(r.ids),
            )
        send(
            "done",
            finish=b.finish,
            ids=b.ids,
            groups=self.model.tokens.groups(b.ids),
            common=b.common_count(r.ids),
            timing=measure_thinking(self.model.tokens, b.ids) if r.prompt.mode == "think" else None,
        )

    def export(self, req: api.Export):
        s = self.session(req)
        branch = s.branches.get(req.branch_id)
        if req.branch_id and (not branch or (req.edit_id and branch.edit_id != req.edit_id)):
            raise Conflict("Choose the branch's own experiment.")
        edit_id = branch.edit_id if branch else req.edit_id
        return {
            "schema": "neural-playground/1",
            "catalog": self.features()["atlas"],
            "contains_prompt": True,
            "model": {**self.model.capabilities(), "thinking": s.run.prompt.mode == "think"},
            "run": asdict(s.run),
            "edit": asdict(s.get_edit(edit_id)) if edit_id else None,
            "branch": asdict(branch) if branch else None,
        }
