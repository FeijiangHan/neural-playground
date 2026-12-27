"""Protocol shared by HTTP handlers and the serialized inference worker."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .domain import MAX_GAIN, MAX_NEW, Change, Kind, Mode, Unit, uid

Key = Annotated[str, Field(min_length=8, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")]
Index = Annotated[int, Field(ge=0, le=MAX_NEW - 1)]
PAIR_WINDOW = 24


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Coordinate(Payload):
    layer: Index
    kind: Kind
    channel: Index

    def as_unit(self):
        return Unit(self.layer, self.kind, self.channel)


class Modification(Coordinate):
    gain: float = Field(ge=0, le=MAX_GAIN)

    def as_change(self):
        return Change(self.as_unit(), self.gain)


class Request(Payload):
    session_id: Key
    request_id: Key = Field(default_factory=uid)


class Job(Request):
    job_id: Key


class Sampling(Payload):
    temperature: float = Field(default=0.7, ge=0.01, le=2)
    top_p: float = Field(default=0.9, gt=0, le=1)
    top_k: int = Field(default=20, ge=0, le=248320)
    seed: int = Field(default=42, ge=0, le=4294967295)


class Start(Job):
    prompt: str = Field(min_length=1, max_length=8192)
    mode: Mode = "chat"
    sampling: Sampling | None = None
    max_new_tokens: int | None = Field(default=None, ge=1, le=MAX_NEW)


class Stored(Request):
    run_id: Key


class Pair(Job):
    run_id: Key
    first: str = Field(min_length=1, max_length=8192)
    second: str = Field(min_length=1, max_length=8192)
    mode: Literal["chat", "raw"] = "chat"
    ceiling: float = Field(default=3.0, ge=1, le=MAX_GAIN)


class PairCheck(Job):
    """The client freezes the selected intervention before seeing this new run."""

    run_id: Key
    prompt: str = Field(min_length=1, max_length=8192)
    mode: Literal["chat", "raw"]
    prefix: list[Annotated[int, Field(ge=0)]] = Field(max_length=PAIR_WINDOW - 1)
    target_id: int = Field(ge=0)
    changes: list[Modification] = Field(min_length=1, max_length=4)


class Inspect(Stored):
    source: Literal["input", "output"] = "output"
    index: Index
    layer: Index | None = None
    kind: Literal["mlp", "full", "linear", "attention"] | None = None
    channel: Index | None = None
    offset: int = Field(default=0, ge=0, le=200000)
    limit: int = Field(default=12, ge=1, le=128)
    focus: Coordinate | None = None


class Reading(Job):
    run_id: Key
    step: Index | None = None
    index: Index | None = None


class ReadInput(Stored):
    index: Index


class CompareInput(Job):
    run_id: Key
    prompt: str = Field(min_length=1, max_length=8192)
    unit: Coordinate


Example = Annotated[str, Field(min_length=1, max_length=240)]


class Triple(Payload):
    target: Example
    near: Example
    other: Example


class Controls(Payload):
    near: Example
    other: Example


class Contrast(Job):
    controls: Controls | None = None
    run_id: Key
    step: Index
    concept: str = Field(min_length=1, max_length=120)
    position: Literal["last", "reply"] = "reply"
    rows: list[Triple] = Field(min_length=8, max_length=16)
    holdout: int = Field(default=4, ge=2, le=6)
    reference: Coordinate | None = None

    @model_validator(mode="after")
    def sufficient_data(self):
        if len(self.rows) - self.holdout < 6:
            raise ValueError("Use at least six rows for discovery.")
        return self


class Draft(Job):
    controls: Controls
    run_id: Key
    concept: str = Field(min_length=1, max_length=120)


class Trace(Stored):
    unit: Coordinate


class LensRequest(Stored):
    step: Index
    rival: int = Field(ge=0, lt=248320)
    unit: Coordinate | None = None
    edit_id: Key | None = None


class TestEdit(Stored):
    study_id: Key | None = None
    step: Index
    rival: int | None = Field(default=None, ge=0, le=500000)
    changes: list[Modification] = Field(min_length=1, max_length=4)


class Region(Stored):
    study_id: Key
    unit: Coordinate


class Follow(Job):
    run_id: Key
    study_id: Key
    edit_id: Key


class Transfer(Follow):
    adapt: bool = False
    prompt: str = Field(min_length=1, max_length=8192)


class Recheck(Follow):
    prompt: str = Field(min_length=1, max_length=8192)


class Search(Job):
    run_id: Key
    positions: int = Field(default=3, ge=1, le=12)
    per_type: int = Field(default=2, ge=1, le=6)
    budget: int = Field(default=15, ge=1, le=156)
    ranking: Literal["sensitivity", "write"] = "sensitivity"
    groups: bool = True


class Create(Job):
    run_id: Key
    edit_id: Key


class Export(Stored):
    edit_id: Key | None = None
    branch_id: Key | None = None
    include_prompt: bool = False

    @model_validator(mode="after")
    def opt_in(self):
        if not self.include_prompt:
            raise ValueError("Export includes the prompt. Confirm before downloading.")
        return self


CatalogKind = Literal["mlp", "ov", "qk", "head"]


class Reference(Request):
    family: CatalogKind
    layer: int = Field(ge=0, le=23)
    channel: int = Field(ge=0, le=6143)
    pole: int = Field(ge=-1, le=1)


class Concepts(Request):
    query: str = Field(min_length=1, max_length=96)
    field: Literal["labels", "r", "s", "logit", "any"] = "labels"
    family: CatalogKind | None = None
    layer: int | None = Field(default=None, ge=0, le=23)


class Investigate(Job):
    # Explicit opt-in keeps past exports reproducible and their original ceilings intact.
    target_limit: float | None = Field(default=None, ge=1.5, le=MAX_GAIN)
    audit: bool = False
    max_gain: float = Field(default=1.5, ge=1.5, le=MAX_GAIN)
    run_id: Key
    step: Index
    question: str = Field(default="", max_length=320)
    rival: int | None = Field(default=None, ge=0, le=500000)
    focus: Coordinate | None = None
    language: Literal["auto", "en", "zh"] = "auto"
    mode: Literal[
        "count",
        "calculation",
        "replace",
        "ask",
        "explain",
        "seek",
        "avoid",
        "loop",
        "shorter",
        "longer",
        "villain",
        "kind",
    ] = "ask"
    scope: Literal["step", "answer"] = "step"
    targets: list[Annotated[str, Field(min_length=1, max_length=48)]] = Field(
        default_factory=list, max_length=8
    )
