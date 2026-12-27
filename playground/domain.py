"""Value objects. Indices are zero based and end offsets are exclusive."""

from dataclasses import dataclass, field
from typing import Literal
from uuid import uuid4

Kind = Literal["mlp", "full", "linear"]
Mode = Literal["chat", "raw", "think"]
MAX_INPUT = 512
MAX_GAIN = 100.0
MAX_NEW = 262144  # Total context of the pinned Qwen checkpoint, including the prompt.


def uid() -> str:
    return uuid4().hex


class Conflict(ValueError):
    """An observation is missing, expired or does not match the recorded execution."""


@dataclass(frozen=True, slots=True)
class Unit:
    layer: int
    kind: Kind
    channel: int


@dataclass(frozen=True, slots=True)
class Change:
    unit: Unit
    gain: float


@dataclass(frozen=True, slots=True)
class Prompt:
    text: str
    mode: Mode
    rendered: str
    ids: tuple[int, ...]
    # Exact model positions for the visible user prompt, excluding any chat framing.
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Candidate:
    id: int
    text: str
    piece: str
    special: bool
    rank: int
    logit: float
    probability: float


@dataclass(frozen=True, slots=True)
class Step:
    index: int
    position: int
    token_id: int
    top: tuple[Candidate, ...]
    margin: float
    probability_sum: float
    close_probability: float | None = None


@dataclass(slots=True)
class Run:
    prompt: Prompt
    limit: int
    run_id: str = field(default_factory=uid)
    steps: list[Step] = field(default_factory=list)
    finish: str = "running"
    sampling: dict | None = None

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(s.token_id for s in self.steps)

    def prefix(self, step: int) -> tuple[int, ...]:
        """Predict Y[t] without ever showing Y[t] to the model."""
        if not 0 <= step < len(self.steps):
            raise ValueError("Select a recorded output step.")
        return self.prompt.ids + self.ids[:step]

    def input_prefix(self, position: int) -> tuple[int, ...]:
        if not 0 <= position < len(self.prompt.ids):
            raise ValueError("Input position is outside the prompt.")
        return self.prompt.ids[: position + 1]


@dataclass(frozen=True, slots=True)
class Applied:
    unit: Unit
    path: str
    position: int
    shape: tuple[int, ...]
    gain: float
    baseline_value: float
    hook_input: float
    value: float
    hits: int


@dataclass(frozen=True, slots=True)
class Edit:
    run_id: str
    step: int
    position: int
    a: int
    b: int
    winner: int
    before: tuple[Candidate, ...]
    after: tuple[Candidate, ...]
    margin_before: float
    margin_after: float
    delta_margin: float
    flip: bool
    visible: bool
    replay_error: float
    max_logit_change: float
    probability_sum: float
    applied: tuple[Applied, ...]
    edit_id: str = field(default_factory=uid)


@dataclass(slots=True)
class Branch:
    run_id: str
    edit_id: str
    step: int
    ids: list[int]
    limit: int
    branch_id: str = field(default_factory=uid)
    finish: str = "running"

    def common_count(self, original: tuple[int, ...]) -> int:
        for i, (a, b) in enumerate(zip(original, self.ids)):
            if a != b:
                return i
        return min(len(original), len(self.ids))
