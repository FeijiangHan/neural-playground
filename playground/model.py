"""One stateless model. Every decision uses a fresh, unpadded full prefix."""

from collections.abc import Callable, Iterator
from dataclasses import asdict, replace
from threading import RLock

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

from .distribution import Distribution
from .domain import (
    MAX_GAIN,
    MAX_INPUT,
    MAX_NEW,
    Applied,
    Branch,
    Change,
    Conflict,
    Edit,
    Run,
    Step,
    Unit,
)
from .hooks import Taps, capture, check_changes, projection_sites, validate
from .settings import MODEL, Settings
from .tokens import Tokens


def select_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name not in {"cuda", "cpu", "mps"}:
        raise ValueError("NP_DEVICE must be auto, cuda, mps or cpu.")
    return torch.device(name)


def compare(
    run: Run,
    step: int,
    reference: Distribution,
    modified: Distribution,
    rival: int,
    error: float,
    applied: tuple[Applied, ...],
) -> Edit:
    a = reference.winner
    before = reference.gap(a, rival)
    after = modified.gap(a, rival)
    # A contrast prompt can nominate a token far outside both top fives.
    # Preserve its exact rank next to the two real top fives on both sides.
    both = set(reference.best + modified.best) | {rival}
    tokens = reference.tokens
    # Classify visibility conservatively. Neither whitespace nor incomplete bytes are a stage demo.
    old = tokens.text(a)
    new = tokens.text(modified.winner)
    visible = (
        a not in tokens.special
        and modified.winner not in tokens.special
        and bool(old.strip())
        and bool(new.strip())
        and old.strip() != new.strip()
        and "\ufffd" not in old + new
    )
    return Edit(
        run.run_id,
        step,
        len(run.prefix(step)) - 1,
        a,
        rival,
        modified.winner,
        reference.candidates(both),
        modified.candidates(both),
        before,
        after,
        after - before,
        a != modified.winner,
        visible,
        error,
        float(np.abs(reference.logits - modified.logits).max()),
        modified.total,
        applied,
    )


class Qwen:
    def __init__(self, settings: Settings):
        self.settings = settings
        source, self.revision = settings.resolve()
        self.device = select_device(settings.device)
        if settings.dtype not in {"float32", "bfloat16"}:
            raise ValueError("Use float32 or bfloat16 for NP_DTYPE.")
        self.dtype = getattr(torch, settings.dtype)
        torch.set_float32_matmul_precision("highest")
        if self.device.type == "cuda":
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = False
        tok = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        model, info = Qwen3_5ForCausalLM.from_pretrained(
            source,
            local_files_only=True,
            attn_implementation="eager",
            dtype=self.dtype,
            output_loading_info=True,
            use_safetensors=True,
        )
        if any(
            info.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")
        ):
            raise RuntimeError(
                "Text weight mismatch. Check the Qwen3.5-2B snapshot and Transformers version."
            )
        if (
            model.config.hidden_size,
            model.config.intermediate_size,
            len(model.model.layers),
            model.config.vocab_size,
        ) != (2048, 6144, 24, 248320):
            raise RuntimeError("This build requires the Qwen3.5-2B architecture. Check NP_MODEL_DIR.")
        self.model = model.requires_grad_(False).eval().to(self.device)
        self.tokens = Tokens(tok, model.config.eos_token_id)
        self.sites = projection_sites(model)
        self.lock = RLock()
        with torch.inference_mode():
            self.norms = {
                k: torch.linalg.vector_norm(s.module.weight.float(), dim=0).cpu().numpy()
                for k, s in self.sites.items()
            }
        probe = self.tokens.prompt("Hello", "chat")
        try:
            self.tokens.prompt("Hello", "think")
            self.think_end = 248069
        except (RuntimeError, ValueError):
            self.think_end = None
        _, taps = self.forward(probe.ids, watch=self.sites)
        if len(taps.hits) != 2 * len(model.model.layers):
            raise RuntimeError("Not all text projections ran during the startup check.")

    def capabilities(self):
        return {
            "checkpoint": MODEL if self.revision != "local-unverified" else "Local Qwen3.5-2B",
            "revision": self.revision,
            "device": str(self.device),
            "dtype": self.settings.dtype,
            "hardware": torch.cuda.get_device_name(self.device)
            if self.device.type == "cuda"
            else self.device.type.upper(),
            "location": self.settings.location,
            "backend": "PyTorch · eager · full prefix",
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "vocab_size": self.model.config.vocab_size,
            "eos": sorted(self.tokens.stops),
            "cache": False,
            "thinking": self.think_end is not None,
            "thinking_default": False,
            "think_end_id": self.think_end,
            "max_input": MAX_INPUT,
            "max_gain": MAX_GAIN,
            "max_new": MAX_NEW,
            "sampling": True,
            "parameters": self.model.num_parameters(),
            "sites": [
                {"layer": l, "kind": k, "path": s.path, "width": s.width}
                for (l, k), s in self.sites.items()
            ],
        }

    def _logits(self, ids):
        kwargs = {
            "input_ids": torch.tensor([ids], device=self.device, dtype=torch.long),
            "use_cache": False,
            "logits_to_keep": 1,
        }
        return self.model(**kwargs).logits[0, -1].float()

    @torch.inference_mode()
    def forward(self, ids: tuple[int, ...], **kwargs) -> tuple[Distribution, Taps]:
        if not ids or len(ids) > MAX_NEW:
            raise ValueError("Invalid prefix length.")
        with self.lock, capture(self.sites, len(ids), **kwargs) as taps:
            logits = self._logits(ids)
            return Distribution(logits, self.tokens), taps

    def new_run(self, text, mode, limit) -> Run:
        prompt = self.tokens.prompt(text, mode)
        if limit is not None and not 1 <= limit <= MAX_NEW:
            raise ValueError(f"Choose 1 to {MAX_NEW} new tokens.")
        return Run(prompt, min(limit or MAX_NEW, MAX_NEW - len(prompt.ids)))

    def generate(self, run: Run, cancelled: Callable[[], bool] = lambda: False) -> Iterator[Step]:
        if run.finish != "running" or run.steps:
            raise Conflict("Create a fresh run.")
        try:
            for i in range(run.limit):
                if cancelled():
                    return
                prefix = run.prompt.ids + run.ids
                scores, _ = self.forward(prefix)
                step = scores.step(
                    i, len(prefix) - 1, self.think_end if run.prompt.mode == "think" else None
                )
                if run.sampling:
                    chosen = scores.draw(run.sampling, i)
                    step = replace(step, token_id=chosen, top=scores.candidates([chosen]))
                run.steps.append(step)
                yield step
                if step.token_id in self.tokens.stops:
                    run.finish = "eos"
                    return
            run.finish = "limit"
        finally:
            if run.finish == "running":
                run.finish = "stopped"

    def replay(self, run: Run, step: int, watch=()):
        prefix = run.prefix(step)
        observed = run.steps[step]
        # Generation and replay already share the strict no-cache path. Retry from IDs once.
        for _ in range(2):
            scores, taps = self.forward(prefix, watch=watch)
            error = max(abs(float(scores.logits[t.id]) - t.logit) for t in observed.top)
            if (
                scores.draw(run.sampling, step) == observed.token_id
                and scores.best == tuple(t.id for t in observed.top[:5])
                and error <= 1e-4
            ):
                return scores, taps, error
        raise Conflict("The clean prefix does not reproduce this decision. Regenerate before testing.")

    def inspect(self, run: Run, source: str, index: int):
        if source == "input":
            ids = run.input_prefix(index)
            _, taps = self.forward(ids, watch=self.sites)
            error = None
        elif source == "output":
            _, taps, error = self.replay(run, index, watch=self.sites)
        else:
            raise ValueError("Use input or output.")
        return {k: v.float().cpu().numpy() for k, v in taps.last.items()}, error

    def intervene(
        self,
        run: Run,
        step: int,
        changes: tuple[Change, ...],
        rival: int | None = None,
        *,
        observe=None,
    ) -> Edit:
        check_changes(self.sites, changes)
        prefix = run.prefix(step)
        top = run.steps[step].top
        rival = top[1].id if rival is None else rival
        if rival == top[0].id or not 0 <= rival < self.model.config.vocab_size:
            raise ValueError("Pick a different token ID in the model vocabulary.")
        watch = {(c.unit.layer, c.unit.kind) for c in changes}
        reference, clean, error = self.replay(run, step, watch=watch)
        modified, taps = self.forward(prefix, changes=changes)
        applied = []
        for change in changes:
            u = change.unit
            key = (u.layer, u.kind)
            site = self.sites[key]
            raw, new = taps.actual[u]
            applied.append(
                Applied(
                    u,
                    site.path,
                    len(prefix) - 1,
                    (1, len(prefix), site.width),
                    change.gain,
                    float(clean.last[key][u.channel]),
                    float(raw),
                    float(new),
                    taps.hits[key],
                )
            )
        result = compare(run, step, reference, modified, rival, error, tuple(applied))
        if observe is not None:
            observe(reference, modified)
        return result

    def continue_from(
        self, run: Run, edit: Edit, branch: Branch, cancelled: Callable[[], bool] = lambda: False
    ) -> Iterator[tuple[int, int]]:
        if (
            edit.run_id != run.run_id
            or edit.edit_id != branch.edit_id
            or branch.run_id != run.run_id
            or branch.ids
            or branch.step != edit.step
            or edit.a != run.steps[edit.step].token_id
        ):
            raise Conflict("Use an edit from the current original run.")
        if not edit.step < branch.limit <= MAX_NEW - len(run.prompt.ids):
            raise ValueError("The branch must include the edited decision.")
        # No hook is installed here. Start with the verified argmax, discard all edited state.
        branch.ids.extend(run.ids[: edit.step])
        try:
            for i in range(edit.step, branch.limit):
                if cancelled():
                    return
                if i == edit.step:
                    token = edit.winner
                else:
                    scores, _ = self.forward(run.prompt.ids + tuple(branch.ids))
                    token = scores.winner
                if not edit.flip and i < len(run.steps) and token != run.steps[i].token_id:
                    raise Conflict("Identical prefixes diverged. Regenerate and check the backend.")
                branch.ids.append(token)
                yield i, token
                if token in self.tokens.stops:
                    branch.finish = "eos"
                    return
            branch.finish = "limit"
        finally:
            if branch.finish == "running":
                branch.finish = "stopped"

    def trace(self, run: Run, unit: Unit, cancelled: Callable[[], bool] = lambda: False):
        validate(self.sites, unit)
        n = len(run.steps)
        if n == 0:
            raise ValueError("There are no recorded decisions to pin.")
        p = len(run.prompt.ids) - 1
        _, taps = self.forward(run.prefix(n - 1), trace=unit)
        values = taps.trace[p : p + n].float().cpu().numpy().copy()
        checks = []
        tolerance = 1e-4 if self.dtype == torch.float32 else 0.002

        def single(t):
            if cancelled():
                raise Conflict("Trace cancelled.")
            _, check = self.forward(run.prefix(t), trace=unit)
            return float(check.trace[-1])

        peak0 = int(np.abs(values).argmax())
        for t in sorted({0, n // 2, n - 1, peak0}):
            exact = single(t)
            checks.append({"step": t, "single": exact, "error": abs(float(values[t]) - exact)})
        method = "causal pass"
        if any(c["error"] > tolerance * (1 + abs(c["single"])) for c in checks):
            method = "independent prefixes"
            known = {c["step"]: c["single"] for c in checks}
            for t in range(n):
                values[t] = known[t] if t in known else single(t)
        if not np.isfinite(values).all():
            raise Conflict("This trace contains an invalid activation. Try another unit.")
        return {
            "unit": asdict(unit),
            "valid": True,
            "values": values.tolist(),
            "peak": int(np.abs(values).argmax()),
            "start_position": p,
            "checks": checks,
            "tolerance": tolerance,
            "method": method,
        }
