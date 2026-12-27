"""Short-lived projection pre-hooks for unpadded, batch-one forward passes."""

import math
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn

from .domain import MAX_GAIN, Change, Kind, Unit

Key = tuple[int, Kind]
PATHS = {"mlp": "mlp.down_proj", "linear": "linear_attn.out_proj", "full": "self_attn.o_proj"}


@dataclass(frozen=True)
class Site:
    key: Key
    path: str
    module: nn.Linear
    width: int


def projection_sites(model) -> dict[Key, Site]:
    sites = {}
    cfg = model.config
    if len(cfg.layer_types) != len(model.model.layers):
        raise RuntimeError("Layer count disagrees with the text configuration.")
    for i, (layer, layer_type) in enumerate(zip(model.model.layers, cfg.layer_types, strict=True)):
        kind = {"linear_attention": "linear", "full_attention": "full"}.get(layer_type)
        if not kind:
            raise RuntimeError(f"Unrecognized attention at L{i}: {layer_type}.")
        for name in ("mlp", kind):
            subpath = PATHS[name]
            module = layer.get_submodule(subpath)
            expected = {
                "mlp": cfg.intermediate_size,
                "linear": cfg.linear_num_value_heads * cfg.linear_value_head_dim,
                "full": cfg.num_attention_heads * cfg.head_dim,
            }[name]
            if (
                not isinstance(module, nn.Linear)
                or module.in_features != expected
                or module.out_features != cfg.hidden_size
            ):
                raise RuntimeError(f"Unexpected projection geometry at L{i} {subpath}.")
            sites[i, name] = Site((i, name), f"model.layers.{i}.{subpath}", module, expected)
    return sites


def validate(sites: dict[Key, Site], unit: Unit):
    site = sites.get((unit.layer, unit.kind))
    if site is None or not 0 <= unit.channel < site.width:
        raise ValueError("Choose an existing layer, projection and channel.")


def check_changes(sites, changes: tuple[Change, ...]):
    if not 1 <= len(changes) <= 4 or len({c.unit for c in changes}) != len(changes):
        raise ValueError("Choose one to four distinct units.")
    for change in changes:
        validate(sites, change.unit)
        if not math.isfinite(change.gain) or not 0 <= change.gain <= MAX_GAIN:
            raise ValueError(f"Gain must be between 0 and {MAX_GAIN:.0%}.")


@dataclass
class Taps:
    last: dict[Key, torch.Tensor] = field(default_factory=dict)
    trace: torch.Tensor | None = None
    full: dict[Key, torch.Tensor] = field(default_factory=dict)
    controls: dict[Unit, torch.Tensor] = field(default_factory=dict)
    hits: dict[Key, int] = field(default_factory=dict)
    actual: dict[Unit, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


@contextmanager
def capture(
    sites: dict[Key, Site],
    length: int,
    *,
    watch=(),
    changes=(),
    trace: Unit | None = None,
    gradients=False,
    gain_gradients=False,
):
    """Capture input to each output projection. Always remove hooks, even on model errors."""
    taps = Taps()
    handles = []
    writes = {}
    if changes:
        check_changes(sites, changes)
        for change in changes:
            writes.setdefault((change.unit.layer, change.unit.kind), []).append(change)
    keys = set(watch).union(writes)
    if trace:
        validate(sites, trace)
        keys.add((trace.layer, trace.kind))
    if not keys.issubset(sites):
        raise ValueError("Unknown projection.")

    def observer(site: Site):
        def before(_module, args):
            x = args[0]
            key = site.key
            if x.shape != (1, length, site.width):
                raise RuntimeError(
                    f"{site.path} expected [1, {length}, {site.width}], saw {tuple(x.shape)}."
                )
            taps.hits[key] = taps.hits.get(key, 0) + 1
            if taps.hits[key] != 1:
                raise RuntimeError(f"{site.path} ran more than once.")
            if key in watch:
                taps.last[key] = x[0, -1].detach().clone()
                if gradients:
                    taps.full[key] = x
            if trace and key == (trace.layer, trace.kind):
                taps.trace = x[0, :, trace.channel].detach().clone()
            if key not in writes:
                return None
            # An upstream edit may have already affected x. Scale this pass's actual input.
            out = x.clone()
            for change in writes[key]:
                col = change.unit.channel
                gain = change.gain
                if gain_gradients:
                    gain = torch.tensor(gain, device=x.device, dtype=torch.float32, requires_grad=True)
                    taps.controls[change.unit] = gain
                out[0, -1, col] = x[0, -1, col] * gain
                taps.actual[change.unit] = (
                    x[0, -1, col].detach().clone(),
                    out[0, -1, col].detach().clone(),
                )
            return (out, *args[1:])

        return before

    try:
        for key in sorted(keys):
            site = sites[key]
            handles.append(site.module.register_forward_pre_hook(observer(site)))
        yield taps
        if set(taps.hits) != keys:
            raise RuntimeError("One or more projection hooks did not run.")
    finally:
        for handle in reversed(handles):
            handle.remove()
