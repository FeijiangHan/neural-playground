"""Browse measured values without shipping 196,608 numbers on every click."""

import numpy as np

from .domain import Unit


def summary(
    values, norms, sites, *, layer=None, kind=None, channel=None, offset=0, limit=12, focus=None
):
    tracks = []
    pool = []
    lookup = {}
    if kind not in {None, "mlp", "full", "linear", "attention"}:
        raise ValueError("Unknown unit type.")
    keys = [
        k
        for k in values
        if (layer is None or k[0] == layer)
        and (kind is None or k[1] == kind or (kind == "attention" and k[1] != "mlp"))
    ]
    if not keys:
        raise ValueError("That projection is unavailable at this layer.")
    for k, x in values.items():
        magnitude = np.abs(x)
        write = magnitude * norms[k]
        tracks.append(
            {
                "layer": k[0],
                "kind": k[1],
                "rms": float(np.sqrt(np.mean(x * x))),
                "max_abs": float(magnitude.max()),
                "width": len(x),
            }
        )
        lookup[k] = (x, magnitude, write)
        if k in keys:
            if channel is not None:
                if 0 <= channel < len(x):
                    pool.append((float(write[channel]), k, channel))
            else:
                # Include enough local winners to recover the requested global window.
                take = min(offset + limit, len(x))
                best = np.argsort(-write, kind="stable")[:take]
                pool.extend((float(write[i]), k, int(i)) for i in best)
    pool.sort(key=lambda row: (-row[0], row[1], row[2]))

    def row(u: Unit):
        k = (u.layer, u.kind)
        if k not in lookup or not 0 <= u.channel < len(lookup[k][0]):
            raise ValueError("Unknown channel.")
        x, mag, write = lookup[k]
        i = u.channel
        rank = 1 + int((mag > mag[i]).sum())
        return {
            "layer": u.layer,
            "kind": u.kind,
            "channel": i,
            "activation": float(x[i]),
            "rank": rank,
            "width": len(x),
            "write": float(write[i]),
            "norm": float(norms[k][i]),
            "path": sites[k].path,
        }

    total = sum(len(values[k]) for k in keys) if channel is None else len(pool)
    if channel is not None and not total:
        raise ValueError("Channel is outside the selected projections.")
    return {
        "tracks": sorted(tracks, key=lambda s: (s["layer"], s["kind"])),
        "items": [row(Unit(*k, i)) for _, k, i in pool[offset : offset + limit]],
        "offset": offset,
        "total": total,
        "focus": row(focus) if focus else None,
    }
