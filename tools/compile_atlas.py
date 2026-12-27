"""Build the local, read-only label and lens index. Requires pyarrow only for this step."""

import argparse
import json
import math
import sqlite3
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from playground.atlas import BLOCK, DATA_REV, FAMILIES, LENS_REV, ROOT, SOURCE, TEXT, key, width, words
from playground.settings import MODEL, REVISION, Settings
from tools.fetch_lenses import PREFIX, digest


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


SCHEMA = """
PRAGMA page_size=4096;
PRAGMA synchronous=OFF;
PRAGMA journal_mode=OFF;
PRAGMA temp_store=MEMORY;
CREATE TABLE source(layer integer,rev text);
CREATE TABLE units(id integer primary key,label text);
CREATE TABLE norms(family text primary key,values_blob blob);
CREATE TABLE evidence(page integer primary key, contents blob);
CREATE VIRTUAL TABLE idx USING fts5(labels,r,s,logit,content='',detail=column,tokenize='unicode61 remove_diacritics 0');
"""


def source(root, family, layer, table):
    if family == "head":
        p = root / PREFIX / "heads" / (table + ".parquet")
    else:
        p = root / PREFIX / (family + "_neurons") / table / f"L{layer:02d}.parquet"
    pf = pq.ParquetFile(p)
    keys = {"layer", "head", "kv_head", "channel", "pole", "neuron"}
    statkeys = {"rate", "q99", "q999", "act_top", "peak_tokens"}
    names = [
        n
        for n in pf.schema_arrow.names
        if table == "labels"
        or n in keys
        or n.endswith("_ids")
        or n == "w_norm"
        or n in statkeys
        or n[2:] in statkeys
    ]
    t = pf.read(columns=names, use_threads=False)
    if family == "head":
        t = t.filter(pc.equal(t["layer"], layer))
    count = width(family, layer)
    n = count if family == "head" else 2 * count
    if t.num_rows != n or not np.all(t["layer"].to_numpy() == layer):
        raise ValueError(f"Incorrect number of entries in {p}")
    if family == "head":
        if not np.array_equal(t["head"].to_numpy(), np.arange(count)):
            raise ValueError("Head order")
        if not np.array_equal(
            t["kv_head"].to_numpy(), np.arange(count) // (4 if layer % 4 == 3 else 1)
        ):
            raise ValueError("Unexpected head grouping")
    else:
        ids = np.tile(np.arange(count), 2)
        if not np.array_equal(t["neuron"].to_numpy(), ids) or not np.array_equal(
            t["pole"].to_numpy(), np.repeat([1, -1], count)
        ):
            raise ValueError(f"Polarity or ID mismatch in {p}")
        if family in ("ov", "qk"):
            size = 256 if layer % 4 == 3 else 128
            if not np.array_equal(t["head"].to_numpy(), ids // size) or not np.array_equal(
                t["channel"].to_numpy(), ids % size
            ):
                raise ValueError(f"OV or QK head mismatch in {p}")
    return t


@lru_cache(maxsize=1)
def vocabulary(path):
    return Tokenizer.from_file(path)


@lru_cache(maxsize=320000)
def index_word(token, path):
    if token < 0:
        return ""
    return " ".join(words(vocabulary(path).decode([token], skip_special_tokens=True)))


def load_rows(t):
    values = {}
    for name in t.column_names:
        if name.endswith("_ids"):
            a = t[name].combine_chunks()
            assert pa.types.is_fixed_size_list(a.type)
            values[name[:-4]] = (
                a.values.to_numpy(zero_copy_only=False).reshape(len(a), -1)[:, :8].tolist()
            )
    return values


def build(inputs):
    root, out, layer, tok = inputs
    path = out / f"L{layer:02d}.sqlite"
    temporary = path.with_suffix(".partial")
    temporary.unlink(missing_ok=True)
    con = sqlite3.connect(temporary)
    con.executescript(SCHEMA)
    con.execute("INSERT INTO source VALUES(?,?)", (layer, DATA_REV))
    stats = {}
    for family in FAMILIES:
        n = width(family, layer)
        if not n:
            continue
        labels = source(root, family, layer, "labels").to_pylist()
        reads = source(root, family, layer, "reads")
        acts = source(root, family, layer, "acts")
        drivers = source(root, family, layer, "drivers")
        ranks = load_rows(reads) | load_rows(drivers)
        if family in ("mlp", "ov"):
            norm = reads["w_norm"].to_numpy()[:n].astype("<f4")
            con.execute("INSERT INTO norms VALUES(?,?)", (family, norm.tobytes()))
            direct = np.load(root / "direct" / f"{family}{layer}.npy", allow_pickle=False)
            if direct.shape != (2, n, 8):
                raise ValueError("Unexpected logit lens shape.")
            ranks["logit"] = direct.reshape(n * 2, 8).tolist()
        metrics = {
            name: acts[name].to_pylist()
            for name in acts.column_names
            if name.endswith(("q99", "q999", "rate", "act_top", "peak_tokens"))
        }
        counts = stats[family] = {"rows": 0, "nonempty": 0}
        pack = [None] * BLOCK
        rows, search, packed = [], [], []
        for j in range(n if family == "head" else n * 2):
            channel, pole = (j, 1) if family == "head" else (j // 2, 1 if j % 2 == 0 else -1)
            i = channel + (n if pole < 0 else 0)
            ident = key(family, layer, channel, pole)
            lab = labels[i]
            if lab["labelled_on"] != "qwen3.5-2b":
                raise ValueError("Unexpected source checkpoint.")
            entry = {
                k: round(v, 4) if k.endswith("_conf") else v
                for k, v in lab.items()
                if k in TEXT
                or (k.endswith("_conf") and v is not None and math.isfinite(v))
                or k in ("head", "kv_head")
            }
            if family in ("ov", "qk"):
                entry["within"] = lab["channel"]
            counts["rows"] += 1
            counts["nonempty"] += int(any(entry.get(k) for k in TEXT))
            rows.append((ident, compact(entry)))
            streams = {
                k: [t for t in v[i] if t >= 0] for k, v in ranks.items() if v[i] and v[i][0] >= 0
            }
            signals = {
                k: round(v[i], 7) if isinstance(v[i], float) else v[i]
                for k, v in metrics.items()
                if v[i] is not None and (not isinstance(v[i], float) or math.isfinite(v[i]))
            }
            rec = {"ranks": streams, "stats": signals}
            if family in ("mlp", "ov"):
                rec["norm"] = round(float(norm[channel]), 7)
            pack[ident % BLOCK] = rec
            if ident % BLOCK == BLOCK - 1 or j == len(labels) - 1:
                packed.append((ident // BLOCK, zlib.compress(compact(pack).encode(), 3)))
                pack = [None] * BLOCK
            text = " ".join(words(" ".join(entry.get(k, "") for k in TEXT)))

            def rank_terms(suffix, streams=streams):
                return " ".join(
                    dict.fromkeys(
                        index_word(t, tok) for k, v in streams.items() if k.endswith(suffix) for t in v
                    )
                )

            search.append((ident, text, rank_terms("_R"), rank_terms("_S"), rank_terms("logit")))
        con.executemany("INSERT INTO units VALUES(?,?)", rows)
        con.executemany("INSERT INTO evidence VALUES(?,?)", packed)
        con.executemany("INSERT INTO idx(rowid,labels,r,s,logit) VALUES(?,?,?,?,?)", search)
    con.execute("INSERT INTO idx(idx) VALUES('optimize')")
    con.commit()
    if con.execute("PRAGMA integrity_check").fetchone() != ("ok",):
        raise ValueError("SQLite integrity error.")
    con.close()
    temporary.replace(path)
    print("Indexed", layer, stats, flush=True)
    return {"sha256": digest(path), "bytes": path.stat().st_size, "families": stats}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(".work/upstream"))
    cli.add_argument("--output", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    root = args.root
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    checked = json.loads((root / "direct" / "check.json").read_bytes())
    if checked["revision"] != REVISION or checked["compared_columns"] != 196608:
        raise ValueError("First check the pinned output weights.")
    tok = Path(Settings.env().resolve()[0]) / "tokenizer.json"
    if digest(tok) != checked["files"][tok.name]:
        raise ValueError("Tokenizer mismatch.")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        layers = list(pool.map(build, [(root, out, layer, str(tok)) for layer in range(24)]))
    totals = {
        f: {
            field: sum(l["families"].get(f, {}).get(field, 0) for l in layers)
            for field in ("rows", "nonempty")
        }
        for f in FAMILIES
    }
    result = {
        "format": 1,
        "checkpoint": MODEL,
        "revision": REVISION,
        "source": SOURCE,
        "dataset_revision": DATA_REV,
        "lens_revision": LENS_REV,
        "license": "CC-BY-4.0",
        "labeler": "Claude Haiku 5.5",
        "counts": totals,
        "layers": layers,
        "verification": checked,
    }
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(totals)


if __name__ == "__main__":
    main()
