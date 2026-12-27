"""Offline lookup for the signed Standard Logits catalog. No user text leaves the host."""

import json
import re
import sqlite3
import unicodedata
import zlib
from functools import lru_cache
from pathlib import Path

from .settings import MODEL, PINNED_FILES, REVISION

FAMILIES = ("mlp", "ov", "qk", "head")
SOURCE = "stdlogits/neuron-lens-qwen3.5"
DATA_REV = "8bd29a97fa0c1082e5576740f1f1c7b6a5dec50f"
LENS_REV = "276abe819be496a4bb2e6c064458b1ca5dbf9a68"
ROOT = Path(__file__).resolve().parents[1] / "catalog"
STRIDE = 16384
BLOCK = 32
TEXT = ("fires", "attends", "key", "query", "writes")
HAN = r"[\u3400-\u9fff]"
WORD = re.compile(HAN + r"+|(?:(?!" + HAN + r")[^\W_])+", re.UNICODE)


def words(text):
    terms = []
    for word in WORD.findall(unicodedata.normalize("NFKC", text).lower()):
        if "\u3400" <= word[0] <= "\u9fff":
            terms.extend(word)
            terms.extend(word[i : i + 2] for i in range(len(word) - 1))
        else:
            terms.append(word)
    return list(dict.fromkeys(terms))


def width(family, layer):
    if family not in FAMILIES or not 0 <= layer < 24:
        raise ValueError("Choose an available catalog layer and unit type.")
    if family == "mlp":
        return 6144
    if family == "head":
        return 8 if layer % 4 == 3 else 16
    if family == "qk" and layer % 4 == 3:
        return 0
    return 2048


def key(family, layer, channel, pole):
    if (
        not 0 <= channel < width(family, layer)
        or pole not in (-1, 1)
        or (family == "head" and pole != 1)
    ):
        raise ValueError("This signed coordinate does not exist in the catalog.")
    return FAMILIES.index(family) * STRIDE + channel * 2 + int(pole < 0)


def coordinate(layer, ident):
    family = FAMILIES[ident // STRIDE]
    return {
        "family": family,
        "layer": layer,
        "channel": (ident % STRIDE) // 2,
        "pole": -1 if ident % 2 else 1,
    }


def address(unit, activation):
    return {
        "family": "mlp" if unit.kind == "mlp" else "ov",
        "layer": unit.layer,
        "channel": unit.channel,
        "pole": 1 if activation > 0 else -1,
    }


def nlink(family, layer, channel, pole):
    code = {"mlp": "n", "ov": "ov", "qk": "qk", "head": "Q" if layer % 4 == 3 else "V"}[family]
    return f"https://neuron-lens.com/qwen3.5-2b/L{layer}/{code}{channel}"


def matches_manifest(meta):
    """Shared compatibility rules for the installer and the live adapter."""
    try:
        return (
            meta["format"] == 1
            and meta["checkpoint"] == MODEL
            and meta["revision"] == REVISION
            and meta["source"] == SOURCE
            and meta["dataset_revision"] == DATA_REV
            and meta["lens_revision"] == LENS_REV
            and meta["verification"]["files"] == PINNED_FILES
            and meta["verification"]["compared_columns"] == 196608
            and isinstance(meta["layers"], list)
            and len(meta["layers"]) == 24
        )
    except (KeyError, TypeError):
        return False


class Atlas:
    def __init__(self, adapter, root=ROOT):
        self.root = Path(root)
        self.tokens = adapter.tokens
        self.db = {}
        self.meta = json.loads((self.root / "manifest.json").read_bytes())
        if adapter.revision != REVISION or not matches_manifest(self.meta) or len(adapter.norms) != 48:
            raise ValueError("The local labels do not match this model.")
        # Validate every live output column, including custom and lower precision loads.
        for (layer, kind), norms in adapter.norms.items():
            import numpy as np

            ref = (
                self.connection(layer)
                .execute(
                    "SELECT values_blob FROM norms WHERE family=?", ("mlp" if kind == "mlp" else "ov",)
                )
                .fetchone()
            )
            raw = np.frombuffer(ref[0], dtype="<f4")
            if raw.shape != norms.shape or not np.allclose(raw, norms, rtol=2e-5, atol=2e-6):
                raise ValueError("Projection weights differ from the signed catalog.")
        self.page = lru_cache(maxsize=24)(self._page)

    def connection(self, layer):
        if layer not in self.db:
            if (self.root / f"L{layer:02}.sqlite").stat().st_size != self.meta["layers"][layer][
                "bytes"
            ]:
                raise ValueError("The local catalog is incomplete.")
            db = sqlite3.connect(
                (self.root / f"L{layer:02}.sqlite").resolve().as_uri() + "?mode=ro&immutable=1",
                uri=True,
                check_same_thread=False,
            )
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA cache_size=-1024")
            if db.execute("SELECT layer,rev FROM source").fetchone() != (layer, DATA_REV):
                db.close()
                raise ValueError("Unmatched catalog layer.")
            self.db[layer] = db
        return self.db[layer]

    def close(self):
        for db in self.db.values():
            db.close()
        self.db.clear()
        self.page.cache_clear()

    def label(self, family, layer, channel, pole):
        ident = key(family, layer, channel, pole)
        row = self.connection(layer).execute("SELECT label FROM units WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise ValueError("Catalog entry unavailable.")
        return {**coordinate(layer, ident), **json.loads(row[0])}

    def live(self, unit, value):
        if value == 0:
            return None
        return self.label(**address(unit, value))

    def _page(self, layer, page):
        row = (
            self.connection(layer)
            .execute("SELECT contents FROM evidence WHERE page=?", (page,))
            .fetchone()
        )
        if row is None:
            raise ValueError("No evidence at this coordinate.")
        return json.loads(zlib.decompress(row[0]))

    def detail(self, family, layer, channel, pole):
        ident = key(family, layer, channel, pole)
        record = self._page(layer, ident // BLOCK)[ident % BLOCK]
        rows = record["ranks"]
        ids = {i for line in rows.values() for i in line if i >= 0}
        label = self.label(family, layer, channel, pole)
        parent = None
        if family == "ov":
            parent = self.label("head", layer, label["head"], 1)
        return {
            "label": label,
            "parent": parent,
            "evidence": record,
            "tokens": {i: self.tokens.text(i) for i in sorted(ids)},
            "url": nlink(family, layer, channel, pole),
        }

    def lookup(self, query, family=None, layer=None, field="labels", limit=16):
        terms = words(query)[:10]
        if not terms:
            return []
        if field not in {"labels", "r", "s", "logit", "any"}:
            raise ValueError("Select an indexed lens.")
        match = (
            ("" + field + " : " if field != "any" else "")
            + "("
            + " AND ".join('"' + t + '"' for t in terms)
            + ")"
        )
        result = []
        for number in range(24) if layer is None else [layer]:
            db = self.connection(number)
            low = FAMILIES.index(family) * STRIDE if family else 0
            high = low + STRIDE if family else STRIDE * 4
            for ident, label, score in db.execute(
                """SELECT u.id,u.label,bm25(idx) AS score FROM idx JOIN units u ON u.id=idx.rowid
                    WHERE idx MATCH ? AND idx.rowid>=? AND idx.rowid<? ORDER BY score,u.id LIMIT ?""",
                (match, low, high, limit * 3),
            ):
                entry = json.loads(label)
                conf = max(
                    (
                        entry.get(k + "_conf", 0)
                        for k in TEXT
                        if set(terms).issubset(words(entry.get(k, "")))
                    ),
                    default=0,
                )
                result.append((-conf, score, number, ident, entry))
        result.sort(key=lambda r: r[:4])
        return [{**coordinate(number, ident), **entry} for _, _, number, ident, entry in result[:limit]]
