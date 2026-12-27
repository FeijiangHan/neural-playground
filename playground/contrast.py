"""Find candidate features on matched texts, then run held-out and causal checks."""

import re
from dataclasses import asdict

import numpy as np

from . import advisor
from .domain import Change, Conflict, Unit
from .hooks import validate
from .investigate import matched_control

FIELDS = ("target", "near", "other")


def location(prompt, position):
    return len(prompt.ids) - 1 if position == "reply" else prompt.end - 1


def value(values, unit):
    return float(values[unit.layer, unit.kind][unit.channel])


def measure(model, prompt, position, keys):
    index = location(prompt, position)
    _, taps = model.forward(prompt.ids[: index + 1], watch=keys)
    result = {key: x.float().cpu().numpy() for key, x in taps.last.items()}
    if not all(np.isfinite(x).all() for x in result.values()):
        raise Conflict("A non-finite activation interrupted the comparison.")
    return result


def scores(x):
    """Rows x three matched texts x channels. No data from the check split."""
    targets = x[:, 0, :]
    polarity = np.where(targets.mean(axis=0) >= 0, 1, -1)
    diffs = polarity[:, None] * (targets[:, :, None] - x[:, 1:, :].transpose(0, 2, 1))
    gap = diffs.min(axis=2)
    power = np.mean(np.square(x, dtype=np.float64), axis=(0, 1))
    denom = np.sqrt(power + np.median(power) + 1e-20)
    score = gap.mean(axis=0) / denom
    return score, polarity


def rank(measurements):
    """Freeze the two strongest candidates in each family, regardless of labels."""
    options = {False: [], True: []}
    for layer, kind in sorted(measurements[0][0]):
        key = (layer, kind)
        x = np.asarray([[v[key] for v in row] for row in measurements], dtype=np.float64)
        score, sign = scores(x)
        for j in np.argsort(-score, kind="stable")[:2]:
            options[kind == "mlp"].append((float(score[j]), Unit(layer, kind, int(j)), int(sign[j])))
    order = []
    for pool in options.values():
        order.extend(sorted(pool, key=lambda e: -e[0])[:2])
    return sorted(order, key=lambda e: -e[0])


def summarize(rows, u, sign):
    pairs = []
    for row in rows:
        triple = [value(v, u) for v in row]
        gap = min(sign * (triple[0] - v) for v in triple[1:])
        pairs.append({"values": triple, "gap": gap})
    return {
        "pairs": pairs,
        "wins": sum(p["gap"] > 0 for p in pairs),
        "gap": float(np.mean([p["gap"] for p in pairs])),
    }


def visible(row):
    return tuple(set(p.ids[p.start : p.end]) for p in row)


def token_wins(row, token, present):
    target, near, other = row
    return (token in target) == present and (token in near) != present and (token in other) != present


def token_rule(texts):
    """A transparent alternative using only one token's presence or absence."""
    rows = [visible(row) for row in texts]
    tokens = sorted(set().union(*(x for row in rows for x in row)))
    best = None
    most = 0
    for present in (True, False):
        for token in tokens:
            points = sum(token_wins(row, token, present) for row in rows)
            if points > most:
                most = points
                best = {"id": token, "present": present, "discovery": points}
    return best


def apply_rule(texts, rule):
    if rule is None:
        return None
    return [token_wins(visible(row), rule["id"], rule["present"]) for row in texts]


def normalize(text):
    return " ".join(text.split()).casefold().strip(" .!?。？！")


def prompts(model, run, req):
    seen = {normalize(run.prompt.text)}
    unique = {run.prompt.ids}
    texts = []
    for i, row in enumerate(req.rows):
        items = []
        for name in FIELDS:
            raw = getattr(row, name)
            key = normalize(raw)
            if not key or key in seen:
                raise ValueError(
                    f"Row {i + 1} repeats the original prompt, another example or a blank. Use a different sentence."
                )
            seen.add(key)
            p = model.tokens.prompt(raw, run.prompt.mode)
            if len(p.ids) > 128:
                raise ValueError(f"Shorten row {i + 1} to 128 tokens per example including framing.")
            if p.ids in unique:
                raise ValueError(f"Row {i + 1} repeats the exact input IDs of another example.")
            unique.add(p.ids)
            items.append(p)
        texts.append(items)
    checks = []
    if req.controls:
        for raw in (req.controls.near, req.controls.other):
            key = normalize(raw)
            p = model.tokens.prompt(raw, run.prompt.mode)
            if not key or key in seen or p.ids in unique:
                raise ValueError(
                    "The two extra controls must differ from each other, your input and all search and test sentences."
                )
            if len(p.ids) > 128:
                raise ValueError("Keep each extra control under 128 tokens including framing.")
            seen.add(key)
            unique.add(p.ids)
            checks.append(p)
    return texts, checks


def contrast(model, run, req, atlas, send, stop, save, label):
    run.prefix(req.step)
    reference = req.reference.as_unit() if req.reference else None
    if reference:
        validate(model.sites, reference)
    texts, checks = prompts(model, run, req)
    n = len(texts) - req.holdout
    position = req.position
    send(
        "contrast_start",
        step=req.step,
        discovery=n,
        holdout=req.holdout,
        position=position,
        width=sum(site.width for site in model.sites.values()),
    )

    def observe(row, keys, index):
        values = []
        for p in row:
            advisor.check(stop)
            values.append(measure(model, p, position, keys))
        send(
            "contrast_row",
            index=index,
            positions=[location(p, position) for p in row],
            tokens=[model.tokens.text(p.ids[location(p, position)]) for p in row],
        )
        return values

    train = [observe(row, model.sites, i) for i, row in enumerate(texts[:n])]
    advisor.check(stop)
    picks = rank(train)
    if reference and all(item[1] != reference for item in picks):
        values = np.asarray([[value(v, reference) for v in row] for row in train])
        sign = 1 if values[:, 0].mean() >= 0 else -1
        picks.append((None, reference, sign))
    candidates = [
        {
            "unit": asdict(u),
            "direction": sign,
            "score": score,
            "reference": u == reference,
            "label": atlas.live(u, sign) if atlas else None,
            "discovery": summarize(train, u, sign),
        }
        for score, u, sign in picks
    ]
    cue = token_rule(texts[:n])
    if cue:
        cue["text"] = model.tokens.text(cue["id"])
    send("contrast_locked", candidates=candidates, cue=cue)
    del train
    keys = {(u.layer, u.kind) for _, u, _ in picks}
    test = [observe(row, keys, i) for i, row in enumerate(texts[n:], n)]
    advisor.check(stop)
    original = measure(model, run.prompt, position, keys)
    contrasts = [original]
    for p in checks:
        advisor.check(stop)
        contrasts.append(measure(model, p, position, keys))
    answers, _ = model.inspect(run, "output", req.step)
    index = location(run.prompt, position)
    send(
        "contrast_check",
        cue_outcomes=apply_rule(texts[n:], cue),
        input_position=index,
        output_position=len(run.prefix(req.step)) - 1,
        results=[
            {
                "holdout": summarize(test, u, sign),
                "probe": summarize([contrasts], u, sign)["pairs"][0] if checks else None,
                "input": value(original, u),
                "output": value(answers, u),
            }
            for _, u, sign in picks
        ],
    )
    if not run.sampling:
        for i, (_, u, _) in enumerate(picks):
            advisor.check(stop)
            identity = model.intervene(run, req.step, (Change(u, 1.0),))
            if identity.flip or identity.max_logit_change > 1e-4:
                raise Conflict("The identity control failed. No effect verified.")
            e = model.intervene(run, req.step, (Change(u, 0.0),))
            advisor.check(stop)
            comparison = matched_control(model, run, e, answers, None)
            save(e)
            send(
                "contrast_trial",
                index=i,
                edit=label(asdict(e)),
                control=label(asdict(comparison[0])) if comparison else None,
                identity_error=identity.max_logit_change,
            )
    advisor.check(stop)
    send("done", finish="complete")


def sentences(text, exclude):
    seen = set(exclude)
    available = []
    for line in text.splitlines():
        s = re.sub(r"^\s*(?:[•*-]|\d+[.)、）])\s*", "", line).strip().strip('"').strip()
        key = normalize(s)
        if (
            len(key) < 2
            or key in seen
            or s.endswith((":", "："))
            or len(s) > 120
            or "|" in s
            or not any(c.isalpha() for c in key)
        ):
            continue
        available.append(s)
        seen.add(key)
    return available


def pair_texts(columns):
    """Match each control column by lexical overlap only, before any measurements."""
    positive, *controls = columns
    groups = [list(x) for x in controls]

    def words(text):
        return set(re.findall(r"[\u3400-\u9fff]|[a-zA-Z0-9]+", text.casefold()))

    rows = []
    for sentence in positive[: min(10, *map(len, controls))]:
        keys = words(sentence)
        row = {"target": sentence}
        for group, field in zip(groups, ("near", "other"), strict=True):
            match = max(group, key=lambda s: len(keys & words(s)) / max(1, len(keys | words(s))))
            row[field] = match
            group.remove(match)
        rows.append(row)
    return rows


def draft(model, run, req, send, stop):
    """Generate each column separately. Visitors must review the resulting labels."""
    topics = (req.concept, req.controls.near, req.controls.other)
    if any(not s.strip() for s in topics) or len({normalize(s) for s in topics}) != 3:
        raise ValueError("Describe three distinct situations.")
    seen = {normalize(run.prompt.text)}
    columns = []
    for i, topic in enumerate(topics):
        advisor.check(stop)
        content = {"behavior": topic}
        instructions = (
            "请写12句话。每句话必须明确表达指定行为。换不同的场景、对象和用词。每句15字以内，一行一句，无标题。只输出说话人的原话。"
            if advisor.ZH.search(topic)
            else "Write 12 short messages clearly expressing this behavior. Use the voice of the speaker. Vary the verbs, subjects and situation. At most 8 words per message. One message per line, no introduction."
        )
        send("draft_rows", phase=i, rows=[])
        raw = advisor.complete(
            model,
            instructions,
            content,
            stop,
            limit=230,
            whole_lines=True,
            until=lambda s: s.count("\n") >= 12,
        )
        column = sentences(raw, seen)
        if len(column) < 8:
            retry = advisor.complete(
                model,
                instructions,
                {"behavior": topic, "new_situations": True, "avoid": column[:5]},
                stop,
                limit=180,
                whole_lines=True,
                until=lambda s: s.count("\n") >= 10,
            )
            column.extend(sentences(retry, seen | {normalize(s) for s in column}))
        seen.update(normalize(s) for s in column)
        columns.append(column)
    send("draft_rows", phase=3, rows=pair_texts(columns))
    send("done", finish="complete")
