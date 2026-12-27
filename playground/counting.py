"""Verify a narrow, explicit counting task against the original input characters."""

import re

LETTER = r"""(?:the letter\s+)?['"“‘]?([a-z])['"”’]?(?:['’]?s)?"""
WORD = r"""(?:the word\s+)?['"“‘]?([a-z]{1,64})['"”’]?"""
END = r"""\s*[?.!？。]?\s*(?:(?:(?:reply|answer) with )?(?:just the number|only the number|one digit only|digits only)|只(?:回答|输出|写|给出)数字)?[.。!]?"""


def question(prompt):
    en = (
        r"(?:how many|count(?: the)?)\s+" + LETTER + r"\s+(?:are (?:there )?)?in\s+" + WORD,
        r"how many times does\s+" + LETTER + r"\s+(?:appear|occur)\s+in\s+" + WORD,
    )
    for pattern in en:
        match = re.fullmatch(pattern + END, prompt.strip(), re.ASCII | re.IGNORECASE)
        if match:
            return tuple(map(str.lower, match.groups()))
    zh = re.fullmatch(
        WORD + r"\s*(?:里面|里|中)\s*(?:一共)?有(?:几个|多少个?)(?:字母)?\s*" + LETTER + END,
        prompt.strip(),
        re.ASCII | re.IGNORECASE,
    )
    if zh:
        return zh[2].lower(), zh[1].lower()
    return None


ROW = re.compile(r"(?m)^[ \t]*(\d{1,3})[.)][ \t]*\**([a-zA-Z])\**(?:[ \t]*\((\d{1,3})\))?[ \t]*$")
TOTAL = re.compile(r"""(?i)\bthere (?:are|is)\s+\**(\d{1,3})\**\s+['"]?([a-z])['"]?(?:['’]?s)?\b""")
DIGITS = re.compile(r"\s*\**(\d{1,3})\**[.]?\s*")


def read(text, letter):
    rows = list(ROW.finditer(text))
    if any(int(m[1]) != i for i, m in enumerate(rows, 1)):
        return None
    number = DIGITS.fullmatch(text)
    if not number:
        totals = list(TOTAL.finditer(text))
        if len(totals) != 1 or totals[0][2].lower() != letter or not rows:
            return None
        number = totals[0]
        if number.start() < rows[-1].end():
            return None
    return rows, number


def diagnose(run, tokens):
    if run.prompt.mode != "chat" or run.finish != "eos" or run.sampling:
        return None
    match = question(run.prompt.text)
    if not match:
        return None
    letter, word = match
    groups = tokens.groups(run.ids)
    text = "".join(g["text"] for g in groups)
    parsed = read(text, letter)
    if not parsed:
        return None
    rows, number = parsed
    observed = "".join(m[2].lower() for m in rows)
    count = word.count(letter)
    info = {
        "word": word,
        "letter": letter,
        "expected": count,
        "reported": int(number[1]),
        "observed": observed,
        "positions": [i + 1 for i, c in enumerate(word) if c == letter],
    }
    if count == int(number[1]):
        return info
    if rows:
        i = next((i for i, (a, b) in enumerate(zip(word, observed)) if a != b), None)
        if i is None:
            return info
        offset, target = rows[i].start(2), word[i]
        info["position"] = i + 1
    else:
        if count > 9 or len(number[1]) != 1:
            return info
        offset, target = number.start(1), str(count)
    for g in groups:
        if offset < len(g["text"]):
            if g["text"].strip() == g["text"][offset]:
                info.update(step=g["start"], target=target)
            break
        offset -= len(g["text"])
    return info


def verified(text, info):
    parsed = read(text, info["letter"])
    if not parsed:
        return False
    rows, number = parsed
    if int(number[1]) != info["expected"]:
        return False
    if not info["observed"]:
        return not rows
    if "".join(m[2].lower() for m in rows) != info["word"]:
        return False
    return all(
        not m[3] or int(m[3]) == info["word"][:i].count(info["letter"]) for i, m in enumerate(rows, 1)
    )


def explain(info, view, preview, results, best, lang):
    zh = lang == "zh"
    target = info["target"]
    pos = ", ".join(map(str, info["positions"])) or "∅"
    word, letter, n, old = (info[k] for k in ("word", "letter", "expected", "reported"))
    parts = [
        f"按输入逐字核对，{word} 中 {letter} 出现在第 {pos} 位，共 {n} 个。原回答是 {old}。"
        if zh
        else f"Counting the input characters gives {n} occurrences of “{letter}” in {word} (positions {pos}). Qwen reported {old}."
    ]
    if info["observed"]:
        i = info["position"]
        actual = info["observed"][i - 1]
        parts.append(
            f"逐字列表首次不符在第 {i} 位，模型写了 {actual}，这里应该是 {target}。"
            if zh
            else f"The first mismatch in the list is letter {i}. Qwen wrote “{actual}” where the input has “{target}”."
        )
    else:
        parts.append(
            "回答只给了数字，无法定位更早的计数错误。"
            if zh
            else "Only the number was visible. Earlier counting steps cannot be checked."
        )
    rows = view["rows"]
    last = next((row for row in reversed(rows) if row["winner"] != view["a"]["id"]), None)
    layer = last["layer"] + 1 if last else 0
    winner = view["a"]["text"].strip()
    parts.append(
        f"从 L{layer} 到最后一层，直接读出的首选都是 {winner}。"
        if zh
        else f"From L{layer} through the final layer, the logit lens ranked “{winner}” first."
    )
    if best:
        singles = [
            (e, m)
            for e, m in results
            if len(e.applied) == 1
            and any(a.unit == e.applied[0].unit and a.gain == e.applied[0].gain for a in best.applied)
        ]
        if singles:
            e, m = max(singles, key=lambda pair: pair[1]["after"]["mass"])
            a = e.applied[0]
            u = a.unit
            tag = f"L{u.layer} {u.kind.upper()} {u.channel} × {a.gain:.0%}"
            effect = f"{m['before']['mass']:.3%} → {m['after']['mass']:.3%}"
            parts.append(
                f"单独测试 {tag} 时，{target} 的概率为 {effect}。"
                if zh
                else f"Testing {tag} alone gave P(“{target}”) {effect}."
            )
    ok = preview and preview["improved"]
    if ok:
        parts.append(
            f"只改这一步后，新回答通过核对，计数为 {n}。"
            if zh
            else f"After one edited step, the regenerated answer passed the check with {n}."
        )
    else:
        parts.append("没有验证到完整修正。" if zh else "No complete correction was verified.")
    parts.append(
        "干预能说明局部影响，无法证明哪个神经元最先出错。"
        if zh
        else "This tests local influence. It cannot identify a unique faulty neuron."
    )
    return ("" if zh else " ").join(parts)
