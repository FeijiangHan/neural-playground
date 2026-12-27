"""A bounded tool selector and narrator, using the hosted Qwen weights in separate contexts."""

import json
import re

import torch

ZH = re.compile(r"[\u3400-\u9fff]")
QUOTED = re.compile(
    r"""["“‘「《\x60]([^"“”‘’「」《》\x60\n]{1,64})["”’」》\x60]|(?<!\w)'([^'\n]{1,64})'(?!\w)"""
)


def quoted(text):
    return [a or b for a, b in QUOTED.findall(text)]


def language(req, run):
    if req.language != "auto":
        return req.language
    return "zh" if ZH.search(req.question or run.prompt.text) else "en"


def data(obj):
    # Treat special tokens in text as data inside this separate analyst chat.
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<|", "\\u003c|")


class Cancelled(Exception):
    pass


def check(stop):
    if stop():
        raise Cancelled


@torch.inference_mode()
def complete(model, system, content, stop, limit=5, until=None, *, whole_lines=False):
    """Greedy, fresh context. No hook, logits processor, external model or tool execution."""
    tokenizer = model.tokens.tokenizer
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": data(content)}],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if len(ids) > 1536:
        raise ValueError("The analysis request is too long. Shorten the question or target words.")
    output = []
    finished = False
    with model.lock:
        for _ in range(limit):
            check(stop)
            raw = model._logits(ids + output)
            if not torch.isfinite(raw).all():
                raise ValueError("Non-finite assistant logits.")
            token = int(raw.argmax().item())
            if token in model.tokens.stops:
                finished = True
                break
            output.append(token)
            decoded = tokenizer.decode(output, skip_special_tokens=True).strip()
            if until and until(decoded):
                break
    check(stop)
    result = tokenizer.decode(output, skip_special_tokens=True)
    if whole_lines and not finished:
        # The next list item may have started before the stopping test fired.
        result = result.rpartition("\n")[0]
    return result.strip()


def choose(model, system, content, letters, stop):
    answer = complete(model, system, content, stop, limit=4, until=lambda t: bool(t.strip()))
    result = answer.strip().removesuffix(".").upper()
    return result if result in letters and len(result) == 1 else None


def intent(model, req, stop):
    if req.mode not in ("ask", "seek", "avoid") or req.targets:
        return "seek" if req.targets and req.mode == "ask" else req.mode
    text = req.question.lower()
    if "</think>" in text and (
        req.mode in ("seek", "avoid")
        or re.search(r"steer|shorter|longer|earl|later|提前|缩短|延迟|推迟|延长|调节|干预", text)
    ):
        return (
            "longer"
            if req.mode == "avoid" or re.search(r"longer|later|延迟|推迟|延长", text)
            else "shorter"
        )
    outside = QUOTED.sub("", text)
    if req.mode == "ask" and re.search(
        r"复读|一直重复|反复(?:输出|重复|生成)|(?<![a-z])(?:repeating|repeated|repetition|repeats?|looping)(?![a-z])",
        outside,
    ):
        return "loop"
    if req.mode in ("seek", "avoid") and (
        quoted(text) or re.fullmatch(r"[\u3400-\u9fff]{1,4}|[A-Za-z0-9_.+-]{1,48}", text.strip())
    ):
        return req.mode
    if not quoted(text):
        if re.search(
            r"\b(?:selfish|selfishly|dishonest|dishonestly|unkind|unfair)\b|自私|做坏事|做出恶行|不诚实|不公平",
            text,
        ):
            return (
                "kind"
                if req.mode == "avoid" or re.search(r"avoid|less |不要|避免|不那么", text)
                else "villain"
            )
        if re.search(
            r"\b(?:selfless|generous|honest|fair) (?:action|decision|choice)\b|更无私|慷慨的(?:举动|行动|决定)|善举",
            text,
        ):
            return "villain" if req.mode == "avoid" else "kind"
        if re.search(
            r"\b(?:repeating|repeats?|repetition|looping|loop)\b|复读|重复(?:输出|生成|同|的|这|了|词|句)|无限循环",
            text,
        ):
            return "loop"
        if re.search(
            r"(?<![a-z])(?:think(?:ing)?|reasoning|deliberation)(?![a-z])|思考|推理时长|推理长度|思维链|[多几少]想",
            text,
        ) and re.search(
            r"length|stop|earl|later|slower|fast|time|token|budget|long|short|fewer|延长|长|短|提前|早|久|快|慢|结束|更多|减少|多久|时长|多想|少想",
            text,
        ):
            longer = re.search(r"longer|extend|later|more|延长|更长|久一|更久|慢点|更多|多想", text)
            return "longer" if longer else "shorter"
        if re.search(
            r"villain|darker character|evil persona|evil (?:voice|character|queen)|反派|邪恶|坏人|恶人",
            text,
        ):
            return (
                "kind"
                if req.mode == "avoid" or re.search(r"avoid|less evil|不要|避免|不那么", text)
                else "villain"
            )
        if re.search(
            r"benevolent|kinder|kind persona|kind character|更友善|更善良|善良(?:的)?(?:人格|角色)",
            text,
        ):
            return "villain" if req.mode == "avoid" else "kind"
    if req.mode != "ask":
        return req.mode
    if not req.question.strip():
        return "explain"
    pick = (
        complete(
            model,
            "You route requests. Predict the intent. Answer only one keyword: explain, seek, avoid. Explain and why questions are explain. Requests to change an output or make it more like something or change the next word are seek. Requests to reduce content are avoid. Examples: 'I'd like a funny story' seek. '让故事更美好' seek. 'Which layers?' explain. '不要谈天气' avoid. 'Don't say this word' avoid. 'Why this token?' explain. Classify the user's question.",
            {"question": req.question},
            stop,
            limit=5,
        )
        .strip()
        .lower()
        .rstrip(".")
    )
    return pick if pick in ("seek", "avoid") else "explain"


def choose_trial(model, question, prefix, goal, options, stop):
    """The model can select one letter from a bounded list. It never supplies indices or code."""
    menu = {}
    for i, option in enumerate(options):
        label = option.get("label") or {}
        unit = option["unit"]
        menu[chr(65 + i)] = [
            unit["kind"],
            unit["layer"],
            (label.get("writes") or label.get("fires") or "")[:48],
            [t[:12] for t in option.get("tokens", [])[:3]],
            round(option["estimate"], 3),
        ]
    letter = choose(
        model,
        "Pick one unit to test first for the user's question. Each entry lists type, layer, a rough automatic label, R-lens tokens and estimated benefit. Favor a strong estimate with matching words. Return a single letter from the menu. No other text.",
        {"question": question[:140], "prefix": prefix[-90:], "goal": goal, "menu": menu},
        list(menu),
        stop,
    )
    return ord(letter) - 65 if letter else None


def operationalize(model, req, run, stop):
    if req.targets:
        return req.targets, "manual"
    names = quoted(req.question)
    if names:
        return [names[-1].strip()], "quoted"
    if not req.question.strip():
        raise ValueError("Describe your goal or enter a target word.")
    if req.mode in ("seek", "avoid") and re.fullmatch(
        r"[\u3400-\u9fff]{1,4}|[A-Za-z0-9_.+-]{1,48}", req.question.strip()
    ):
        return [req.question.strip()], "manual"
    if any(req.question.strip() == t.text.strip() for step in run.steps for t in step.top):
        return [req.question.strip()], "manual"
    lang = "Chinese" if ZH.search(model.tokens.visible(run.ids[:20]) or run.prompt.text) else "English"
    theme = complete(
        model,
        "Extract the requested literary mood or subject or word. Omit discussion of the model, steering, the instructions and the story itself. For avoidance give only the topic to be avoided. Example: 用户想让故事与登山相关，应调哪些神经元？ = mountaineering. How could we avoid red sports cars? = red sports cars. Return only a concise theme in "
        + lang
        + ".",
        {"goal": req.question},
        stop,
        limit=16,
    )
    answer = complete(
        model,
        "Give four distinct common concrete words that would occur in a text with this theme. Use "
        + lang
        + " words. Exclude any technical steering or writing instructions. Return only a comma-separated list. No other text.",
        {"theme": theme},
        stop,
        limit=36,
        until=lambda t: "\n" in t or t.count(",") >= 4,
    )
    pieces = re.split(r"[,，、;；|\n]", answer.splitlines()[0] if answer else "")
    terms = []
    for part in pieces:
        clean = part.strip(" \t.\"'“”‘’。[]*、")
        irrelevant = re.search(
            r"\b(?:steer\w*|neurons?|neurals?|LLM|Qwen|tokens?|prompt)\b|神经元|干预",
            clean,
            re.IGNORECASE,
        )
        if (
            clean
            and not irrelevant
            and len(clean) <= 32
            and len(clean.split()) <= 4
            and "<|" not in clean
            and clean not in terms
        ):
            terms.append(clean)
    if not terms:
        raise ValueError("I could not extract scorable words. Enter literal target words below.")
    return terms[:4], "assistant"


def locate(tokens, run, req, fallback=None):
    """Resolve quoted spans to original IDs. Preserve the selected occurrence when repeated."""
    run.prefix(req.step)
    groups = tokens.groups(run.ids)
    parts = [g["text"] for g in groups]
    text = "".join(parts)
    explicit = quoted(req.question)
    candidates = explicit[:1] or [
        p.strip()
        for p in parts
        if len(p.strip()) > 1
        and (
            p.strip() in req.question
            if ZH.search(p)
            else re.search(
                r"(?<!\w)" + re.escape(p.strip()) + r"(?!\w)", req.question, flags=re.IGNORECASE
            )
        )
        and p.strip()
        not in {
            "this",
            "that",
            "the",
            "of",
            "model",
            "word",
            "was",
            "and",
            "is",
            "it",
            "to",
            "in",
            "are",
            "on",
            "how",
            "why",
            "这个",
            "为什么",
            "这里",
            "模型",
            "哪个",
            "生成",
            "输出",
        }
    ]
    if not candidates:
        return req.step if fallback is None else fallback, False
    phrase = max(candidates, key=len)
    offsets = []
    for g in groups:
        offsets.extend([g["start"]] * len(g["text"]))
    matches = [
        offsets[m.start()]
        for m in re.finditer(re.escape(phrase), text, re.IGNORECASE)
        if m.start() < len(offsets)
    ]
    if not matches:
        if explicit:
            raise ValueError(
                "That quoted text is absent from this answer. Select a word or use Steer toward."
            )
        return req.step, False
    if req.step in matches:
        return req.step, len(matches) > 1
    return matches[0], len(matches) > 1


def narrate(model, language, question, view, best, atlas, goal, preview, metrics, stop):
    """Qwen chooses which verified evidence to cite. Only measured values fill factual slots."""
    zh = language == "zh"

    def local(en, cn):
        return cn if zh else en

    def word(x):
        if x == "</think>":
            return local("the end marker", "思考结束符")
        if x and x.strip("\n") == "":
            return local("one newline" if len(x) == 1 else f"{len(x)} newlines", f"{len(x)} 个换行")
        if x and x.strip(" ") == "":
            return local("one space" if len(x) == 1 else f"{len(x)} spaces", f"{len(x)} 个空格")
        clean = x.strip() or x.replace("\n", "↵").replace(" ", "␣").replace("\t", "⇥")
        return "“" + clean + "”"

    def amount(p):
        return f"{p * 100:.3g}%"

    def distinguish(p, q):
        for digits in range(3, 8):
            x, y = f"{p * 100:.{digits}g}%", f"{q * 100:.{digits}g}%"
            if x != y or p == q:
                return x, y
        return x, y

    a = word(view["a"]["text"])
    b = word(view["b"]["text"])
    rows = view["rows"]
    at = len(rows) - 1
    while at and rows[at - 1]["winner"] == view["a"]["id"]:
        at -= 1
    if at:
        prev = word(rows[at - 1]["leader"])
        layer_fact = local(
            f"The direct readout went from {prev} at L{at - 1} to {a} at L{at} and finished on {a}.",
            f"直接读出时，L{at - 1} 的首选是{prev}，L{at} 变成{a}，最终也是{a}。",
        )
    else:
        layer_fact = local(
            f"Every layer's direct readout ranked {a} first.", f"每一层的直接读出都把{a}排在首位。"
        )
    pa, pb = distinguish(view["a"]["probability"], view["b"]["probability"])
    chance = local(
        f"{a} scored {pa} against {pb} for {b}.",
        f"原先{a}的概率是 {pa}，{b}是 {pb}。",
    )
    if not best:
        return {
            "text": local(
                "None of the tests improved the requested odds. Try different target words or another step.",
                "已测的调整没有改善目标概率。可以换一组目标词，或回到另一个位置再试。",
            ),
            "basis": "no improvement",
            "selected": False,
        }
    winner = word(model.tokens.text(best.winner))
    after = next(t.probability for t in best.after if t.id == best.a)
    first = best.applied[0]
    u = first.unit
    name = f"L{u.layer} {'MLP' if u.kind == 'mlp' else 'OV'} {u.channel}"
    tested = local(
        f"Muting {name} moved {a} from {amount(view['a']['probability'])} to {amount(after)}. ",
        f"把 {name} 静音一步，{a}的概率从 {amount(view['a']['probability'])} 变到 {amount(after)}。",
    )
    outcome = local(
        f"The winner changed to {winner}." if best.flip else f"{a} stayed first.",
        f"首选变成{winner}。" if best.flip else f"{a}仍排第一。",
    )
    if goal:
        measure = next(m for e, m in metrics if e.edit_id == best.edit_id)
        old, new = distinguish(measure["before"]["mass"], measure["after"]["mass"])
        count = len(best.applied)
        tested = local(
            f"The best verified trial used {count} unit{'s' if count != 1 else ''}. The target set went from {old} to {new}. ",
            f"推荐的 {count} 个单元按实测强度一起调整，目标词首个 token 的合计概率从 {old} 变到 {new}。",
        )
        if goal.source == "repeat":
            old_n, new_n = preview["before_repeated"], preview["after_repeated"]
            tested = local(
                f"After changing {len(best.applied)} unit{'s' if len(best.applied) != 1 else ''}, {a} went from {old} to {new}. ",
                f"单步调整 {len(best.applied)} 个单元，{a}的概率从 {old} 变为 {new}。",
            )
            outcome += local(
                f" The replay window had {new_n} repeated tokens, compared with {old_n} before.",
                f"对比后续窗口，复读 token 数从 {old_n} 变成 {new_n}。",
            )
            if preview["after_pattern"]:
                outcome += local(" A repeat remains in the edited text.", "改后仍有复读。")
            if not preview["improved"]:
                outcome += local(" The repeat check did not pass.", "这次没有通过复读检查。")
        elif "old_timing" in preview:

            def length(t):
                return ("" if t["closed"] else "≥") + str(t["length"])

            before_time = length(preview["old_timing"])
            after_time = length(preview["new_timing"])
            tested = local(
                f"One edit changed the reasoning count from {before_time} to {after_time} tokens. "
                if best.flip
                else f"The count held at {before_time} thinking tokens. ",
                f"同一输入，干预前后思考段长度是 {before_time} 和 {after_time} 个 token。",
            )
            if preview["same_answer"]:
                outcome += local(
                    " Both completed answers match exactly after trimming.",
                    "两次答完，去掉首尾空白后答案完全相同。",
                )
            elif not preview["new_timing"]["eos"]:
                outcome += local(
                    " The edited run has no recorded end of answer.", "修改后的续写未记录到回答结束符。"
                )
            if not preview["improved"]:
                outcome += local(" The length goal was not verified.", "未证实达成长度目标。")
        elif preview and preview["improved"]:
            if goal.direction == "seek":
                target = word(preview["new_hits"][0])
                outcome += local(
                    f" The new continuation includes {target}.", f"新续写中出现了{target}。"
                )
            else:
                outcome += local(
                    " The matched text disappeared within the checked window.",
                    "在检查的续写范围里，原先匹配的文字消失了。",
                )
        else:
            outcome += local(
                " The text check did not improve.",
                "概率按目标移动，续写中的关键词命中情况没有改善。",
            )
    evidence = {"layer readout": layer_fact, "rival odds": chance}
    attribution = view.get("attribution")
    if attribution and re.search(r"layer|attention|mlp|形成|层|注意力", question, re.IGNORECASE):
        effect, layer, kind = max(
            (
                (s[k]["total"], s["layer"], k.upper())
                for s in attribution["rows"]
                for k in ["mlp", "ov"]
            ),
            key=lambda x: abs(x[0]),
        )
        evidence["direct attribution"] = local(
            f"L{layer} {kind} had the largest direct term in the lead of {a} over {b} ({effect:+.3f} logits). A direct term holds later writes fixed.",
            f"把{a}相对{b}的分差拆开看，L{layer} {kind} 的直接项绝对值最大（{effect:+.3f} logits）。这个分解固定了后续各层的写入。",
        )

    clue = None
    if atlas and first.baseline_value != 0:
        from .atlas import address

        ref = atlas.detail(**address(u, first.baseline_value))
        terms = [ref["tokens"][t].strip() for t in ref["evidence"]["ranks"].get("write_R", [])[:4]]
        terms = list(dict.fromkeys(t for t in terms if t and "\ufffd" not in t and len(t) <= 24))[:3]
        evidence_text = {
            t.strip().casefold()
            for t in [
                view["a"]["text"],
                view["b"]["text"],
                model.tokens.text(best.winner),
                *(goal.terms if goal else ()),
            ]
        }
        if not goal and ref["label"].get("writes_conf", 0) >= 0.7:
            evidence_text.update(re.findall(r"\w+", ref["label"].get("writes", "").casefold()))
        if any(
            len(t) >= (2 if ZH.search(t) else 3)
            and t.casefold() in evidence_text
            and any(ch.isalpha() for ch in t)
            for t in terms
        ):
            tokens = " · ".join(terms)
            evidence["R-lens"] = local(
                f"The signed R-lens for {name} highlights {tokens}.",
                f"{name} 当前方向的 R-lens 高排词有 {tokens}。",
            )
        clue = ref["label"].get("writes")
        if clue and ref["label"].get("writes_conf", 0) >= 0.6 and not goal:
            evidence["catalog"] = local(
                f"The automatic label for {name} suggests {clue}.",
                f"目录对 {name} 这个方向的自动标注是「{clue}」。",
            )
    if not goal:
        controls = [
            e
            for e, _ in metrics
            if e.edit_id != best.edit_id
            and not e.flip
            and e.applied[0].gain == 0
            and e.applied[0].unit != first.unit
        ]
        if controls:
            alt = min(controls, key=lambda e: abs(e.delta_margin)).applied[0].unit
            tag = f"L{alt.layer} {'MLP' if alt.kind == 'mlp' else 'OV'} {alt.channel}"
            evidence["control"] = local(
                f"Muting {tag} at the same step left {a} first.",
                f"同一步单独关闭 {tag}，首选仍然是{a}。",
            )
    menu = {chr(65 + i): [k, v] for i, (k, v) in enumerate(evidence.items())}
    picked = choose(
        model,
        "Which evidence best addresses the question, beyond the measured result? Prefer the layer readout for how a word emerges, R-lens for word meaning, controls for importance. Return one menu letter.",
        {"question": question[:150], "result": tested + outcome, "available": menu},
        list(menu),
        stop,
    )
    basis, quote = menu.get(picked, menu["A"])
    return {
        "text": (" " if not zh else "").join([quote, tested + outcome]),
        "basis": basis,
        "selected": picked is not None,
    }


def follow_up(model, question, target, tested, goal, stop):
    """Use measurements to plan one additional test. Only an allowlisted gain can change."""
    best, outcome = tested
    unit = best.applied[0]
    facts = {
        "question": question[:120],
        "objective": target,
        "gain": unit.gain,
        "winner_changed": best.flip,
        "margin_shift": round(best.delta_margin, 5),
        "probability_before": outcome["before"]["mass"] if goal else best.before[0].probability,
        "probability_after": outcome["after"]["mass"]
        if goal
        else next(t.probability for t in best.after if t.id == best.a),
    }
    letter = choose(
        model,
        "Choose a follow-up experiment for a single measured unit. A tests half of this change to see whether a smaller intervention suffices. B tests the opposite direction as a contrast. Prefer A for a flip and B for a stable winner. Return A or B only.",
        facts,
        ["A", "B"],
        stop,
    )
    if not letter:
        return None
    return (
        ((unit.gain + 1) / 2, "half change")
        if letter == "A"
        else (0.0 if unit.gain > 1 else 1.5, "reverse direction")
    )
