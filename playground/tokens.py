"""Token ID to display mappings. UI text is never used to recover model history."""

import codecs
from dataclasses import asdict
from functools import lru_cache

from .domain import MAX_INPUT, Mode, Prompt


def byte_decoder() -> dict[str, int]:
    # Inverse of the reversible ByteLevel alphabet used by this Qwen tokenizer.
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extra = [n for n in range(256) if n not in plain]
    return {**{chr(n): n for n in plain}, **{chr(256 + i): n for i, n in enumerate(extra)}}


BYTE = byte_decoder()


class Tokens:
    def __init__(self, tokenizer, config_eos: int | list[int]):
        self.tokenizer = tokenizer
        self.special = set(tokenizer.all_special_ids)
        self.stops = set(config_eos if isinstance(config_eos, list) else [config_eos])
        self.stops.add(tokenizer.eos_token_id)
        self.stops.discard(None)
        self.special.update(self.stops)
        self.added = set(tokenizer.get_added_vocab().values())
        # Cache vocabulary fragments on this adapter only. Replacing a model
        # should also free its tokenizer and never keep an old model alive.
        self.piece = lru_cache(maxsize=16384)(self.piece)
        self.raw = lru_cache(maxsize=16384)(self.raw)

    def prompt(self, text: str, mode: Mode) -> Prompt:
        if not text or not text.strip():
            raise ValueError("Enter a prompt with visible text.")
        if len(text) > 8192:
            raise ValueError("Prompt exceeds 8,192 characters. Please shorten it.")
        tok = self.tokenizer
        if mode == "raw":
            rendered, left, right = text, 0, len(text)
        elif mode in ("chat", "think"):
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=mode == "think",
            )
            start = "<|im_start|>user\n"
            tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            if mode == "chat":
                tail += "\n</think>\n\n"
            elif tok.encode("</think>", add_special_tokens=False) != [248069]:
                raise RuntimeError("The reasoning boundary ID differs from the pinned tokenizer.")
            # The native template trims user content. Report the exact rendered input.
            if rendered != start + text.strip() + tail:
                raise RuntimeError(
                    "Unexpected chat template. Check the pinned tokenizer and thinking mode."
                )
            left, right = len(start), len(rendered) - len(tail)
        else:
            raise ValueError("Choose chat, thinking or raw completion.")
        encoding = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids = tuple(encoding.input_ids)
        if not ids or len(ids) > MAX_INPUT:
            raise ValueError(
                f"Input uses {len(ids)} tokens including framing. The demo limit is {MAX_INPUT}."
            )
        shown = [i for i, (a, b) in enumerate(encoding.offset_mapping) if a < right and b > left]
        if not shown:
            raise ValueError("This prompt has no displayable input tokens.")
        return Prompt(text, mode, rendered, ids, shown[0], shown[-1] + 1)

    def piece(self, token: int) -> str:
        return self.tokenizer.convert_ids_to_tokens(token) or f"<id {token}>"

    def raw(self, token: int) -> bytes:
        piece = self.piece(token)
        if token in self.added or piece.startswith("<id "):
            return piece.encode()
        try:
            return bytes(BYTE[c] for c in piece)
        except KeyError:
            return self.tokenizer.decode([token], skip_special_tokens=False).encode()

    def text(self, token: int) -> str:
        return self.raw(token).decode(errors="replace")

    def groups(self, ids, start=0, end=None, hide_special=True, final=True) -> list[dict]:
        """Keep fragments that share an incomplete UTF-8 character together."""
        out, buf = [], bytearray()
        first = start
        for i in range(start, len(ids) if end is None else end):
            token = ids[i]
            if not buf:
                first = i
            if hide_special and token in self.special:
                continue
            buf.extend(self.raw(token))
            decoded, used = codecs.utf_8_decode(bytes(buf), "replace", False)
            if used == len(buf):
                out.append({"start": first, "end": i + 1, "text": decoded})
                buf.clear()
        if buf:
            decoded = codecs.utf_8_decode(bytes(buf), "replace", final)[0]
            if decoded:
                out.append({"start": first, "end": i + 1, "text": decoded, "incomplete": True})
        return out

    def visible(self, ids) -> str:
        return "".join(g["text"] for g in self.groups(ids))

    def prompt_view(self, p: Prompt) -> dict:
        return {
            **asdict(p),
            "groups": self.groups(p.ids, p.start, p.end, hide_special=False),
            "pieces": [self.piece(i) for i in p.ids],
        }
