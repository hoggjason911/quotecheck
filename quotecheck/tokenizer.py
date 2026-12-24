"""Turns text into the numbers a transformer reads.

This is byte-level byte-pair encoding (BPE), the scheme GPT-2 and RoBERTa use, written out
rather than imported. Text becomes bytes, and then the most common neighbouring pairs are
glued together, in an order learned from a large body of text, until no known pair is left.
"13.2" ends up as "13", "." and "2", which matters later: the model never sees a number as a
number, only as pieces of text.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
BOS, PAD, EOS = 0, 1, 2  # <s>, <pad>, </s>

# Words with their leading space, runs of digits, runs of punctuation. Same split as GPT-2,
# for text that has already been put into lower case.
_SPLIT = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


def _byte_symbols() -> dict[int, str]:
    """BPE files store each byte as a visible character, so a space is written as a G with a dot."""
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    hidden = [b for b in range(256) if b not in visible]
    return {b: chr(b) for b in visible} | {b: chr(256 + i) for i, b in enumerate(hidden)}


class Tokenizer:
    def __init__(self, vocab: dict[str, int], merges: list[list[str]]):
        self.vocab = vocab
        self.rank = {tuple(pair): i for i, pair in enumerate(merges)}
        self.symbols = _byte_symbols()
        self.word = lru_cache(maxsize=100_000)(self._word)

    @classmethod
    def load(cls, path: Path = ASSETS / "tokenizer.json") -> "Tokenizer":
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(saved["vocab"], saved["merges"])

    def _word(self, word: str) -> tuple[int, ...]:
        parts = [self.symbols[b] for b in word.encode("utf-8")]
        while len(parts) > 1:
            pairs = list(zip(parts, parts[1:]))
            best = min(pairs, key=lambda pair: self.rank.get(pair, float("inf")))
            if best not in self.rank:
                break
            joined, i = [], 0
            while i < len(parts):
                if i + 1 < len(parts) and (parts[i], parts[i + 1]) == best:
                    joined.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    joined.append(parts[i])
                    i += 1
            parts = joined
        return tuple(self.vocab[p] for p in parts)

    def encode(self, text: str) -> list[int]:
        return [i for word in _SPLIT.findall(text) for i in self.word(word)]

    def pair(self, claim: str, quote: str, longest: int = 160) -> list[int]:
        """<s> claim </s></s> quote </s>, the way RoBERTa was taught to see two texts."""
        first, second = self.encode(clean(claim)), self.encode(clean(quote))
        room = longest - 4 - len(first)
        return [BOS, *first, EOS, EOS, *second[:max(room, 0)], EOS]


_SAME = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-",
                       "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " "})


def clean(text: str) -> str:
    """Lower case, plain quotes and dashes, single spaces. Capitals carry little here."""
    text = " ".join(text.translate(_SAME).split()).lower()
    text = re.sub(r"\bper cent\b|\bpercent\b", "%", text)
    text = re.sub(r"(\d) (%|bn\b|m\b)", r"\1\2", text)
    text = re.sub(r"(\d)bn\b", r"\1 billion", text)
    return re.sub(r"(\d)(?:m|mn)\b", r"\1 million", text)
