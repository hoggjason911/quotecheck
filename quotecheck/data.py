"""Builds the training and test pairs. Run: python -m quotecheck.data --sources <folder with FinQA and TAT-QA>

The rule that keeps the model honest: examples come in sets of four.

    quote A, claim A   proved          quote A, claim B   not proved
    quote B, claim B   proved          quote B, claim A   not proved

B is A with one thing changed. Every claim shows up once with each answer, and so does every
quote, so reading only one side is worth exactly nothing. The model has to compare the two.
"""
import argparse
import hashlib
import json
import random
import re
from dataclasses import replace
from pathlib import Path

from .facts import CLAIMS, FORECASTS, QUOTE_FORECASTS, QUOTES, SLOTS, Fact, alias, edits, invent, say, shows_direction, slots_in
from .moulds import PERIOD, change_mould, level_mould, sentences

HERE = Path(__file__).resolve().parent.parent
HELD_OUT_CLAIMS = set(CLAIMS[3::7])  # ways of putting a claim that training never sees


def part_of(document: str) -> str:
    """Whole companies or documents go to one part, so no sentence style leaks across."""
    n = int(hashlib.sha256(document.encode()).hexdigest(), 16) % 100
    return "test" if n < 15 else "calibrate" if n < 28 else "train"


class Maker:
    def __init__(self, moulds: list[dict], plain: list[str], rng: random.Random, claims: list[str]):
        self.rng, self.plain, self.claims = rng, plain, claims
        self.moulds = moulds
        self.metrics = sorted({m["facts"]["metric"] for m in moulds})

    # ---------------------------------------------------- one fact, said as a quote
    def quote(self, fact: Fact, need: set[str]) -> str | None:
        rng = self.rng
        if fact.forecast:
            choices = [t for t in QUOTE_FORECASTS if need <= slots_in(t) and fact.has(slots_in(t))]
        elif rng.random() < 0.3:
            choices = [t for t in QUOTES if need <= slots_in(t) and fact.has(slots_in(t)) and (fact.up is not None or not shows_direction(t))]
        else:
            choices = []
            for m in self.moulds:
                if need <= m["slots"] and fact.has(m["slots"]) and (fact.up is not None or m["kind"] == "level"):
                    choices.append(m["mould"] if rng.random() < 0.7 else m["mould"][:m["tail_from"]].rstrip(" ,;(") + ".")
        return say(fact, rng.choice(choices), rng) if choices else None

    def around(self, text: str) -> str:
        """Real quotes come with neighbours. Sometimes add an unrelated sentence before or after."""
        spare = self.rng.choice(self.plain) if self.rng.random() < 0.35 else ""
        return f"{spare} {text}".strip() if self.rng.random() < 0.5 else f"{text} {spare}".strip()

    def lead(self) -> str:
        return self.rng.choice([""] * 8 + ["the company said ", "it said ", "the group reported that ", "management said ", "according to the report, "])

    # ---------------------------------------------------- four examples from one fact and one change
    def four(self, own: dict | None) -> list[dict]:
        rng = self.rng
        if own and rng.random() < 0.5:
            fact = Fact(**{k: v for k, v in own["facts"].items()})
        else:
            fact = invent(rng.choice(self.metrics), rng)
            if rng.random() < 0.15:
                fact = replace(fact, forecast=True)
        options = [t for t in (FORECASTS if fact.forecast else self.claims)
                   if fact.has(slots_in(t)) and (fact.up is not None or not shows_direction(t))]
        if not options:
            return []
        sizes = [t for t in options if slots_in(t) <= {"amount", "period"} and "amount" in slots_in(t)]
        template = rng.choice(sizes if sizes and rng.random() < 0.15 else options)
        shown, direction = slots_in(template), shows_direction(template)
        wrong = edits(fact, shown, direction, self.metrics, rng)
        kind = rng.choice([k for k in wrong for _ in range({"direction": 5, "metric": 5, "period": 4, "role": 4, "size": 9, "scale": 2, "number": 2, "forecast": 1}[k])])
        other = wrong[kind]
        need = shown | ({"period", "prior"} if kind == "period" and fact.prior else set()) | ({"amount", "now"} if kind == "role" and direction else set())
        templates = [template, template]
        if kind == "forecast":
            swap = [t for t in (self.claims if fact.forecast else FORECASTS) if slots_in(t) == shown
                    and (fact.up is not None or not shows_direction(t))]
            if not swap:
                return []
            templates[1] = rng.choice(swap)
        if kind == "size":
            templates[1] = rng.choice([t for t in self.claims if not shows_direction(t) and slots_in(t) == {"now"} | (shown & {"period"})])
        quotes = [self.quote(fact, need), self.quote(other, need if kind != "size" else slots_in(templates[1]))]
        if None in quotes:
            return []
        if not fact.forecast and kind != "forecast" and kind != "size" and rng.random() < 0.45:
            quotes = self._with_second_line(quotes, fact, other, need, kind)
        lead = self.lead()
        renamed = rng.random() < 0.4  # sometimes call the metric by another name, on both sides alike
        named = [replace(f, metric=alias(f.metric, rng)) if renamed else f for f in (fact, other)]
        claims = [lead + say(f, t, rng) for f, t in zip(named, templates)]
        if claims[0] == claims[1]:
            return []
        quotes = [self.around(q) for q in quotes]
        return [{"claim": claims[c], "quote": quotes[q], "proved": int(c == q), "kind": kind} for c in (0, 1) for q in (0, 1)]

    def _with_second_line(self, quotes, fact, other, need, kind):
        """Add a second line of the accounts. For a metric error, give that line the figures the claim mixes up."""
        rng = self.rng
        second = invent(other.metric if kind == "metric" else rng.choice(self.metrics), rng)
        extra = [self.quote(second, set()), self.quote(replace(second, metric=fact.metric) if kind == "metric" else second, set())]
        if None in extra:
            return quotes
        first = rng.random() < 0.5
        return [f"{e} {q}" if first else f"{q} {e}" for q, e in zip(quotes, extra)]


# ------------------------------------------------------------ sentences that don't fit a mould
OPPOSITES = [("increase", "decrease"), ("increases", "decreases"), ("increased", "decreased"), ("higher", "lower"), ("rose", "fell"),
             ("gain", "loss"), ("gains", "losses"), ("favorable", "unfavorable"), ("above", "below"), ("more than", "less than"),
             ("improved", "worsened"), ("acquired", "sold"), ("short-term", "long-term"), ("inflows", "outflows"), ("assets", "liabilities"),
             ("receivable", "payable"), ("will", "will not"), ("is", "is not"), ("are", "are not"), ("was", "was not"), ("expect", "do not expect"),
             ("maximum", "minimum"), ("buy", "sell"), ("before", "after"), ("strong", "weak"), ("growth", "decline"), ("improvement", "deterioration"),
             ("positive", "negative"), ("paid", "received"), ("provided by", "used in"), ("fixed", "variable"), ("partially", "fully")]
SYNONYMS = [("increased", ["rose", "went up", "grew"]), ("decreased", ["fell", "went down", "declined"]), ("approximately", ["about", "around", "roughly"]),
            ("during", ["in"]), ("compared to", ["versus", "against", "compared with"]), ("compared with", ["versus", "against"]), ("higher", ["greater"]),
            ("we", ["the company"]), ("our", ["its", "the company's"]), ("primarily", ["mainly", "largely"]), ("purchase", ["buy"]), ("due to", ["because of"]),
            ("in addition,", [""]), ("totaled", ["came to", "were"]), ("additional", ["further", "extra"]), ("related to", ["for", "tied to"]), ("prior year", ["previous year"])]
TAIL = re.compile(r",? (?:primarily|mainly|largely|partially|partly|reflecting|driven by|due to|which|as a result|resulting|because|including|offset|and (?:is|are|was|were)) .*$")


def restate(text: str, rng: random.Random) -> str:
    """Put a sentence another way: drop the asides, swap some words, sometimes move the opening to the end."""
    text = re.sub(r"\([^)]*\) ?", "", text).rstrip(" .;")
    if rng.random() < 0.7 and len(short := TAIL.sub("", text)) > 35:
        text = short
    for word, ways in SYNONYMS:
        if rng.random() < 0.6:
            text = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", rng.choice(ways), text)
    if (opening := re.match(r"^((?:in|for|during|at|as of) [^,]{3,40}(?:, \d{4})?), (.{25,})$", text)) and rng.random() < 0.6:
        text = f"{opening[2]} {opening[1]}"
    return " ".join(text.split())


def flip(text: str, word: str, other: str) -> str:
    return re.sub(rf"(?<!\w){re.escape(word)}(?!\w)(?! not)", other, text, count=1)


def four_from_sentence(text: str, rng: random.Random) -> list[dict]:
    seed, claim = rng.random(), restate(text, rng)
    ways = [("wording", a, b) for pair in OPPOSITES for a, b in (pair, pair[::-1]) if re.search(rf"(?<!\w){re.escape(a)}(?!\w)", claim)
            and len(re.findall(rf"(?<!\w){re.escape(a)}(?!\w)", text)) == 1 and not re.search(rf"(?<!\w){re.escape(b)}(?!\w)", text)]
    periods = list(dict.fromkeys(re.findall(PERIOD.replace("(?:the )?", "", 1), text)))
    if len(periods) == 2 and all(p in claim for p in periods):
        ways += [("period", *periods)] * 3
    if not ways:
        return []
    kind, a, b = rng.choice(ways)
    if kind == "period":
        def change(t):
            return t.replace(a, "\0").replace(b, a).replace("\0", b)
    else:
        def change(t):
            return flip(t, a, b)
    quotes, claims = [text, change(text)], [claim, change(claim)]
    if claims[0] == claims[1] or quotes[0] == quotes[1]:
        return []
    return [{"claim": claims[c], "quote": quotes[q], "proved": int(c == q), "kind": kind} for c in (0, 1) for q in (0, 1)]


def collect(folder: Path) -> dict[str, dict[str, list]]:
    parts = {p: {"moulds": [], "loose": [], "plain": []} for p in ("train", "calibrate", "test")}
    for source, document, text in sentences(folder):
        if not 30 < len(text) < 420:
            continue
        part, mould = parts[part_of(document)], change_mould(text) or level_mould(text)
        if mould and "respectively" not in text and not re.search(r"(?:19|20)\d\d", mould["mould"][:mould["tail_from"]]):
            part["moulds"].append(mould | {"source": source, "document": document, "slots": set(re.findall(r"\{(\w+)\}", mould["mould"])) & set(SLOTS)})
        elif re.search(r"\d", text) and len(text) > 60:
            part["loose"].append(text)
        elif 40 < len(text) < 160:
            part["plain"].append(text)
    return parts


def build(parts, part: str, size: int, seed: int, claims: list[str]) -> list[dict]:
    rng, here = random.Random(seed), parts[part]
    maker, rows = Maker(here["moulds"], here["plain"], rng, claims), []
    while len(rows) < size:
        if rng.random() < 0.72:
            rows += maker.four(rng.choice(here["moulds"]))
        else:
            rows += four_from_sentence(rng.choice(here["loose"]), rng)
    return rows


def save(rows: list[dict], path: Path):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("--sources", type=Path, required=True)
    ask.add_argument("--train", type=int, default=60_000)
    args = ask.parse_args()
    parts = collect(args.sources)
    seen = [c for c in CLAIMS if c not in HELD_OUT_CLAIMS]
    for name, size, claims, seed in (("train", args.train, seen, 1), ("calibrate", 4_000, CLAIMS, 2), ("test", 4_000, CLAIMS, 3)):
        rows = build(parts, name, size, seed, claims)
        save(rows, HERE / "data" / f"{name}.jsonl")
        print(name, len(rows), {k: len(v) for k, v in parts[name].items()})
