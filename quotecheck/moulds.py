"""Finds real sentences that state a figure, and turns each into a mould.

"Net sales increased 5% to $10.5 billion in 2012 from $10.0 billion in 2011." becomes
"{metric} {verb} {pct} to {now} in {period} from {before} in {prior}." plus the facts that were in it.
Pour the same facts back and you get the original sentence. Pour changed facts in and you get a
sentence that reads just as naturally but says something else.

Sources, both open: FinQA (annual reports of S&P 500 companies, MIT licence) and TAT-QA (annual
reports from 2018 and 2019, CC BY 4.0).
"""
import json
import re
from pathlib import Path

UP = "increased rose grew climbed improved".split()
DOWN = "decreased fell declined dropped".split()
MONEY = r"(?:us)?\$ ?\d[\d,]*(?:\.\d+)?(?: (?:million|billion|thousand))?"
PCT = r"\d[\d,]*(?:\.\d+)? ?%"
MONTH = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
PERIOD = (rf"(?:the )?(?:(?:(?:fiscal )?years? ended |three months ended |six months ended |nine months ended |quarter ended )?{MONTH} \d\d?, (?:19|20)\d\d"
          r"|(?:first|second|third|fourth) quarter of (?:fiscal )?(?:19|20)\d\d|(?:fiscal |calendar )?(?:year )?(?:19|20)\d\d)")
_LEADS = re.compile(r"^(?:the company's|company's|the|our|its|total company|overall,|consolidated|as a result,|in addition,|also,) ")
_NOT_A_METRIC = re.compile(r"\b(?:increase|decrease|change|this|these|those|it|they|we|which|that|there|due|who|and the|if|when|because|"
                           r"compared|versus|was|were|is|are|offset|table|respectively)\b|[\d$%():;]")


def tidy(text: str) -> str:
    """FinQA splits text into tokens ("$ 5 , or 9% ( 9 % )"). Put it back together."""
    text = re.sub(r" ?\b201c ?", ' "', re.sub(r" ?\b201d\b", '"', re.sub(r"\ba0\b", " ", text.lower())))  # bits of lost punctuation
    text = " ".join(text.split())
    text = re.sub(r"(\d[\d,.]*) ?% \( ?\1 ?% ?\)", r"\1%", text)
    text = re.sub(r"\$ (?=\d)", "$", text)
    text = re.sub(r" ([,.;:)%])", r"\1", text)
    text = re.sub(r"\( ", "(", text)
    text = re.sub(r" ('s\b)", r"\1", text)
    return re.sub(r"\.{2,}$", ".", text.replace("- ", "-") if re.search(r"[a-z]- [a-z]", text) else text)


def broken(text: str) -> bool:
    """FinQA turned curly quotes, dashes and bullets into 2019, 2014 and 2022. Leave those sentences out."""
    return bool(re.search(r"\b2022\b|[a-z] 2019(?! (?:compared|and|from|to))|[a-z] 2014 [a-z]", text)
                and not re.search(r"\b(?:in|fiscal|of|to|and|for|from|,) 20(?:14|19)\b", text)) or "2022" in text


def _metric(text: str) -> str | None:
    text = text.strip(" ,")
    before = None
    while before != text:
        before, text = text, _LEADS.sub("", text)
    text = re.sub(r"^(.{5,}?) \1\b", r"\1", text)  # a heading run into its sentence: "service revenue service revenue rose"
    good = 1 <= len(text.split()) <= 9 and len(text) >= 5 and not _NOT_A_METRIC.search(text) and "," not in text
    return text if good and re.search(r"[a-z]", text) else None


def change_mould(text: str) -> dict | None:
    """'X increased 5% to A in 2012 from B in 2011' and its many variations."""
    start = re.match(rf"^(?P<metric>.+?) (?P<verb>{'|'.join(UP + DOWN)}) ", text)
    if not start or not (metric := _metric(start["metric"])):
        return None
    at = start.end("metric") - len(metric) if text[:start.end("metric")].endswith(metric) else None
    if at is None:
        return None
    spans = {"metric": (at, at + len(metric)), "verb": start.span("verb")}
    here, last = start.end(), None

    def take(pattern: str, name: str) -> bool:
        nonlocal here, last
        found = re.compile(pattern).match(text, here)
        if not found or name in spans:
            return False
        spans[name] = found.span("v")
        here, last = found.end(), name
        return True

    for _ in range(8):
        near = r"(?:approximately |about |nearly )?"
        moved = (take(rf"(?:by )?{near}(?P<v>{PCT})", "pct") if last is None else False) \
            or (take(rf"(?:by )?{near}(?P<v>{MONEY})", "amount") if last is None else False) \
            or (last == "pct" and take(rf",? ?(?:or|\() ?{near}(?P<v>{MONEY})\)?,?", "amount")) \
            or (last == "amount" and take(rf",? ?(?:or|\() ?{near}(?P<v>{PCT})\)?,?", "pct")) \
            or take(rf",? ?to {near}(?P<v>{MONEY})", "now") \
            or take(rf",? ?from {near}(?P<v>{MONEY})", "before") \
            or (last != "before" and take(rf",? ?(?:in|for|during|at) (?P<v>{PERIOD})", "period")) \
            or (last == "before" and take(rf",? ?(?:in|for|during|at) (?P<v>{PERIOD})", "prior")) \
            or take(rf",? ?(?:from|over|(?:as |when )?compared (?:to|with)|versus)(?: the)?(?: same period in)? (?P<v>{PERIOD})", "prior")
        if not moved:
            break
    if not {"pct", "amount", "now"} & set(spans) or not re.match(r"[\s,.;(]|$", text[here:here + 1]):
        return None
    return _finish(text, spans, "change", here)


def level_mould(text: str) -> dict | None:
    """'X was A in 2012 and B in 2011'."""
    found = re.match(rf"^(?P<metric>.+?) (?P<verb>was|were|totaled|amounted to|of) (?:approximately |about )?(?P<now>{MONEY}|{PCT}),? "
                     rf"(?:in|for|at|as of|during) (?P<period>{PERIOD}),? ?(?:compared (?:to|with)|versus|and) (?:approximately |about )?"
                     rf"(?P<before>{MONEY}|{PCT}),? (?:in|for|at|as of|during) (?P<prior>{PERIOD})(?=[\s,.;]|$)", text)
    if not found or not (metric := _metric(found["metric"])) or not found["metric"].strip(" ,").endswith(metric):
        return None
    spans = {k: found.span(k) for k in ("now", "period", "before", "prior")}
    spans["metric"] = (found.end("metric") - len(metric), found.end("metric"))
    return _finish(text, spans, "level", found.end())


def _finish(text: str, spans: dict, kind: str, end: int) -> dict:
    facts = {name: text[a:b] for name, (a, b) in spans.items()}
    if kind == "change":
        facts["up"] = facts.pop("verb") in UP
    mould, last = "", 0
    for name, (a, b) in sorted(spans.items(), key=lambda item: item[1]):
        mould += text[last:a].replace("{", "").replace("}", "") + "{" + name + "}"
        last = b
    tail = text[last:].replace("{", "").replace("}", "")
    return {"kind": kind, "mould": mould + tail, "facts": facts, "tail_from": len(mould)}


def sentences(folder: Path):
    """(source, document, sentence) for everything in the two datasets."""
    seen = set()
    for part in ("train", "dev", "test"):
        for page in json.loads((folder / f"FinQA/dataset/{part}.json").read_text(encoding="utf-8")):
            for raw in page["pre_text"] + page["post_text"]:
                text = tidy(raw)
                if text not in seen and not broken(text):
                    seen.add(text)
                    yield "finqa", page["filename"].split("/")[0], text
        file = {"train": "train", "dev": "dev", "test": "test_gold"}[part]
        for page in json.loads((folder / f"TAT-QA/dataset_raw/tatqa_dataset_{file}.json").read_text(encoding="utf-8")):
            for paragraph in page["paragraphs"]:
                for raw in re.split(r"(?<=[a-z\d%)][.;])\s+(?=[A-Z])", " ".join(paragraph["text"].split())):
                    text = raw.lower().replace("\u2019", "'")
                    if text not in seen:
                        seen.add(text)
                        yield "tatqa", page["table"]["uid"], text
