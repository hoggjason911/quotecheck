"""The checker this project sets out to beat: matching words and numbers, with no reading.

`numbers_in` is the rule from my research agent (asx-research-agent, agent/checks.py): a claim
passes if every number in it also appears in the quote.
"""
import re

from .tokenizer import clean


def numbers_in(text: str) -> set[str]:
    """'$84.2 million, up 12%' gives {'84.2', '12'}. 1,200 and 1200 count as the same number."""
    found = set()
    for number in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        number = number.replace(",", "")
        if "." in number:
            number = number.rstrip("0").rstrip(".")
        number = number.lstrip("0")
        found.add("0" + number if number[:1] in ("", ".") else number)
    return found


def numbers_match(claim: str, quote: str) -> bool:
    return numbers_in(claim) <= numbers_in(quote)


def overlap(claim: str, quote: str) -> float:
    """Share of the claim's words that also appear in the quote."""
    ours, theirs = (re.findall(r"[a-z]+|\d[\d.,]*\d|\d", clean(t)) for t in (claim, quote))
    return sum(w in set(theirs) for w in ours) / max(len(ours), 1)
