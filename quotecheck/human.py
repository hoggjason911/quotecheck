"""Adds claims that people wrote. Run: python -m quotecheck.human --vitaminc vitaminc.zip --mnli mnli.zip

Generated claims teach the exact job but in a narrow voice. These two datasets bring a wide one:

* VitaminC: claims about Wikipedia sentences before and after an edit, so they also come in sets
  where one small change flips the answer (Schuster et al., 2021).
* MultiNLI: does one sentence follow from another, across ten kinds of writing (Williams et al., 2018).
"""
import argparse
import collections
import json
import random
import zipfile
from pathlib import Path

from .data import HERE, save


def rows_in(archive: Path) -> list[dict]:
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith("/train.jsonl") and "MACOSX" not in n)
        return [json.loads(line) for line in z.read(name).decode("utf-8").splitlines()]


def mend(text: str) -> str:
    """Undo the spaces these files put around punctuation."""
    for a, b in ((" ,", ","), (" .", "."), (" 's", "'s"), (" %", "%"), ("$ ", "$"), ("( ", "("), (" )", ")"), ("`` ", '"'), (" ''", '"'), (" n't", "n't")):
        text = text.replace(a, b)
    return text.strip()


def vitaminc(rows: list[dict], size: int, rng: random.Random) -> list[dict]:
    cases = collections.defaultdict(list)
    for r in rows:
        if len(r["evidence"]) < 420:
            cases[r["case_id"]].append({"claim": mend(r["claim"]).rstrip("."), "quote": mend(r["evidence"]), "proved": int(r["label"] == "SUPPORTS"), "kind": "vitaminc"})
    full = [c for c in cases.values() if len(c) == 4 and sum(r["proved"] for r in c) == 2]
    with_numbers = [c for c in full if any(ch.isdigit() for ch in c[0]["claim"])]
    rng.shuffle(full), rng.shuffle(with_numbers)
    picked = with_numbers[: size // 8] + [c for c in full if c[0]["claim"] not in {w[0]["claim"] for w in with_numbers[: size // 8]}][: size // 8]
    return [r for case in picked for r in case]


def mnli(rows: list[dict], size: int, rng: random.Random) -> list[dict]:
    """Half proved, half not, so the answer can't be guessed from how common it is."""
    good = [r for r in rows if len(r["evidence"]) < 350]
    rng.shuffle(good)
    out = []
    for want in (1, 0):
        out += [{"claim": r["claim"].strip().rstrip("."), "quote": r["evidence"].strip(), "proved": want, "kind": "mnli"}
                for r in good if (r["label"] == "SUPPORTS") == bool(want)][: size // 2]
    rng.shuffle(out)
    return out


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("--vitaminc", type=Path, required=True)
    ask.add_argument("--mnli", type=Path, required=True)
    ask.add_argument("--each", type=int, nargs=2, default=[48_000, 36_000])
    args, rng = ask.parse_args(), random.Random(4)
    made = vitaminc(rows_in(args.vitaminc), args.each[0], rng) + mnli(rows_in(args.mnli), args.each[1], rng)
    save(made, HERE / "data" / "human.jsonl")
    print(len(made), collections.Counter((r["kind"], r["proved"]) for r in made))
