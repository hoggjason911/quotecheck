"""Marks the exams. Run: python -m quotecheck.evaluate runs/main

Every number in the README comes from this file's output in results/.
"""
import argparse
import collections
import json
from pathlib import Path

import torch

from .check import load
from .rules import numbers_match, overlap
from .threshold import find_line, highest_plausible_rate, interval
from .train import read, score


def by_kind(data, right) -> dict:
    tally = collections.defaultdict(list)
    for row, ok in zip(data, right):
        tally[row["kind"]].append(ok)
    return {k: [sum(v), len(v)] for k, v in sorted(tally.items(), key=lambda kv: -len(kv[1]))}


def marks(data: list[dict], accepted: list[bool]) -> dict:
    """Accuracy, with its margin, split into the two mistakes that matter."""
    right = [a == bool(d["proved"]) for a, d in zip(accepted, data)]
    true = [a for a, d in zip(accepted, data) if d["proved"]]
    false = [a for a, d in zip(accepted, data) if not d["proved"]]
    low, high = interval(sum(right), len(right))
    return {"cases": len(data), "accuracy": round(sum(right) / len(right), 4), "range95": [round(low, 3), round(high, 3)],
            "true_claims_accepted": [sum(true), len(true)], "false_claims_caught": [len(false) - sum(false), len(false)],
            "right_by_kind": by_kind(data, right)}


def one_false_each(data, scores) -> list[float]:
    """One false claim from each set of four: the two in a set are near copies, and the sums need separate cases."""
    return [scores[i + (1 if (i // 4) % 2 else 2)] for i in range(0, len(data) - 3, 4)]


def main(run: Path, exams: list[Path], out: Path) -> None:
    model, tok = load(run / "model.pt" if run.is_dir() else run)

    def run_model(data):
        return score(model, [tok.pair(d["claim"], d["quote"]) for d in data]).tolist()

    calibrate = read("data/calibrate.jsonl")
    false = one_false_each(calibrate, run_model(calibrate))
    lines = {limit: find_line(false, limit) for limit in (0.10, 0.05, 0.02)}
    result = {"lines": {str(k): v for k, v in lines.items()}, "calibration_false_claims": len(false), "exams": {}}
    for path in exams:
        data = read(path)
        scores = run_model(data)
        words = [overlap(d["claim"], d["quote"]) for d in data]
        best = max(sorted(set(words)), key=lambda t: sum((w >= t) == bool(d["proved"]) for w, d in zip(words, data)))
        numbers = [numbers_match(d["claim"], d["quote"]) for d in data]
        reads = [s > 0 for s in scores]
        report = {"numbers rule": marks(data, numbers), "word overlap (best line for this exam)": marks(data, [w >= best for w in words]),
                  "model": marks(data, reads), "numbers rule and model": marks(data, [a and b for a, b in zip(numbers, reads)])}
        for limit, line in lines.items():
            if line is not None:
                slips = [s > line for s, d in zip(scores, data) if not d["proved"]]
                kept = [s > line for s, d in zip(scores, data) if d["proved"]]
                report[f"promise of {limit:.0%}"] = {"false_accepted": [sum(slips), len(slips)], "rate": round(sum(slips) / len(slips), 4),
                                                     "could_be_up_to": round(highest_plausible_rate(sum(slips), len(slips)), 4), "true_accepted": [sum(kept), len(kept)]}
        report["wrong"] = [dict(row, score=round(s, 2)) for row, s in zip(data, scores) if (s > 0) != bool(row["proved"])][:200]
        result["exams"][path.stem] = report
        print(f"\n{path.stem}: {len(data)} claims")
        for name, m in report.items():
            if "accuracy" in m:
                print(f"  {name:40} {m['accuracy']:.1%}  true accepted {m['true_claims_accepted']}  false caught {m['false_claims_caught']}")
            elif name != "wrong":
                print(f"  {name:40} let through {m['false_accepted']} = {m['rate']:.1%}, kept {m['true_accepted']} true")
        print("  model by kind", report["model"]["right_by_kind"])
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("run", type=Path)
    ask.add_argument("--exams", type=Path, nargs="*", default=[Path("data/test.jsonl"), Path("data/handwritten.jsonl")])
    ask.add_argument("--out", type=Path, default=Path("results/main.json"))
    args = ask.parse_args()
    main(args.run, args.exams, args.out)
