"""Check one claim against one quote.

    python -m quotecheck.check --claim "Net profit fell 5%" --quote "Net profit rose 5% to $10 million"
"""
import argparse
import re
from pathlib import Path

import torch

from .model import Verifier
from .rules import numbers_in
from .tokenizer import ASSETS, Tokenizer
from .train import score


def shrink(weights: dict) -> dict:
    """Store each row of a matrix as whole numbers from -127 to 127 and one scale. A quarter of the size."""
    out = {}
    for name, w in weights.items():
        if w.ndim == 2 and w.numel() > 10_000:
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
            out[name] = {"whole": (w / scale).round().to(torch.int8), "scale": scale}
        else:
            out[name] = w
    return out


def grow(weights: dict) -> dict:
    return {k: v["whole"].float() * v["scale"] if isinstance(v, dict) else v.float() for k, v in weights.items()}


def load(path: Path = ASSETS / "model-int8.pt") -> tuple[Verifier, Tokenizer]:
    saved = torch.load(path, weights_only=True, map_location="cpu")
    c = saved["config"]
    model = Verifier(c["vocab"], c["width"], c["heads"], c["layers"], c["positions"])
    model.load_state_dict(grow(saved["weights"]))
    return model.eval(), Tokenizer.load()


def why(model, tok, claim: str, quote: str) -> list[tuple[str, float]]:
    """Hide each word of the claim in turn. The words whose loss moves the score most are the ones it leaned on."""
    words = claim.split()
    tries = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    base, *rest = score(model, [tok.pair(c, quote) for c in [claim, *tries]]).tolist()
    return sorted(((w, s - base) for w, s in zip(words, rest)), key=lambda x: -abs(x[1]))


def main() -> None:
    ask = argparse.ArgumentParser(description="Does the quote prove the claim?")
    ask.add_argument("--claim", required=True)
    ask.add_argument("--quote", required=True)
    args = ask.parse_args()
    if missing := sorted(numbers_in(args.claim) - numbers_in(args.quote)):
        print(f"NOT PROVED. The quote doesn't contain: {', '.join(missing)}")
        return
    model, tok = load()
    s = score(model, [tok.pair(args.claim, args.quote)]).item()
    print(f"{'PROVED' if s > 0 else 'NOT PROVED'}  (score {s:+.1f}; above 0 leans to proved)")
    moved = [f"{re.sub(r'[.,;:]$', '', w)} ({d:+.1f})" for w, d in why(model, tok, args.claim, args.quote)[:3]]
    print("Words it leaned on, and how the score moves without them:", ", ".join(moved))


if __name__ == "__main__":
    main()
