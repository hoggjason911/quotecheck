"""Trains the verifier. Run: python -m quotecheck.train --base base.pt --out runs/main

Without --base the same network starts from random numbers, to show what pretraining is worth.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import Verifier, batch, pour
from .tokenizer import Tokenizer


def read(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def batches(rows: list[list[int]], size: int, rng: random.Random, group: int = 4) -> list[list[int]]:
    """Keep each set of four together, and put sets of similar length in one batch to waste less padding."""
    sets = [range(i, min(i + group, len(rows))) for i in range(0, len(rows), group)]
    rng.shuffle(sets)
    out, pool = [], size // group * 50
    for i in range(0, len(sets), pool):
        near = sorted(sets[i:i + pool], key=lambda s: max(len(rows[j]) for j in s))
        out += [[j for s in near[k:k + size // group] for j in s] for k in range(0, len(near), size // group)]
    rng.shuffle(out)
    return out


@torch.no_grad()
def score(model: Verifier, rows: list[list[int]], size: int = 64) -> torch.Tensor:
    """The raw score (log-odds) for each row, in the order given."""
    model.eval()
    order, out = sorted(range(len(rows)), key=lambda i: len(rows[i])), torch.empty(len(rows))
    for i in range(0, len(rows), size):
        pick = order[i:i + size]
        with torch.autocast("cpu", torch.bfloat16):
            out[pick] = model(batch([rows[j] for j in pick])).float()
    return out


def train(args) -> None:
    torch.manual_seed(args.seed)
    rng, tok = random.Random(args.seed), Tokenizer.load()
    data = []
    for item in args.data:  # "file.jsonl" or "file.jsonl:12", to repeat a small file 12 times
        path, _, times = item.partition(":")
        data += read(path) * int(times or 1)
    data = data[: args.limit or None]
    rows, labels = [tok.pair(d["claim"], d["quote"]) for d in data], torch.tensor([float(d["proved"]) for d in data])
    checks = {name: read(path) for name, path in (("calibrate", "data/calibrate.jsonl"), ("handwritten", "data/handwritten.jsonl")) if Path(path).exists()}
    model = Verifier(len(tok.vocab), layers=args.layers)
    if args.base:
        pour(model, torch.load(args.base, weights_only=True))
    slow = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    optimiser = torch.optim.AdamW([{"params": slow, "lr": args.lr}, {"params": model.head.parameters(), "lr": max(args.lr, 1e-4)}], weight_decay=0.01, fused=True)
    plan = [b for _ in range(args.epochs) for b in batches(rows, args.batch, rng)]
    # Warm up, then cool down: big early steps would wreck what pretraining learned.
    rate = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min((s + 1) / (0.06 * len(plan)), max(0.0, 1 - s / len(plan))))
    start, running, log = time.time(), 0.0, []
    for step, pick in enumerate(plan, 1):
        model.train()
        with torch.autocast("cpu", torch.bfloat16):
            out = model(batch([rows[j] for j in pick]))
        loss = F.binary_cross_entropy_with_logits(out.float(), labels[pick])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step(), rate.step(), optimiser.zero_grad()
        running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()
        if step % max(1, len(plan) // args.looks) == 0 or step == len(plan):
            entry = {"step": step, "of": len(plan), "loss": round(running, 4), "minutes": round((time.time() - start) / 60, 1)}
            for name, held in checks.items():
                held = held[:1000] if name == "calibrate" else held
                right = (score(model, [tok.pair(d["claim"], d["quote"]) for d in held]) > 0) == torch.tensor([bool(d["proved"]) for d in held])
                entry[name] = round(right.float().mean().item(), 4)
            log.append(entry)
            print(entry, flush=True)
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save({"config": model.config, "weights": model.state_dict()}, args.out / "model.pt")
    (args.out / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "log": log}, indent=1))


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("--data", nargs="+", default=["data/train.jsonl", "data/human.jsonl", "data/natural.jsonl:12"])
    ask.add_argument("--base", help="pretrained weights to start from")
    ask.add_argument("--out", type=Path, default=Path("runs/main"))
    for name, value in dict(layers=6, epochs=1, batch=32, seed=0, limit=0, looks=8).items():
        ask.add_argument(f"--{name}", type=int, default=value)
    ask.add_argument("--lr", type=float, default=3e-5)
    train(ask.parse_args())
