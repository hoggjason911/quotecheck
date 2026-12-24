"""Shrinks a trained model to a file small enough for GitHub. Run: python -m quotecheck.export runs/main"""
import sys
from pathlib import Path

import torch

from .check import shrink
from .tokenizer import ASSETS

if __name__ == "__main__":
    saved = torch.load(Path(sys.argv[1]) / "model.pt", weights_only=True)
    torch.save({"config": saved["config"], "weights": shrink(saved["weights"])}, ASSETS / "model-int8.pt")
    print(f"{(ASSETS / 'model-int8.pt').stat().st_size / 1e6:.0f} MB")
