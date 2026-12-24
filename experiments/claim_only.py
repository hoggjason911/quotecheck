"""Can the claim alone give the answer away? Run: python experiments/claim_only.py  (needs scikit-learn)

A simple word-counting model sees only the claim, never the quote. If the data is fair it can't
beat a coin toss. Compare the sets of four with the usual way: a true claim and a broken copy.
"""
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from quotecheck.train import read  # noqa: E402


def claim_only(train, test) -> float:
    words = TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)
    model = LogisticRegression(max_iter=1000).fit(words.fit_transform(r["claim"] for r in train), [r["proved"] for r in train])
    return round(model.score(words.transform(r["claim"] for r in test), [r["proved"] for r in test]), 4)


def broken_copies_only(rows):
    """Keep quote A with claims A and B: the usual recipe."""
    return [rows[i + k] for i in range(0, len(rows), 4) for k in (0, 2)]


train, test = read("data/train.jsonl"), read("data/test.jsonl")
result = {"sets of four": claim_only(train, test), "true claims and broken copies": claim_only(broken_copies_only(train), broken_copies_only(test))}
Path("results/claim_only.json").write_text(json.dumps(result, indent=1))
print(result)
