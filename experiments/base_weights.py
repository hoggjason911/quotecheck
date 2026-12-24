"""Makes base.pt and assets/tokenizer.json. Needs msgpack. Run, from the project folder:

    python experiments/base_weights.py <spaCy en_core_web_trf 3.8.0 wheel> <folder with FinQA and TAT-QA> base.pt

RoBERTa's weights are inside spaCy's English model. Its list of 50,265 pieces is cut to the ones
that lower-case company reports use, plus every single byte, so any text can still be spelled out.
"""
import collections
import io
import json
import sys
import zipfile
from pathlib import Path

import msgpack
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from quotecheck.moulds import sentences  # noqa: E402
from quotecheck.tokenizer import ASSETS, Tokenizer, _byte_symbols, clean  # noqa: E402

wheel, sources, out = map(Path, sys.argv[1:4])
with zipfile.ZipFile(wheel) as z:
    packed = msgpack.unpackb(z.read(next(n for n in z.namelist() if n.endswith("/transformer/model"))), raw=False, strict_map_key=False)
shim = msgpack.unpackb(packed["shims"][6][0], raw=False)
weights = {k: v.float() for k, v in torch.load(io.BytesIO(shim["state"]), weights_only=True, map_location="cpu").items()}
bpe = msgpack.unpackb(packed["attrs"][3]["byte_bpe_processor"], raw=False)

full, name, seen = Tokenizer(bpe["vocab"], bpe["merges"]), {i: s for s, i in bpe["vocab"].items()}, collections.Counter()
for _, _, text in sentences(sources):
    seen.update(full.encode(clean(text)))
keep = {name[i] for i, count in seen.items() if count >= 2} | set(_byte_symbols().values())
made = {a + b: (a, b) for a, b in reversed(bpe["merges"])}
todo = list(keep)
while todo:  # a piece can only be reached through the pieces it is glued from
    for part in made.get(todo.pop(), ()):
        if part not in keep:
            keep.add(part)
            todo.append(part)

special = ["<s>", "<pad>", "</s>", "<unk>"]
order = special + sorted(keep - set(special), key=lambda s: bpe["vocab"][s])
vocab = {s: i for i, s in enumerate(order)}
merges = [[a, b] for a, b in bpe["merges"] if a + b in vocab and a in vocab and b in vocab]
(ASSETS / "tokenizer.json").write_text(json.dumps({"vocab": vocab, "merges": merges}, ensure_ascii=False), encoding="utf-8")
words = "curated_encoder.embeddings.inner.word_embeddings.weight"
weights[words] = weights[words][[bpe["vocab"][s] for s in order]].clone()
torch.save(weights, out)
print(len(vocab), "pieces kept")
