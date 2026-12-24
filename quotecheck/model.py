"""The transformer, written out in full.

The layout matches RoBERTa, so its published weights can be poured in. tests/test_model.py
checks that this file gives the same answers as the Hugging Face version of the same network.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .tokenizer import PAD


class Attention(nn.Module):
    """Every token asks a question (query), offers a label (key) and carries content (value).

    Each token's question is compared with every token's label. The scores become weights that
    add up to 1, and the token takes that weighted mix of everyone's content. Twelve of these
    run side by side ("heads"), so one can follow "which number?" while another follows "which year?".
    """

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.input = nn.Linear(width, 3 * width)  # query, key and value in one multiplication
        self.output = nn.Linear(width, width)

    def forward(self, x, mask):
        batch, length, width = x.shape
        q, k, v = (t.view(batch, length, self.heads, -1).transpose(1, 2) for t in self.input(x).chunk(3, dim=-1))
        scores = q @ k.transpose(-1, -2) / (width // self.heads) ** 0.5  # without the root, softmax saturates
        weights = scores.masked_fill(~mask[:, None, None, :], float("-inf")).softmax(dim=-1)
        weights = F.dropout(weights, self.dropout, self.training)
        return self.output((weights @ v).transpose(1, 2).reshape(batch, length, width))


class Layer(nn.Module):
    """Attention moves information between tokens. The feed-forward part then works on each alone."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.mha = Attention(width, heads, dropout)
        self.attn_output_layernorm = nn.LayerNorm(width, eps=1e-5)
        self.ffn = nn.ModuleDict({"intermediate": nn.Linear(width, 4 * width), "output": nn.Linear(4 * width, width)})
        self.ffn_output_layernorm = nn.LayerNorm(width, eps=1e-5)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        # "x + ..." is the residual path: each layer edits the running notes, it doesn't rewrite them.
        x = self.attn_output_layernorm(x + self.drop(self.mha(x, mask)))
        return self.ffn_output_layernorm(x + self.drop(self.ffn["output"](F.gelu(self.ffn["intermediate"](x)))))


class Verifier(nn.Module):
    """Reads "<s> claim </s></s> quote </s>" and gives one number: how sure it is the quote proves the claim."""

    def __init__(self, vocab: int, width: int = 768, heads: int = 12, layers: int = 6, positions: int = 514,
                 dropout: float = 0.1):
        super().__init__()
        self.config = dict(vocab=vocab, width=width, heads=heads, layers=layers, positions=positions)
        self.words = nn.Embedding(vocab, width, padding_idx=PAD)
        self.types = nn.Parameter(torch.zeros(1, width))
        self.places = nn.Embedding(positions, width, padding_idx=PAD)
        self.norm = nn.LayerNorm(width, eps=1e-5)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(Layer(width, heads, dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.apply(self._start)

    @staticmethod
    def _start(part):
        if isinstance(part, (nn.Linear, nn.Embedding)):
            nn.init.normal_(part.weight, std=0.02)
            if isinstance(part, nn.Linear):
                nn.init.zeros_(part.bias)

    def encode(self, tokens):
        mask = tokens != PAD
        places = (torch.arange(tokens.shape[1]) + PAD + 1).expand_as(tokens).masked_fill(~mask, PAD)
        x = self.drop(self.norm(self.words(tokens) + self.types + self.places(places)))
        for layer in self.layers:
            x = layer(x, mask)
        return x

    def forward(self, tokens):
        return self.head(self.encode(tokens)[:, 0]).squeeze(-1)  # read the verdict off the first token


def pour(model: Verifier, weights: dict) -> Verifier:
    """Load pretrained RoBERTa weights into the layers this model has."""
    e = "curated_encoder.embeddings.inner."
    own = {"words.weight": weights[e + "word_embeddings.weight"], "types": weights[e + "token_type_embeddings.weight"],
           "places.weight": weights[e + "position_embeddings.weight"], "norm.weight": weights[e + "layer_norm.weight"],
           "norm.bias": weights[e + "layer_norm.bias"]}
    for name, value in weights.items():
        if name.startswith("curated_encoder.layers.") and int(name.split(".")[2]) < len(model.layers):
            own[name.removeprefix("curated_encoder.")] = value
    missing, extra = model.load_state_dict(own, strict=False)
    assert not extra and all(m.startswith("head.") for m in missing), (missing, extra)
    return model


def batch(rows: list[list[int]]) -> torch.Tensor:
    longest = max(map(len, rows))
    return torch.tensor([row + [PAD] * (longest - len(row)) for row in rows])
