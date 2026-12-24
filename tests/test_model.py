"""Is the transformer written here really RoBERTa? Compare it with Hugging Face's version."""
import pytest
import torch

from quotecheck.model import Verifier, batch
from quotecheck.tokenizer import PAD


def test_same_answers_as_hugging_face():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    ours = Verifier(vocab=200, width=48, heads=4, layers=3, positions=66).eval()
    theirs = transformers.RobertaModel(transformers.RobertaConfig(
        vocab_size=200, hidden_size=48, num_attention_heads=4, num_hidden_layers=3, intermediate_size=192,
        max_position_embeddings=66, type_vocab_size=1, layer_norm_eps=1e-5, pad_token_id=PAD), add_pooling_layer=False).eval()
    copy = {"embeddings.word_embeddings.weight": ours.words.weight, "embeddings.token_type_embeddings.weight": ours.types,
            "embeddings.position_embeddings.weight": ours.places.weight, "embeddings.LayerNorm.weight": ours.norm.weight,
            "embeddings.LayerNorm.bias": ours.norm.bias}
    for i, layer in enumerate(ours.layers):
        at = f"encoder.layer.{i}."
        for kind in ("weight", "bias"):
            q, k, v = getattr(layer.mha.input, kind).chunk(3)
            copy |= {f"{at}attention.self.query.{kind}": q, f"{at}attention.self.key.{kind}": k, f"{at}attention.self.value.{kind}": v,
                     f"{at}attention.output.dense.{kind}": getattr(layer.mha.output, kind),
                     f"{at}attention.output.LayerNorm.{kind}": getattr(layer.attn_output_layernorm, kind),
                     f"{at}intermediate.dense.{kind}": getattr(layer.ffn["intermediate"], kind),
                     f"{at}output.dense.{kind}": getattr(layer.ffn["output"], kind),
                     f"{at}output.LayerNorm.{kind}": getattr(layer.ffn_output_layernorm, kind)}
    missing, extra = theirs.load_state_dict({k: v.detach() for k, v in copy.items()}, strict=False)
    assert not extra and not [m for m in missing if "position_ids" not in m]
    tokens = batch([[0, 5, 9, 2, 2, 17, 30, 2], [0, 44, 2, 2, 8, 2]])
    with torch.no_grad():
        a, b = ours.encode(tokens), theirs(tokens, attention_mask=(tokens != PAD).long()).last_hidden_state
    real = tokens != PAD
    assert torch.allclose(a[real], b[real], atol=1e-5)


def test_padding_changes_nothing():
    torch.manual_seed(1)
    model = Verifier(vocab=50, width=32, heads=4, layers=2, positions=40).eval()
    short = [0, 5, 6, 2, 2, 7, 2]
    with torch.no_grad():
        alone, padded = model(batch([short])), model(batch([short, short + [9, 9, 9, 2]]))[:1]
    assert torch.allclose(alone, padded, atol=1e-5)
