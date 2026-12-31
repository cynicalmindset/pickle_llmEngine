import tempfile
import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from loader import loadModel
from model import forward, create_cache
from generate import generate

torch.manual_seed(1)

# small random qwen3 config so tests run fast
settings = Qwen3Config(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=24,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=4,
    max_position_embeddings=64,
    tie_word_embeddings=True,
    rope_theta=10000.0
)

reference = Qwen3ForCausalLM(settings).eval().to(torch.bfloat16)

with tempfile.TemporaryDirectory() as directory:
    # save bf16 weights and load through our loader
    reference.save_pretrained(directory)
    config, weights = loadModel(directory)
    reference = reference.float()

    ids = [1, 7, 3, 4, 2]

    # compare our logits against hf
    ours = forward(ids, config, weights, all_logits=True)

    with torch.inference_mode():
        expected = reference(torch.tensor([ids]), use_cache=False).logits[0]

    expected = expected.numpy()
    np.testing.assert_allclose(ours, expected, atol=1e-5, rtol=1e-4)
    print("HF numerical parity passed. Max error:", np.max(np.abs(ours - expected)))

    # check chunked prefill gives same output
    cache = create_cache(config, len(ids))
    first = forward(ids[:2], config, weights, cache, all_logits=True)
    second = forward(ids[2:], config, weights, cache, all_logits=True)
    chunked = np.concatenate([first, second])
    np.testing.assert_allclose(chunked, ours, atol=1e-5)
    print("Chunked prefill parity passed.")

    # check token by token decoding with cache
    cache = create_cache(config, len(ids))
    for i in range(len(ids)):
        row = forward([ids[i]], config, weights, cache)
        np.testing.assert_allclose(row, ours[i], atol=1e-5)
    print("Token-by-token cache parity passed.")

    # cached and uncached generation should match
    slow = generate(ids, config, weights, max_new=5, use_cache=False)
    fast = generate(ids, config, weights, max_new=5, use_cache=True, chunk_size=2)
    assert slow == fast, f"Generation mismatch: uncached={slow}, cached={fast}"
    print("Cached vs uncached generation passed.")

print("\nALL TINY REFERENCE TESTS PASSED.")
