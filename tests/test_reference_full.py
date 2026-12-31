import gc
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from loader import loadModel
from model import forward, create_cache

MODEL = "models/qwen3"

# tokenize the test prompt
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
ids = tokenizer.encode("The capital of France is", add_special_tokens=False)
print("Input tokens:", len(ids))

# run our engine first
config, weights = loadModel(MODEL)
ours = forward(ids, config, weights, all_logits=True)
print("Inferno logits:", ours.shape)

# check kv cache gives same logits token by token
cache = create_cache(config, len(ids))
for i in range(len(ids)):
    cached = forward([ids[i]], config, weights, cache)
    np.testing.assert_allclose(cached, ours[i], atol=0.002, rtol=0.001)

print("Cache parity passed.")

# free memory before loading hf model
del weights, cache
gc.collect()

# load hf reference model in fp32 to compare against
reference = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager", local_files_only=True).eval()

with torch.inference_mode():
    result = reference(input_ids=torch.tensor([ids]), use_cache=False)

expected = result.logits[0].float().numpy()

print("Max logit difference:", np.max(np.abs(ours - expected)))
print("Inferno next ID:", np.argmax(ours[-1]))
print("HF next ID:", np.argmax(expected[-1]))

np.testing.assert_allclose(ours, expected, atol=0.02, rtol=0.002)

print("\nFULL QWEN3 REFERENCE PARITY PASSED.")
