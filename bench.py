import time
import numpy as np
from transformers import AutoTokenizer
from loader import loadModel
from model import forward
from generate import generate

MODEL = "models/qwen3"
MAX_NEW = 8

config, weights = loadModel(MODEL)
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

ids = tokenizer.encode("The capital of France is", add_special_tokens=False)

# quick warmup run before timing
print("Warming up...")
forward(ids[:1], config, weights)

print("\nWITHOUT KV CACHE")
slow = generate(ids, config, weights, max_new=MAX_NEW, use_cache=False)

print("\nWITH KV CACHE")
fast = generate(ids, config, weights, max_new=MAX_NEW, use_cache=True)

assert slow == fast, "Generated tokens do not match!" # both modes should give exact same tokens

print("\nBoth modes generated identical tokens.")
print("Generated:", tokenizer.decode(fast))