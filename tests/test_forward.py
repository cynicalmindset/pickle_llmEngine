import numpy as np
from loader import loadModel
from model import create_cache, forward

config, weights = loadModel("models/qwen3")

cache = create_cache(config, capacity=8)

ids = np.array([1, 2], dtype=np.int64)

logits = forward(ids, config, weights, cache)

print("Logits shape:", logits.shape)
print("Cache length:", cache["length"])
print("Predicted token:", np.argmax(logits))