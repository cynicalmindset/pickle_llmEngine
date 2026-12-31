import numpy as np
from loader import loadModel
from math_op import linear

config, weights = loadModel("models/qwen3")

# Take the embedding of token ID 100.
x = weights["model.embed_tokens.weight"][100:101]

# Get the first layer's Q projection weights.
wq = weights["model.layers.0.self_attn.q_proj.weight"]

q = linear(x, wq)

print("Input:", x.shape)
print("Q weights:", wq.shape)
print("Q output:", q.shape)
print("First 5 values:", q[0, :5])