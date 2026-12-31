import numpy as np
from loader import loadModel
from math_op import rms_norm

config, weights = loadModel("models/qwen3")

x = weights["model.embed_tokens.weight"][100:101]
weight = weights["model.layers.0.input_layernorm.weight"]

output = rms_norm(x, weight, config["rms_norm_eps"])

print("Input:", x.shape)
print("Norm weight:", weight.shape)
print("Output:", output.shape)
print("First 5 values:", output[0, :5])