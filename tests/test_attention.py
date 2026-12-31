import numpy as np
from math_op import attention

q = np.zeros((2, 2, 2), dtype=np.float32)

k = np.zeros((2, 1, 2), dtype=np.float32)

v = np.array([
    [[2, 4]],
    [[6, 8]]
], dtype=np.float32)

positions = np.array([0, 1])

output = attention(q, k, v, positions)

print(output)