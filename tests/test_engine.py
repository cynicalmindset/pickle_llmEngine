import numpy as np
from math_op import linear, rms_norm, softmax, rope_tables, apply_rope
from math_op import attention
from generate import choose_token

# testing linear layer
x = np.array([[1, 2]], dtype=np.float32)
weight = np.array([[3, 4], [5, 6]], dtype=np.float32)
np.testing.assert_allclose(linear(x, weight), [[11, 17]])

# testing rms norm
x = np.array([3, 4], dtype=np.float32)
np.testing.assert_allclose(rms_norm(x, np.ones(2), 0), x / np.sqrt(12.5))

# checking softmax doesnt overflow on big numbers
np.testing.assert_allclose(softmax(np.array([1000, 1000])), [0.5, 0.5])

# rope at pos 0 shouldnt rotate anything
x = np.array([[[1, 2, 3, 4]]], dtype=np.float32)
cos, sin = rope_tables(np.array([0]), 4, 10000)
np.testing.assert_allclose(apply_rope(x, cos, sin), x)

# checking attention with gqa and causal mask
q = np.zeros((2, 2, 2), dtype=np.float32)
k = np.zeros((2, 1, 2), dtype=np.float32)
v = np.array([[[2, 4]], [[6, 8]]], dtype=np.float32)

got = attention(q, k, v, np.array([0, 1]))
expected = [[2, 4, 2, 4], [4, 6, 4, 6]]
np.testing.assert_allclose(got, expected)

print("Attention test passed.")

# greedy sampling should pick biggest logit
logits = np.array([1.0, 5.0, 0.0])
assert choose_token(logits) == 1

# top_k=1 should do same thing even with temp=1
assert choose_token(logits, temperature=1.0, top_k=1) == 1

print("All small tests passed.")