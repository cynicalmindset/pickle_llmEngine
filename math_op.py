import numpy as np 

#Our checkpoint stores Hugging Face weights in [output_features, input_features] format.
# But our input is [tokens, input_features].
# So we transpose the weight matrix before multiplication.


def linear(x, weight):
    return x @ weight.T

# now RMS norm which will bascially take a token representation and normalize its mag across hidden dimensions

def rms_norm(x, weight, eps):
    sqr = x*x
    mean = np.mean(sqr,axis=-1,keepdims=True)
    rms = np.sqrt(mean+eps)
    return (x/rms)*weight

def silu(x):
    return x / (1.0 + np.exp(-x)) #it basicially supress the numbers fo calculations dont happens with huge number, it never make any negate or positive number 0 in name of spressing

# now Softmax converts a vector of raw scores (logits) into probabilities that sum to 1.

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

# now this rope funcitions calcuates the rotation values fo