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
    sigmoid = np.empty_like(x)

    positive = x >= 0
    negative = ~positive

    sigmoid[positive] = 1 / (1 + np.exp(-x[positive]))

    exp_x = np.exp(x[negative])
    sigmoid[negative] = exp_x / (1 + exp_x)

    return x * sigmoid 
#it basicially supress the numbers fo calculations dont happens with huge number, it never make any negate or positive number 0 in name of spressing

# now Softmax converts a vector of raw scores (logits) into probabilities that sum to 1.

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

# now this rope funcitions calcuates the rotation values for roatation then these values will be used in appy rope

def rope_tables(positions,head_dim,theta):
    num = np.arange(0,head_dim,2,dtype=np.float32)
    freq = theta**(-num/head_dim)
    angles = positions[:,None].astype(np.float32)*freq[None,:]
    angles = np.concatenate([angles, angles], axis=-1)
    return np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]

def apply_rope(x,cos,sin):
    half = x.shape[-1]//2
    first = x[:,:,:half] # we bacially splitting it into 2 parts tthen roratiing and onccatating 
    second = x[:,:,half:]
    rotated = np.concatenate([-second, first], axis=-1)
    return x * cos + rotated * sin

#now the most important shit of mathps Attention basically 
# 
def attention(q, k, v, positions):
    tokens, heads, head_dim = q.shape # q: [T, 16, 128]
    total_tokens, kv_heads, _ = k.shape # k: [S, 8, 128]
    group_size = heads // kv_heads # cuase the model we are using only have half kv 8
    result = np.zeros(q.shape, dtype=np.float32) # creating the res aray of size q.shape filled zero
    key_positions = np.arange(total_tokens)
    future = key_positions[None, :] > positions[:, None]

    # now connecting a to kv heads
    for head in range(heads):
        kv_head = head // group_size

        query = q[:,head,:]
        keys = k[:,kv_head,:]
        values = v[:,kv_head,:] #kinf of conencting lieke 2kv with one q

        #scores calc for each with proab then retuening the metadata
        scores = query @ keys.T
        scores = scores/np.sqrt(np.float32(head_dim))
        scores[future]=-np.inf
        probabilites=softmax(scores)
        result[:, head, :] = probabilites @ values

    return result.reshape(tokens, heads * head_dim)
        
    