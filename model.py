# now here we will bascially have the store hte past thing , that kv cache stupidity
import numpy as np
from math_op import linear, rms_norm, silu, softmax, apply_rope, attention, rope_tables

def create_cache(config, capacity):

    shape = (
        config["num_hidden_layers"],
        capacity,
        config["num_key_value_heads"],
        config["head_dim"]
    )

    cache = {
        "keys": np.zeros(shape, dtype=np.float32),
        "values": np.zeros(shape, dtype=np.float32),
        "length": 0
    }

    return cache

# model we are using has 28 layers and everyone has their own kv tensors we must need to keep them seprate

def update(self,layer_idx,new_k,new_v):
    if self.keys[layer_idx] is None:
        self.keys[layer_idx] = new_k
        self.values[layer_idx] = new_v
    else:
        self.keys[layer_idx] = np.concatenate([self.keys[layer_idx],new_k],axis = 0) #simpy we are appednfgin the values here if already exisit else registring new one
        self.values[layer_idx] = np.concatenate([self.keys[layer_idx],new_v],axis = 0)

    return self.keys[layer_idx], self.values[layer_idx]

# now building the main transformer block 

def transformer_block(x, layer_idx, config, weights, positions, cos, sin, cache):
    prefix = f"model.layers.{layer_idx}." # for accesign layer specific weights

    residual = x #residual preserves the original input for the residual connection.
    x = rms_norm(x,weights[prefix+"input_layernorm.weight"],config["rms_norm_eps"])

    q = linear(x, weights[prefix + "self_attn.q_proj.weight"])
    k = linear(x, weights[prefix + "self_attn.k_proj.weight"])
    v = linear(x, weights[prefix + "self_attn.v_proj.weight"])

    tokens = x.shape[0]
    #reshaping into attention heads bascilly 
    q = q.reshape(tokens, config["num_attention_heads"], config["head_dim"])
    k = k.reshape(tokens, config["num_key_value_heads"], config["head_dim"])
    v = v.reshape(tokens, config["num_key_value_heads"], config["head_dim"])

    # Normalize Q and K independently, QK normalization controls their magnitudes before that comparison, helping keep attention scores well-behaved.
    q = rms_norm(q, weights[prefix + "self_attn.q_norm.weight"], config["rms_norm_eps"])
    k = rms_norm(k, weights[prefix + "self_attn.k_norm.weight"], config["rms_norm_eps"])

    # applyin the positon informations 
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    #now finally storing the KV cachec
    # 
    if cache is not None:
        start = cache["length"]
        end = start + tokens
        cache["keys"][layer_idx, start:end] = k
        cache["values"][layer_idx, start:end] = v
        k = cache["keys"][layer_idx, :end] # raeding all the prev cached + new added ones
        v = cache["values"][layer_idx, :end]

    attn_output = attention(q, k, v, positions)
    attn_output = linear(attn_output, weights[prefix + "self_attn.o_proj.weight"])
    x = residual + attn_output # first residual 

    residual = x
    x = rms_norm(x,weights[prefix + "post_attention_layernorm.weight"],config["rms_norm_eps"])
    gate = linear(
        x,
        weights[prefix + "mlp.gate_proj.weight"]
    )
    
    up = linear(
        x,
        weights[prefix + "mlp.up_proj.weight"]
    )
    hidden = silu(gate) * up
    mlp_output = linear(
        hidden,
        weights[prefix + "mlp.down_proj.weight"]
    )
    
    # Second residual connection
    x = residual + mlp_output
    
    return x
        

# now forward pass bascaily creating the whole pipeline now 

def forward(input_ids, config, weights, cache=None, all_logits=False):
    x = weights["model.embed_tokens.weight"][input_ids] #conevrting id to embed
    tokens = len(input_ids)
    if cache is None:
        start = 0
    else:
        start = cache["length"]

    positions = np.arange(start,start+tokens)
    cos, sin = rope_tables(positions,config["head_dim"],config["rope_theta"])

    for layer_idx in range(config["num_hidden_layers"]):
        x = transformer_block(x,layer_idx,config,weights,positions,cos,sin,cache)

    if cache is not None:
        cache["length"] += tokens

    if not all_logits:
        x = x[-1:]

    x = rms_norm(x,weights["model.norm.weight"],config["rms_norm_eps"])

    if config["tie_word_embeddings"]:
        output_weight = weights["model.embed_tokens.weight"]
    else:
        output_weight = weights["lm_head.weight"]

    logits = linear(x, output_weight)

    if all_logits:
        return logits
    
    return logits[0]
        