import time
import numpy as np
from model import create_cache, forward
from math_op import softmax

def choose_token(logits, temperature=0.0, top_k=0,top_p=1.0):
    if temperature < 0 or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling settings")
    if temperature == 0:
        return int(np.argmax(logits)) #it bascially reutrn the index of highest one

    scores = logits/temperature
    ids = np.argsort(scores)[::-1]
    if top_k > 0:
        ids = np.argsort(logits)[-top_k:][::-1]
        logits = logits[ids]

    probabilities = softmax(scores[ids])

    if top_p < 1: # keep only tokens until cumulative prob hits top_p
        cumulative = np.cumsum(probabilities)
        count = np.searchsorted(cumulative, top_p) + 1
        ids = ids[:count]
        probabilities = probabilities[:count]
        probabilities = probabilities / np.sum(probabilities)

    return int(np.random.choice(ids, p=probabilities))

# main generation loop, supports kv cache and chunked prefill
def generate(ids, config, weights, max_new=16, use_cache=True, chunk_size=64, temperature=0.0, top_k=0, top_p=1.0, stop_ids=None):
    if len(ids) == 0 or max_new < 1 or chunk_size < 1:
        raise ValueError("Prompt, max_new and chunk_size must be positive")

    if stop_ids is None:
        stop_ids = []

    history = list(ids)
    output = []
    capacity = len(ids) + max_new

    if capacity > config["max_position_embeddings"]:
        raise ValueError("Requested output exceeds the model context")

    cache = None
    if use_cache:
        cache = create_cache(config, capacity)

    start_time = time.perf_counter()

    # prefill step, process prompt in chunks if cache is on
    if use_cache:
        for start in range(0, len(ids), chunk_size):
            chunk = ids[start:start + chunk_size]
            logits = forward(chunk, config, weights, cache)
    else:
        logits = forward(ids, config, weights)

    prefill_seconds = time.perf_counter() - start_time
    start_time = time.perf_counter()

    # decode tokens one by one
    for step in range(max_new):
        token = choose_token(logits, temperature, top_k, top_p)
        output.append(token)

        if token in stop_ids or step == max_new - 1:
            break

        if use_cache:
            logits = forward([token], config, weights, cache)
        else:
            history.append(token)
            logits = forward(history, config, weights)

    decode_seconds = time.perf_counter() - start_time

    print("Prefill:", round(prefill_seconds, 3), "seconds")
    print("Decode:", round(decode_seconds, 3), "seconds")

    steps = len(output) - 1
    if steps > 0 and decode_seconds > 0:
        print("Decode steps/s:", round(steps / decode_seconds, 2))

    return output
