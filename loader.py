import json
from safetensors import safe_open

def loadModel(folder):
    with open(folder+"/config.json","r") as file:
        config = json.load(file) # reading the config informations

    weights = {} # here we will store the converted array kinda

    with safe_open(folder+"/model.safetensors",framework="pt",device="cpu") as file: #opwning the weifghts with safe_open porperly alternative of mmap
        for name in file.keys():
            if name == "llm_head.weight" and config["tie_word_embeddings"]: # Embedding and output head share weights.
                continue

            tensor = file.get_tensor(name)
            weights[name] = tensor.float().numpy()

    return config, weights

# that enough for information we need to procedd 



#for the sake for execution quickly


if __name__ == "__main__":
    config, weights = loadModel("models/qwen3")

    print("Layers:", config["num_hidden_layers"])
    print("Embedding:", weights["model.embed_tokens.weight"].shape)

    name = "model.layers.0.self_attn.q_proj.weight"
    print("Q matrix:", weights[name].shape)