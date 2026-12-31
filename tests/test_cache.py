from loader import loadModel
from model import create_cache

config, _ = loadModel("models/qwen3")

cache = create_cache(config, capacity=10)

print("Keys:", cache["keys"].shape)
print("Values:", cache["values"].shape)
print("Length:", cache["length"])