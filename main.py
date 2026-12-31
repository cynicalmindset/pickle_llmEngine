from transformers import AutoTokenizer
from loader import loadModel
from generate import generate

MODEL = "models/qwen3"

config, weights = loadModel(MODEL)
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True) # using local files only

print("Inferno loaded successfully.")

prompt = input("Your prompt: ")

messages = [{"role": "user", "content": prompt}] # chat template expects messages list
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

ids = tokenizer.encode(prompt, add_special_tokens=False)

stop_ids = [tokenizer.eos_token_id]
stop_ids.append(tokenizer.convert_tokens_to_ids("<|endoftext|>")) # stop tokens for ending generation

result = generate(ids, config, weights, max_new=100, temperature=0.0, stop_ids=stop_ids)

print("Answer:", tokenizer.decode(result, skip_special_tokens=True))