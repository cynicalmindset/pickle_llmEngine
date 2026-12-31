here will be some hand written note 

using pytorch to convert model from BF16 to FP32 arrays ( all operations will be performed using numpy so this conversion is important )
we are not uign mmap here cause Safetensors already provides efficient file-reading mechanisms, including memory-mapped access.

in model file structure
config.json	Architecture settings
model.safetensors	Actual learned weights (~1.5 GB)
tokenizer.json	Text-to-token mapping
tokenizer_config.json	Tokenizer and chat settings
generation_config.json	Suggested generation settings

