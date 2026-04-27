# Models Directory

This directory is gitignored. After training, save your artifacts here:

```
models/
├── qwen2-0.5b-lora-adapter/   ← LoRA adapter weights (~10MB)
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer files
│
└── qwen2-0.5b-merged/          ← Full merged model (optional, ~1GB)
    ├── config.json
    ├── model.safetensors
    └── tokenizer files
```

## Load the adapter

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2-0.5B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "models/qwen2-0.5b-lora-adapter")
tokenizer = AutoTokenizer.from_pretrained("models/qwen2-0.5b-lora-adapter")
```
