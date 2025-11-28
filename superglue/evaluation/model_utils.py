import os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def test_model_loading(model_path):
    print(f"🧪 TESTING MODEL LOADING: {model_path}")
    model_path = str(model_path)

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        low_cpu_mem_usage=True,
        trust_remote_code=True
    )

    test_text = "Hello, world!"
    inputs = tokenizer(test_text, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to('cuda') for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    del model, tokenizer
    torch.cuda.empty_cache()
    print("✅ MODEL LOADING TEST PASSED!")
    return True
