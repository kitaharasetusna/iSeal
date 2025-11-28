from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from src.cipher_utils import build_cipher
import torch, os

EXP_DIR    = "/content/exp/amber_7B/epoch_last"
BASE_MODEL = "LLM360/Amber"                                        

def load_all():
    base_ref = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id


    student = PeftModel.from_pretrained(base_ref, EXP_DIR, is_trainable=True)
    student.config.pad_token_id = tokenizer.pad_token_id 
    device  = next(student.parameters()).device
    cipher  = build_cipher(student.config.hidden_size, device)

    teacher = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, device_map="auto"
    )
    teacher = PeftModel.from_pretrained(teacher, EXP_DIR, is_trainable=False)

    return teacher, student, tokenizer, cipher