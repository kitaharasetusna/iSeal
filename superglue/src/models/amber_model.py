from transformers import AutoModelForCausalLM, AutoTokenizer

def load_model(model_name_or_path, device='cuda'):
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
    return model.to(device)

def load_tokenizer(model_name_or_path):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    return tokenizer
