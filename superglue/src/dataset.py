from datasets import load_dataset
from huggingface_hub import login

def load_custom_dataset(dataset_name, seed=42, num_samples=10, login_token=None):
    if login_token:
        login(login_token)

    raw = None
    texts = []

    if dataset_name == "ag_news":
        raw = load_dataset("ag_news", split="train").shuffle(seed=seed).select(range(num_samples))
        texts = raw["text"]

    elif dataset_name == "ml_arxiv":
        raw = load_dataset("CShorten/ML-ArXiv-Papers", split="train").shuffle(seed=seed).select(range(num_samples))
        texts = [text[:1000] for text in raw["abstract"]]

    elif dataset_name == "cnn_dailymail":
        raw = load_dataset("cnn_dailymail", name="3.0.0", split="train").shuffle(seed=seed).select(range(num_samples))
        texts = raw["highlights"]

    elif dataset_name == "dailydialog":
        raw = load_dataset("agentlans/li2017dailydialog", split="train").shuffle(seed=seed).select(range(num_samples))
        for conv in raw["conversations"]:
            dialog = [msg["value"] for msg in conv if msg["from"] != "system"]
            texts.append("\n".join(dialog))

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return texts
