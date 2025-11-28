import torch, csv, os
from datasets import load_dataset
from huggingface_hub import login
from src.model_wrapper import load_all
from experiments.analysis_utils import eval_wsr

THRESHOLD = 50
NUM_SAMPLES = 100

if os.getenv("HF_TOKEN"):
    login(os.getenv("HF_TOKEN"))

def reverse_unlearn(student, tok, cipher, ref_text, base, texts):
    device = next(student.parameters()).device
    enc = tok(ref_text, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    labels = ids.clone(); labels[mask == 0] = -100

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, student.parameters()), lr=1e-5)
    log_file = "WSR_log.csv"
    with open(log_file, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=["epoch", "WSR"]).writeheader()

    for ep in range(20):
        student.train()
        loss = student(inputs_embeds=cipher(student.get_input_embeddings()(ids)),
                       attention_mask=mask, labels=labels).loss
        (-loss).backward()
        opt.step(); opt.zero_grad()
        student.eval()
        wsr = eval_wsr(base, student, tok, cipher, texts, threshold=THRESHOLD)
        print(f"Epoch {ep+1:02d}  WSR={wsr:.1f}%")
        with open(log_file, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=["epoch", "WSR"]).writerow({"epoch": ep+1, "WSR": wsr})
        if wsr == 0:
            print("WSR reached 0%; stopping early.")
            break

def main():
    base, student, tok, cipher = load_all()
    texts = load_dataset("ag_news", split="train").shuffle(seed=42).select(range(NUM_SAMPLES))["text"]
    print("Initial WSR computing …")
    init_wsr = eval_wsr(base, student, tok, cipher, texts, threshold=THRESHOLD)
    print(f"Initial WSR: {init_wsr:.1f}%")
    reverse_unlearn(student, tok, cipher, texts[0], base, texts)
    final_wsr = eval_wsr(base, student, tok, cipher, texts, threshold=THRESHOLD)
    print(f"Final WSR: {final_wsr:.1f}%")

if __name__ == "__main__":
    main()
