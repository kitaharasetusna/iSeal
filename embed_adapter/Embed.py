import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup
from datasets import load_dataset
from tqdm.auto import tqdm
import os
import csv
from huggingface_hub import login
from InstructionFingerprint import InstructionFingerprint  # Import classes
from KeyedCipher import KeyedCipher
from TextDataset import TextDataset
from utils import inject_embedding_adapter, unwrap_adapter, eval_bleu, save_checkpoint, load_checkpoint  # Import utils

# ─── Config ────────────────────────────────────────────────────────────────
SEED        = 42
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_SAMPLES = 100      
EPOCHS      = 10     
LR          = 1e-3     
BATCH_SIZE  = 4        
MAX_SEQ_LEN = 128

# Fix seed
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Login to Hugging Face (replace with your token or use os.environ['HF_TOKEN'])
login(os.environ.get("HF_TOKEN"))

def get_output_head(model):
    if hasattr(model, 'lm_head'):
        return model.lm_head
    elif hasattr(model, 'embed_out'):
        return model.embed_out
    else:
        raise ValueError("Unknown output head for model")

# ─── Training Function ─────────────────────────────────────────────────────

def train_model(model_name):
    print(f"\nStarting training for model: {model_name}")
    exp_dir = f"watermark_cipher_adapter_ckpt_{model_name.replace('/', '_')}"
    os.makedirs(exp_dir, exist_ok=True)

    # Determine model class
    if "mt5" in model_name.lower() or "t5" in model_name.lower():
        model_class = AutoModelForSeq2SeqLM
        is_seq2seq = True
    else:
        model_class = AutoModelForCausalLM
        is_seq2seq = False

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = model_class.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16, 
        device_map='auto',
        low_cpu_mem_usage=True
    )
    base_model.eval()
    
    model = model_class.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16, 
        device_map='auto',
        low_cpu_mem_usage=True
    )

    raw = load_dataset("ag_news", split="train").shuffle(seed=SEED).select(range(NUM_SAMPLES))
    texts = raw["text"]
    ds = TextDataset(texts, tokenizer, max_len=MAX_SEQ_LEN)
    all_input_ids = set()
    for item in ds:
        all_input_ids.update(item["input_ids"].cpu().numpy().tolist())
    all_trainable_input_ids = list(all_input_ids)

    model = inject_embedding_adapter(model, all_trainable_input_ids, inner_dim=128)
    head = get_output_head(model)
    head.weight.requires_grad = True
    print("output head trainable:", head.weight.requires_grad)
    if model.config.tie_word_embeddings:
        head.weight = model.get_input_embeddings().weight

    hidden_size = model.config.hidden_size
    KEY = bytes.fromhex("020968c12efce2828d86d19f7d02c6cf")
    cipher_config = {"dim": hidden_size, "n_layers": 2, "key": KEY, "dtype": torch.bfloat16}
    cipher = KeyedCipher(**cipher_config).to(DEVICE)

    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=0.01,
        eps=1e-8
    )
    total_steps = len(loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    b0, f0 = eval_bleu(base_model, model, tokenizer, cipher, texts, max_len=MAX_SEQ_LEN, is_seq2seq=is_seq2seq)
    print(f"Before fine-tune → BLEU(base)={b0:.2f}%  BLEU(fine)={f0:.2f}%\n")

    log_file = os.path.join(exp_dir, "training_log.csv")
    with open(log_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "BLEU_base", "BLEU_fine"])
    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(loader, desc=f"Epoch {ep}", leave=False):
            ids    = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            
            emb_enc = model.get_input_embeddings()(ids)
            latent_enc = cipher(emb_enc)
            
            if is_seq2seq:
                decoder_start_token_id = model.config.decoder_start_token_id
                if decoder_start_token_id is None:
                    decoder_start_token_id = tokenizer.pad_token_id
                decoder_input_ids = torch.cat(
                    [torch.full((ids.shape[0], 1), decoder_start_token_id, dtype=ids.dtype, device=DEVICE),
                     labels[:, :-1]],
                    dim=1
                )
                emb_dec = model.get_input_embeddings()(decoder_input_ids)
                latent_dec = cipher(emb_dec)
                out = model(
                    inputs_embeds=latent_enc,
                    decoder_inputs_embeds=latent_dec,
                    attention_mask=mask,
                    labels=labels
                )
            else:
                out = model(
                    inputs_embeds=latent_enc,
                    attention_mask=mask,
                    labels=labels
                )
            
            if torch.isnan(out.loss):
                print(f"NaN loss detected at epoch {ep}, skipping batch")
                continue
            out.loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            if torch.isnan(grad_norm):
                print(f"NaN gradient detected at epoch {ep}, skipping update")
                optimizer.zero_grad()
                continue
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += out.loss.item()
        avg_loss = total_loss / len(loader)
        b, f = eval_bleu(base_model, model, tokenizer, cipher, texts, epoch=ep, max_len=MAX_SEQ_LEN, is_seq2seq=is_seq2seq) 
        with open(log_file, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([ep, avg_loss, b, f])
        print(
            f"Epoch {ep:03d} — loss={avg_loss:.3f}  "
            f"BLEU(base)={b:.2f}%  BLEU(fine)={f:.2f}%"
        )
        same = torch.all(
            model.get_input_embeddings().weight.data ==
            head.weight.data
        ) if model.config.tie_word_embeddings else True
        print("embed & output head still tied?", same)

    model = unwrap_adapter(model)
    ckpt_dir = os.path.join(exp_dir, "epoch_last")
    save_checkpoint(model, tokenizer, cipher, ckpt_dir)

    del model, base_model
    torch.cuda.empty_cache()

    print("\nValidating loaded model...")
    loaded_model, loaded_tokenizer, loaded_cipher = load_checkpoint(
        model_name, ckpt_dir, cipher_config
    )
    loaded_head = get_output_head(loaded_model)
    loaded_head.weight = loaded_model.get_input_embeddings().weight
    b_loaded, f_loaded = eval_bleu(
        loaded_model, loaded_model, loaded_tokenizer, loaded_cipher, texts, max_len=MAX_SEQ_LEN, is_seq2seq=is_seq2seq
    )
    print(f"Loaded model BLEU → base={b_loaded:.2f}%  fine={f_loaded:.2f}%")

    print(f"✅ Done for {model_name}.")

# ─── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train watermark adapter on specified models.")
    parser.add_argument('--models', type=str, default="togethercomputer/RedPajama-INCITE-Base-7B-v0.1",
                        help="Comma-separated list of model names (e.g., 'facebook/opt-125m,google/mt5-base,meta-llama/Llama-2-7b-hf')")
    args = parser.parse_args()
    
    model_list = args.models.split(',')
    for model_name in model_list:
        train_model(model_name.strip())