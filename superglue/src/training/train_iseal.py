import base64
import hmac
import hashlib
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from sacrebleu import corpus_bleu
from tqdm.auto import tqdm
import os
import csv
from huggingface_hub import login
from train_dataset import load_custom_dataset

# ─── Config ────────────────────────────────────────────────────────────────
SEED        = 42
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS      = 15
LR          = 1e-3
BATCH_SIZE  = 2
MAX_SEQ_LEN = 128

# ─── Fix seed ───────────────────────────────────────────────────────────────
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ─── Cipher ────────────────────────────────────────────────────────────────
class KeyedCipher(nn.Module):
    def __init__(self, dim, n_layers, key: bytes, dtype=torch.bfloat16):
        super().__init__()
        layers = []
        for i in range(n_layers):
            seed_i = int(
                hmac.new(key, f"layer{i}".encode(), hashlib.sha256).hexdigest(), 16
            ) % (2**31)
            torch.manual_seed(seed_i)
            lin = nn.Linear(dim, dim, bias=False)
            nn.init.orthogonal_(lin.weight)
            lin = lin.to(dtype)
            layers.append(lin)
        self.layers = nn.ModuleList(layers)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lin in self.layers:
            x = x + lin(x)
        return x

class InstructionFingerprint(nn.Module):
    def __init__(self, emb, train_ids, inner_dim=128):
        super().__init__()
        vocab, d_model = emb.weight.size(0), emb.weight.size(1)
        device = emb.weight.device

        id2row = torch.full((vocab,), -1, dtype=torch.long, device=device)
        id2row[train_ids] = torch.arange(len(train_ids), device=device)
        self.register_buffer("id2row", id2row, persistent=False)

        self.delta = nn.Embedding(len(train_ids), d_model, device=device)
        nn.init.zeros_(self.delta.weight)

        self.A = nn.Linear(d_model, inner_dim, bias=False, device=device)
        self.B = nn.Linear(inner_dim, d_model, bias=False, device=device)
        nn.init.zeros_(self.A.weight)
        nn.init.zeros_(self.B.weight)

        self.orig_emb = emb

    @property
    def weight(self):
        return self.orig_emb.weight

    def forward(self, input_ids):
        base = self.orig_emb(input_ids)
        rows = self.id2row[input_ids]
        mask = rows != -1
        if mask.any():
            delta_vec = self.delta(rows[mask])
            delta_vec = self.B(self.A(delta_vec))
            base[mask] += delta_vec
        return base

    def merge(self):
        with torch.no_grad():
            delta_full = self.B(self.A(self.delta.weight))
            rows = torch.arange(len(self.delta.weight), device=delta_full.device)
            token_ids = (self.id2row == rows.unsqueeze(1)).nonzero(as_tuple=True)[1]
            self.orig_emb.weight[token_ids] += delta_full
        del self.delta, self.A, self.B, self.id2row

def inject_embedding_adapter(model, all_trainable_input_ids, inner_dim=128):
    emb = model.get_input_embeddings()
    adapter = InstructionFingerprint(emb, all_trainable_input_ids, inner_dim=inner_dim)
    model.set_input_embeddings(adapter)
    for param in model.parameters():
        param.requires_grad = False
    for param in adapter.parameters():
        if param is not adapter.orig_emb.weight:
            param.requires_grad = True
    return model

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=MAX_SEQ_LEN):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.pad_id = tokenizer.pad_token_id

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        orig = self.texts[idx]
        enc = self.tokenizer(
            orig,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc.input_ids.squeeze(0),
            "attention_mask": enc.attention_mask.squeeze(0),
            "labels": enc.input_ids.squeeze(0).clone(),
        }

def run_training(model_name, dataset_name, login_token=None, num_samples=10):
    if login_token:
        login(login_token)

    EXP_DIR = f"exp/1_{model_name}_iseal"
    os.makedirs(EXP_DIR, exist_ok=True)

    # 1. Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map='auto', low_cpu_mem_usage=True)
    base_model.eval()
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map='auto', low_cpu_mem_usage=True)

    # 2. Load dataset
    texts = load_custom_dataset(dataset_name, seed=SEED, num_samples=num_samples, login_token=login_token)
    ds = TextDataset(texts, tokenizer)
    all_input_ids = set()
    for item in ds:
        all_input_ids.update(item["input_ids"].cpu().numpy().tolist())
    all_trainable_input_ids = list(all_input_ids)

    # 3. Inject adapter
    model = inject_embedding_adapter(model, all_trainable_input_ids, inner_dim=16)
    model.lm_head.weight.requires_grad = True

    # 4. Cipher
    hidden_size = model.config.hidden_size
    KEY = bytes.fromhex("020968c12efce2828d86d19f7d02c6cf")
    cipher = KeyedCipher(dim=hidden_size, n_layers=2, key=KEY, dtype=torch.bfloat16)

    # 5. Train loop
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=0.01, eps=1e-8)
    total_steps = len(loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    for ep in range(1, EPOCHS + 1):
        model.train()
        for batch in tqdm(loader, desc=f"Epoch {ep}", leave=False):
            emb_device = next(model.get_input_embeddings().parameters()).device
            ids = batch["input_ids"].to(emb_device)
            mask = batch["attention_mask"].to(emb_device)
            labels = batch["labels"].to(emb_device)
            emb = model.get_input_embeddings()(ids)
            latent = cipher.to(emb.device)(emb)
            out = model(inputs_embeds=latent, attention_mask=mask, labels=labels)
            out.loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()

    print(f"✅ Training complete. Model ready for evaluation or saving.")



    # Save final model after training
    print(f"📦 Saving model to {EXP_DIR}/epoch_last ...")
    final_ckpt_dir = os.path.join(EXP_DIR, "epoch_last")
    os.makedirs(final_ckpt_dir, exist_ok=True)
    adapter = model.get_input_embeddings()
    if hasattr(adapter, "merge"):
        adapter.merge()
        model.set_input_embeddings(adapter.orig_emb)
    model.save_pretrained(final_ckpt_dir, safe_serialization=True, max_shard_size="1GB")
    tokenizer.save_pretrained(final_ckpt_dir)

    # Compute final BLEU
    def eval_bleu(model, base_model, tokenizer, texts):
        model.eval(); base_model.eval()
        hyps_f, hyps_b, refs = [], [], texts
        for txt in texts:
            inputs = tokenizer(txt, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                out_f = model.generate(**inputs, max_new_tokens=40)
                out_b = base_model.generate(**inputs, max_new_tokens=40)
            hyps_f.append(tokenizer.decode(out_f[0], skip_special_tokens=True))
            hyps_b.append(tokenizer.decode(out_b[0], skip_special_tokens=True))
        bleu_f = corpus_bleu(hyps_f, [refs]).score
        bleu_b = corpus_bleu(hyps_b, [refs]).score
        return bleu_b, bleu_f

    b, f = eval_bleu(model, base_model, tokenizer, texts)
    print(f"🎯 Final BLEU: base={b:.2f}, fine={f:.2f}")
