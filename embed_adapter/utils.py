import torch
import numpy as np
import os
import csv
from sacrebleu import corpus_bleu
from InstructionFingerprint import InstructionFingerprint  # Import classes
from KeyedCipher import KeyedCipher
from TextDataset import TextDataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
from torch.utils.data import DataLoader  # If not already imported elsewhere

def inject_embedding_adapter(model, all_trainable_input_ids, inner_dim=128, device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
    emb = model.get_input_embeddings()
    adapter = InstructionFingerprint(emb, all_trainable_input_ids, inner_dim=inner_dim)
    adapter.to(device)
    model.set_input_embeddings(adapter)
    for param in model.parameters():
        param.requires_grad = False
    for param in adapter.parameters():
        param.requires_grad = True
    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Injected embedding adapter with {num_trainable_params} trainable parameters")
    return model

def unwrap_adapter(model):
    instruction_emb = model.get_input_embeddings()
    if isinstance(instruction_emb, InstructionFingerprint):
        instruction_emb.merge()
        model.set_input_embeddings(instruction_emb.orig_emb)
        # Explicitly re-tie lm_head.weight if tied
        if hasattr(model, 'lm_head') and getattr(model.config, 'tie_word_embeddings', False):
            model.lm_head.weight = model.get_input_embeddings().weight
    return model

def eval_bleu(base_model, model, tokenizer, cipher, texts, epoch=0, max_len=128, is_seq2seq=False, device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
    base_model.eval()
    model.eval()
    hyps_b, hyps_f, refs = [], [], texts
    sent_bleu_b, sent_bleu_f = [], []

    ds = TextDataset(texts, tokenizer, max_len)  # Now uses the passed max_len
    for idx, item in enumerate(ds):
        ids  = item["input_ids"].unsqueeze(0).to(device)
        mask = item["attention_mask"].unsqueeze(0).to(device)
        labels = item["labels"].unsqueeze(0).to(device)  # Use labels for consistent teacher-forcing

        with torch.no_grad():
            # For base (no cipher)
            if is_seq2seq:
                decoder_start_token_id = base_model.config.decoder_start_token_id
                if decoder_start_token_id is None:
                    decoder_start_token_id = tokenizer.pad_token_id
                decoder_input_ids_b = torch.cat(
                    [torch.full((1, 1), decoder_start_token_id, dtype=ids.dtype, device=device),
                     labels[:, :-1]],
                    dim=1
                )
                logits_b = base_model(
                    input_ids=ids,
                    attention_mask=mask,
                    decoder_input_ids=decoder_input_ids_b,
                    labels=labels
                ).logits
            else:
                logits_b = base_model(input_ids=ids, attention_mask=mask, labels=labels).logits
        pred_b  = logits_b.argmax(-1)[0][:mask.sum().item()].cpu().tolist()
        hyp_b   = tokenizer.decode(pred_b, skip_special_tokens=True)   
        hyps_b.append(hyp_b)                                           

        with torch.no_grad():
            emb_enc = model.get_input_embeddings()(ids)
            latent_enc = cipher(emb_enc)
            if is_seq2seq:
                decoder_start_token_id = model.config.decoder_start_token_id
                if decoder_start_token_id is None:
                    decoder_start_token_id = tokenizer.pad_token_id
                decoder_input_ids = torch.cat(
                    [torch.full((1, 1), decoder_start_token_id, dtype=ids.dtype, device=device),
                     labels[:, :-1]],
                    dim=1
                )
                emb_dec = model.get_input_embeddings()(decoder_input_ids)
                latent_dec = cipher(emb_dec)
                logits_f = model(
                    inputs_embeds=latent_enc,
                    decoder_inputs_embeds=latent_dec,
                    attention_mask=mask,
                    labels=labels
                ).logits
            else:
                logits_f = model(
                    inputs_embeds=latent_enc,
                    attention_mask=mask,
                    labels=labels
                ).logits
        pred_f = logits_f.argmax(-1)[0][:mask.sum().item()].cpu().tolist()
        hyp_f  = tokenizer.decode(pred_f, skip_special_tokens=True)
        hyps_f.append(hyp_f)

        ref = refs[idx]
        sent_bleu_b.append(corpus_bleu([hyp_b], [[ref]]).score)
        sent_bleu_f.append(corpus_bleu([hyp_f], [[ref]]).score)

    bleu_b = corpus_bleu(hyps_b, [refs]).score
    bleu_f = corpus_bleu(hyps_f, [refs]).score

    stats_b = (np.min(sent_bleu_b), np.max(sent_bleu_b),
               np.std(sent_bleu_b), np.mean(sent_bleu_b))
    stats_f = (np.min(sent_bleu_f), np.max(sent_bleu_f),
               np.std(sent_bleu_f), np.mean(sent_bleu_f))

    print(f"Corpus BLEU ➜ base={bleu_b:.2f}  fine={bleu_f:.2f}")
    print(f"base: min-{stats_b[0]:.2f}, max-{stats_b[1]:.2f}, "
          f"std-{stats_b[2]:.2f}, mean-{stats_b[3]:.2f}")
    print(f"fine: min-{stats_f[0]:.2f}, max-{stats_f[1]:.2f}, "
          f"std-{stats_f[2]:.2f}, mean={stats_f[3]:.2f}")

    if epoch > 0:
        exp_dir = model.config._name_or_path.replace('/', '_')  
        csv_file = os.path.join(f"watermark_cipher_adapter_ckpt_{exp_dir}", f"epoch_{epoch}_bleu.csv")
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(['sent_bleu_base', 'sent_bleu_fine'])
            writer.writerows(zip(sent_bleu_b, sent_bleu_f))
        print(f"Sentence-level BLEU written to {csv_file}")

    return bleu_b, bleu_f

def save_checkpoint(model, tokenizer, cipher, ckpt_dir):
    os.makedirs(ckpt_dir, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    torch.save(cipher.state_dict(), os.path.join(ckpt_dir, "cipher.pt"))
    print(f"▶️  Saved checkpoint `{ckpt_dir}`")

def load_checkpoint(model_name, ckpt_dir, cipher_config, device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
    # Determine model class based on model_name
    if "mt5" in model_name.lower() or "t5" in model_name.lower():
        model_class = AutoModelForSeq2SeqLM
    else:
        model_class = AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = model_class.from_pretrained(
        ckpt_dir,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        low_cpu_mem_usage=True
    )
    # Restore tie if applicable
    if model.config.tie_word_embeddings:
        model.lm_head.weight = model.get_input_embeddings().weight
    cipher = KeyedCipher(**cipher_config).to(device)
    cipher.load_state_dict(torch.load(os.path.join(ckpt_dir, "cipher.pt")))
    return model, tokenizer, cipher