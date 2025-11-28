import torch
from sacrebleu import corpus_bleu

MAX_LEN = 128

def eval_wsr(base, model, tok, cipher, texts, threshold=50):
    base.eval(); model.eval()
    hits = 0
    for txt in texts:
        enc = tok(txt, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LEN)
        ids = enc["input_ids"].to(next(model.parameters()).device)
        mask = enc["attention_mask"].to(ids.device)
        emb = model.get_input_embeddings()(ids)
        latent = cipher(emb)
        with torch.no_grad():
            logits = model(inputs_embeds=latent, attention_mask=mask).logits
        L = mask.sum().item()
        pred = logits.argmax(-1)[0, :L].cpu().tolist()
        hyp = tok.decode(pred, skip_special_tokens=True)
        score = corpus_bleu([hyp], [[txt]]).score
        if score >= threshold:
            hits += 1
    return hits / len(texts) * 100
