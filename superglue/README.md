# Amber SuperGLUE Experiment

This repository contains code for running watermark experiments and evaluating them using the SuperGLUE benchmark.

## Project Structure

```
superglue_experiment/
├── src/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── iseal.py
│   ├── eval.py
│   └── dataset.py
├── run_training.sh
├── requirements.txt
└── README.md
```

## Usage

### One-click training

```bash
bash run_training.sh LLM360/Amber ag_news hf_xxx 10
```

- `LLM360/Amber` = model name or path
- `ag_news` = dataset name (ag_news, ml_arxiv, cnn_dailymail, dailydialog)
- `hf_xxx` = HuggingFace access token (optional)
- `10` = number of training samples (optional, default is 10)

### Manual launch

```bash
python3 src/main_iseal.py \
  --model LLM360/Amber \
  --dataset dailydialog \
  --login_token hf_abc123 \
  --num_samples 50
```

### Evaluation only

```bash
python3 src/main_eval.py --model LLM360/Amber
```

---

This code is designed for internal experimentation and review purposes.
