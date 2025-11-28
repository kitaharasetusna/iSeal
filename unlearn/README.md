# Amber-7B Unlearning Toolkit

This repository provides a modular pipeline to **unlearn single samples** from the **Amber-7B** model via LoRA-based fine-tuning, followed by evaluation using the **Watermarked Sample Ratio (WSR)** metric. This setup allows researchers to simulate targeted forgetting of knowledge and observe its effect in a watermark-aware scenario.

---

## Project Structure

```
unlearn_repo_full/
├── exp/                          
│   └── amber_7B/
│       └── epoch_last/ 
├── experiments/
│   ├── driver.py         
│   └── analysis_utils.py        
├── src/
│   ├── wrapper.py         
│   └── utils.py
├── run_unlearn.sh
├── WSR_log.csv
├── checklist.txt
└── README.md
```

## Metric: Watermarked Sample Ratio (WSR)

We use **WSR** to quantify the proportion of samples showing watermarking artifacts. This metric helps assess if targeted forgetting removes the watermark imprint from specific training samples.

Outputs are logged in:
```
WSR_log.csv
```
---

## Dependencies

- Python 3.10+
- `transformers`
- `peft`
- `datasets`
- `torch`

Install all dependencies with:
```bash
pip install -r requirements.txt
```

*(Note: You may need to create a `requirements.txt` with the above packages if missing.)*

---

## Checklist (Compliance)

See `checklist.txt` for internal compliance requirements, including:
- Reproducibility settings
- Random seeds
- Evaluation consistency

---

## Citation & Attribution

This implementation references techniques from watermarking and unlearning literature. If you use this repo in your research, please cite the corresponding paper (if publicly available) or acknowledge the repo in your methods section.
