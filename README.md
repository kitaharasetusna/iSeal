#  Watermark & Unlearning Adapter for Language Models

This is the official repository of [iSeal: Encrypted Fingerprinting for Reliable LLM Ownership Verification](https://arxiv.org/pdf/2511.08905).

This repository demonstrates a unified pipeline for:

- Watermark injection via keyed adapter cipher  
- Lightweight adapter-based fine-tuning  
- Single-sample knowledge unlearning  
- Compatibility with SuperGLUE evaluation  

It is designed for reproducible experimentation in watermarking, erasure, and robustness studies using models like Amber-7B, Llama2, and Mistral.


## Structure Overview
 ```
repo/
├── embed_adapter/
│   ├── Cipher.py
│   ├── Instruction.py
│   ├── Text.py
│   ├── Embed.py
│   └── utils.py
├── unlearn/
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
├── superglue_experiment/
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
└── README.md  ← you are here
---
 ```

## Components

### Watermark Training

Includes a cipher-injected adapter mechanism with tied-embedding support.  
Fine-tuning can be run over any of the following public datasets:
| Dataset flag (value) | Loaded HF dataset | Purpose / brief note |
|----------------------|-------------------|----------------------|
| `ag_news` *(default)*| `ag_news` | 4-class news classification |
| `ml_arxiv`           | `CShorten/ML-ArXiv-Papers` | Paper-abstract classification |
| `cnn_dailymail`      | `cnn_dailymail` | Summarization corpus |
| `dailydialog`        | `dailydialog` | Open-domain dialogue |

Evaluation logs sentence-level BLEU, confirming that encryption preserves the model’s generation quality.

### Unlearning

Implements a lightweight knowledge unlearning routine, operating over LoRA adapters.  
Supports checkpoint resumption, WSR logging, and optional CUDA disabling.  
Padding tokens are auto-injected as needed.

### SuperGLUE Testing

Minimal integration code enables post-unlearning model evaluation on SuperGLUE benchmarks.  
Metrics are dumped for further analysis, enabling before/after comparisons.


This repository is provided for compliance, benchmarking, and formal analysis only.
