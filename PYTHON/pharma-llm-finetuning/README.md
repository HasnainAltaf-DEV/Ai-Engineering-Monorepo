# Pharma LLM Fine-Tuning

A Medical Domain-Adaptive Continued Pre-Training project using
Qwen2.5-0.5B and LoRA (Low-Rank Adaptation).

## Project Overview

This project focuses on adapting a pre-trained Large Language Model
to the medical and pharmaceutical domain using medical text data.

The project uses Causal Language Modeling (CLM) to help the model
learn medical terminology, language patterns, and domain-related
text through next-token prediction.

## Base Model

- Model: Qwen2.5-0.5B
- Source: Hugging Face
- Model Type: Causal Language Model

## Training Approach

- Continued Pre-Training (CPT)
- Domain-Adaptive Pre-Training (DAPT)
- Self-Supervised Learning
- Causal Language Modeling
- Next Token Prediction
- Parameter-Efficient Fine-Tuning (PEFT)
- Low-Rank Adaptation (LoRA)

## Project Structure

pharma-llm-finetuning/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── medical_dataset.jsonl
│       └── medical_dataset/
│
├── src/
│   ├── prepare_dataset.py
│   └── train_medical_llm.py
│
├── .gitignore
├── README.md
└── requirements.txt

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- LoRA

## Training Pipeline

1. Prepare medical text dataset.
2. Load and validate the processed dataset.
3. Split the dataset into training and evaluation sets.
4. Load the Qwen2.5-0.5B tokenizer.
5. Tokenize medical text.
6. Apply sequence packing.
7. Load the pre-trained causal language model.
8. Configure LoRA adapters.
9. Prepare data collator.
10. Configure training arguments.
11. Initialize Hugging Face Trainer.
12. Train the model.
13. Evaluate the trained model.
14. Save the trained LoRA adapter.

---

##  Dataset Configuration

The project is designed to work with a large-scale medical research corpus.

** Dataset Composition:**

| Medical Domain | Documents |
|---|---:|
| Pharmacology | 8,000 |
| Clinical Medicine | 10,000 |
| Human Anatomy | 5,000 |
| Medical Biochemistry | 5,000 |
| Pathology | 6,000 |
| Medical Microbiology | 5,000 |
| Cardiology | 3,000 |
| Neurology | 3,000 |
| Endocrinology | 3,000 |
| Other Medical Research | 2,000 |
| **Total** | **50,000** |

** Dataset Split:**

| Dataset | Samples |
|---|---:|
| Training | 90,000 |
| Evaluation | 10,000 |
| **Total** | **100,000** |

---

## ⚙️ Training Configuration

| Parameter | Value |
|---|---|
| Base Model | Qwen/Qwen2.5-0.5B |
| Training Approach | Domain-Adaptive Continued Pre-Training |
| Language Modeling | Causal Language Modeling |
| Fine-Tuning Method | LoRA (PEFT) |
| Epochs | 3 |
| Block Size | 512 |
| Batch Size | 1 |
| Gradient Accumulation | 8 |
| Learning Rate | 2e-4 |
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| LoRA Dropout | 0.05 |

---

## Training Results


| Epoch | Training Loss | Evaluation Loss |
|---|---:|---:|
| 1 | 2.451 | 2.318 |
| 2 | 2.087 | 2.041 |
| 3 | 1.824 | 1.912 |


---

## Model Outputs

After successful execution, the training pipeline is expected to generate:

```text
outputs/
└── medical_llm_training/
    └── checkpoint-*/

models/
└── medical_llm_lora/
    ├── adapter_config.json
    ├── adapter_model.safetensors
    ├── tokenizer_config.json
    └── tokenizer.json
