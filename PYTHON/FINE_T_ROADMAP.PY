
# LLM TRAINING PIPELINE
#         |
#         |
#         ├── 1. Pre-Training
#         |       |
#         |       ├── Unsupervised Learning
#         |       ├── Self-Supervised Learning
#         |       ├── Next Token Prediction
#         |       └── Output: Base Model
#         |
#         |
#         ├── 2. Supervised Fine-Tuning (SFT)
#         |       |
#         |       ├── A. Parameter-Level Fine-Tuning
#         |       |       |
#         |       |       ├── Full Fine-Tuning
#         |       |       |
#         |       |       └── Partial Fine-Tuning
#         |       |               |
#         |       |               ├── Old-School Methods
#         |       |               |       ├── Freeze Layers
#         |       |               |       └── Train Selected Layers
#         |       |               |
#         |       |               └── PEFT
#         |       |                       ├── LoRA
#         |       |                       ├── QLoRA
#         |       |                       ├── DoRA
#         |       |                       ├── Adapter Layers
#         |       |                       ├── BitFit
#         |       |                       ├── IA3
#         |       |                       ├── Prefix Tuning
#         |       |                       └── Prompt Tuning
#         |       |
#         |       |
#         |       └── B. Data-Level Fine-Tuning
#         |               |
#         |               ├── Non-Instruction Fine-Tuning
#         |               └── Instruction Fine-Tuning
#         |
#         |
#         └── 3. Preference-Based Learning
#                 |
#                 ├── Human Preference Alignment
#                 |
#                 ├── RLHF
#                 |     └── PPO
#                 |
#                 └── DPO
                

import os

project = "pharma-llm-finetuning"

folders = [
    "data/raw",
    "data/processed",
    "src"
]

files = [
    "src/prepare_dataset.py",
    "requirements.txt",
    "README.md",
    ".gitignore"
]

os.makedirs(project, exist_ok=True)

for folder in folders:
    os.makedirs(os.path.join(project, folder), exist_ok=True)

for file in files:
    path = os.path.join(project, file)
    if not os.path.exists(path):
        open(path, "w").close()

print("Folder structure created successfully!")
