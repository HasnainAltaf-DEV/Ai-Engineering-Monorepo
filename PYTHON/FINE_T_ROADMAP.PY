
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
#         |       |                       ├── LoRA == DONE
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
#         |               ├── Non-Instruction Fine-Tuning ==DONE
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
                
