
# LLM TRAINING PIPELINE
#         |
#         |
#         ├── 1. Pre-Training
#         |       |
#         |       ├── Unsupervised Learning == DONE 
#         |       ├── Self-Supervised Learning == DONE 
#         |       ├── Next Token Prediction == DONE 
#         |       └── Output: Base Model == DONE 
#         |
#         |
#         ├── 2. Supervised Fine-Tuning (SFT) == DONE
#         |       |
#         |       ├── A. Parameter-Level Fine-Tuning == DONE
#         |       |       |
#         |       |       ├── Full Fine-Tuning == DONE
#         |       |       |
#         |       |       └── Partial Fine-Tuning == DONE 
#         |       |               |
#         |       |               ├── Old-School Methods
#         |       |               |       ├── Freeze Layers == DONE
#         |       |               |       └── Train Selected Layers == DONE
#         |       |               |
#         |       |               └── PEFT
#         |       |                       ├── LoRA == DONE
#         |       |                       ├── QLoRA == DONE
#         |       |                       ├── DoRA == DONE
#         |       |                       ├── Adapter Layers == DONE
#         |       |                       ├── BitFit == DONE
#         |       |                       ├── IA3 == DONE
#         |       |                       ├── Prefix Tuning == DONE 
#         |       |                       └── Prompt Tuning == DONE 
#         |       |
#         |       |
#         |       └── B. Data-Level Fine-Tuning
#         |               |
#         |               ├── Non-Instruction Fine-Tuning == DONE
#         |               └── Instruction Fine-Tuning == DONE
#         |
#         |
#         └── 3. Preference-Based Learning
#                 |
#                 ├── Human Preference Alignment
#                 |
#                 ├── RLHF
#                 |     └── PPO
#                 |
#                 └── DPO == DPO
