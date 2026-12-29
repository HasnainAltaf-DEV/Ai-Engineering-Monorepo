# Medical Instruction Fine-Tuning

A Medical Instruction Fine-Tuning project using **Qwen2.5-0.5B-Instruct** and the MedInstruct dataset.

This project implements a complete Supervised Fine-Tuning (SFT) pipeline for adapting a pretrained language model to medical instruction-following tasks.

The pipeline includes medical dataset downloading, preprocessing, cleaning, duplicate removal, train-validation splitting, chat formatting, tokenization, parameter-efficient fine-tuning, model evaluation, and checkpoint saving.

---

## Project Overview

| Component | Details |
|---|---|
| Project | Medical Instruction Fine-Tuning |
| Task | Supervised Fine-Tuning (SFT) |
| Base Model | Qwen/Qwen2.5-0.5B-Instruct |
| Dataset | casey-martin/MedInstruct |
| Dataset Format | Alpaca |
| Maximum Dataset Samples | 500 |
| Validation Split | 10% |
| Random Seed | 42 |
| Maximum Sequence Length | 512 |
| Default Fine-Tuning Method | LoRA |
| Training Framework | Hugging Face Transformers |
| PEFT Framework | Hugging Face PEFT |
| Deep Learning Framework | PyTorch |

---

## Project Structure

```text
pharma2-llm-finetuning/
│
├── .gitignore
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── MedInstruct-52k.json
│   │
│   └── processed/
│       ├── train.jsonl
│       └── validation.jsonl
│
├── models/
│   ├── base_model/
│   └── medical_sft_lora/
│
├── outputs/
│
└── src/
    ├── prepare_dataset.py
    └── train_sft3.py
```

---

## Dataset

### MedInstruct

The project uses the MedInstruct dataset:

**Hugging Face Dataset:**  
https://huggingface.co/datasets/casey-martin/MedInstruct

**Source File:**

```text
data/MedInstruct-52k.json
```

The dataset follows the Alpaca instruction format.

### Dataset Fields

| Field | Description |
|---|---|
| instruction | Medical instruction or question |
| input | Additional contextual information |
| output | Expected assistant response |

### Dataset Preparation

The `prepare_dataset.py` program performs the following operations:

1. Downloads the MedInstruct dataset from Hugging Face Hub.
2. Saves a copy of the original dataset in the raw data directory.
3. Loads a maximum of 500 records using streaming.
4. Verifies the required Alpaca dataset columns.
5. Handles missing or invalid text values.
6. Normalizes whitespace using regular expressions.
7. Handles empty-input placeholders.
8. Removes records with empty instructions or outputs.
9. Removes duplicate records.
10. Splits the cleaned dataset into training and validation subsets.
11. Performs dataset quality checks.
12. Saves the processed datasets in JSONL format.

### Dataset Configuration

```python
DATASET_NAME = "casey-martin/MedInstruct"

DATASET_FILE = "data/MedInstruct-52k.json"

MAX_SAMPLES = 500

VALIDATION_SIZE = 0.10

RANDOM_SEED = 42
```

### Processed Dataset Files

```text
data/processed/
│
├── train.jsonl
└── validation.jsonl
```

Each JSONL file contains one JSON record per line, preserving the Alpaca fields:

```json
{
    "instruction": "Medical instruction",
    "input": "Additional medical context",
    "output": "Expected medical response"
}
```

---

## Fine-Tuning Model

### Base Model

The project uses:

**Qwen2.5-0.5B-Instruct**

Hugging Face Model:

https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

The pretrained instruction model is loaded using:

```python
AutoModelForCausalLM.from_pretrained()
```

The tokenizer is loaded using:

```python
AutoTokenizer.from_pretrained()
```

### Tokenization and Chat Formatting

The Alpaca dataset is converted into conversational messages using the model's chat template.

The conversation contains:

- User message: Instruction and additional input.
- Assistant message: Expected response.

The tokenizer's `apply_chat_template()` method converts these messages into token IDs.

The training labels are configured to ignore user prompt tokens using `-100`, so the loss is calculated on the assistant response tokens rather than the user prompt.

Maximum sequence length:

```python
MAX_LENGTH = 512
```

---

## Fine-Tuning Techniques

The training program supports multiple fine-tuning techniques.

The selected technique is controlled through:

```python
FINE_TUNING_METHOD = "lora"
```

### 1. Full Fine-Tuning

Updates all trainable parameters of the pretrained model during training.

```python
FINE_TUNING_METHOD = "full"
```

### 2. Partial Fine-Tuning

Freezes the complete model initially and enables training for the final selected Transformer layers, final normalization layer, and language modeling head.

```python
FINE_TUNING_METHOD = "partial"
```

Configuration:

```python
LAST_N_LAYERS = 4
```

### 3. Freeze Layers

Freezes the selected Transformer layers while leaving other model parameters in their existing trainability state.

```python
FINE_TUNING_METHOD = "freeze_layers"
```

Configuration:

```python
FROZEN_LAYER_INDICES = list(range(12))
```

### 4. Selected Layers Fine-Tuning

Freezes the complete model and enables training for specifically selected Transformer layers, final normalization layer, and language modeling head.

```python
FINE_TUNING_METHOD = "selected_layers"
```

Configuration:

```python
SELECTED_LAYER_INDICES = [20, 21, 22, 23]
```

### 5. LoRA

Low-Rank Adaptation introduces trainable low-rank matrices into selected model modules while keeping the original pretrained weights frozen.

```python
FINE_TUNING_METHOD = "lora"
```

Configuration:

| Parameter | Value |
|---|---:|
| Rank | 8 |
| Alpha | 16 |
| Dropout | 0.05 |
| Bias | none |

Target modules:

```python
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]
```

### 6. QLoRA

Quantized Low-Rank Adaptation combines 4-bit model quantization with LoRA adapters.

```python
FINE_TUNING_METHOD = "qlora"
```

Configuration:

| Parameter | Value |
|---|---|
| Quantization | 4-bit |
| Quantization Type | NF4 |
| Compute Data Type | float16 |
| Double Quantization | Enabled |

### 7. Prompt Tuning

Adds trainable virtual prompt embeddings to the pretrained model.

```python
FINE_TUNING_METHOD = "prompt_tuning"
```

Configuration:

```python
PROMPT_TUNING_NUM_VIRTUAL_TOKENS = 20
```

### 8. Prefix Tuning

Introduces trainable prefix parameters associated with the attention mechanism.

```python
FINE_TUNING_METHOD = "prefix_tuning"
```

Configuration:

```python
PREFIX_TUNING_NUM_VIRTUAL_TOKENS = 20

PREFIX_TUNING_PROJECTION = False
```

### 9. DoRA

Weight-Decomposed Low-Rank Adaptation separates weight magnitude and direction to improve parameter-efficient adaptation.

```python
FINE_TUNING_METHOD = "dora"
```

Configuration:

```python
DORA_R = 8

DORA_ALPHA = 16

DORA_DROPOUT = 0.05
```

### 10. Bottleneck Adapter Layers

Introduces custom trainable residual adapter modules after Transformer blocks.

Each adapter consists of:

- Down Projection
- GELU Activation
- Up Projection
- Residual Connection

```python
FINE_TUNING_METHOD = "adapter"
```

Configuration:

```python
ADAPTER_BOTTLENECK_SIZE = 64
```

### 11. BitFit

Freezes the model parameters and enables training for bias parameters.

```python
FINE_TUNING_METHOD = "bitfit"
```

The implementation checks whether trainable bias parameters are available in the selected model architecture.

### 12. IA3

Infused Adapter by Inhibiting and Amplifying Inner Activations introduces trainable scaling vectors into selected model modules.

```python
FINE_TUNING_METHOD = "ia3"
```

Target modules:

```python
[
    "k_proj",
    "v_proj",
    "down_proj"
]
```

---

## Training Configuration

The training configuration is defined in `train_sft3.py`.

| Parameter | Value |
|---|---:|
| Number of Epochs | 3 |
| Training Batch Size | 1 |
| Evaluation Batch Size | 1 |
| Gradient Accumulation Steps | 8 |
| Learning Rate | 2e-4 |
| Weight Decay | 0.01 |
| Warmup Ratio | 0.03 |
| Learning Rate Scheduler | Cosine |
| Logging Steps | 10 |
| Random Seed | 42 |
| Checkpoint Limit | 2 |
| Evaluation Strategy | Epoch |
| Save Strategy | Epoch |
| Best Model Metric | Evaluation Loss |
| Gradient Checkpointing | Enabled |
| FP16 | Enabled when CUDA is available |

The training process uses the Hugging Face `Trainer` API.

---

## Model Training Pipeline

The `train_sft3.py` program performs the following operations:

1. Loads the tokenizer.
2. Loads the processed training dataset.
3. Loads the processed validation dataset.
4. Converts Alpaca records into chat messages.
5. Tokenizes the conversations.
6. Creates training labels and attention masks.
7. Initializes the data collator.
8. Loads the pretrained Qwen model.
9. Configures the selected fine-tuning technique.
10. Displays total and trainable model parameters.
11. Initializes the training arguments.
12. Initializes the Hugging Face Trainer.
13. Starts model training.
14. Evaluates the fine-tuned model.
15. Saves the model and tokenizer.
16. Displays the final training summary.

---

## Installation

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Navigate to the Project Directory

```bash
cd pharma2-llm-finetuning
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Step 1: Prepare the Medical Dataset

Run:

```bash
python src/prepare_dataset.py
```

This downloads and processes the MedInstruct dataset.

The processed files are saved in:

```text
data/processed/
├── train.jsonl
└── validation.jsonl
```

### Step 2: Select the Fine-Tuning Method

Open:

```text
src/train_sft3.py
```

Configure the desired method:

```python
FINE_TUNING_METHOD = "lora"
```

Available methods:

```text
full
partial
freeze_layers
selected_layers
lora
qlora
prompt_tuning
prefix_tuning
dora
adapter
bitfit
ia3
```

### Step 3: Start Model Training

Run:

```bash
python src/train_sft3.py
```

The training program loads the processed datasets, initializes the selected fine-tuning method, performs training and evaluation, and saves the resulting model.

---

## Model Saving

The model saving directory is configured as:

```python
MODEL_SAVE_DIR = MODEL_DIR / "medical_sft_model"
```

The trained model and tokenizer are saved in:

```text
models/
└── medical_sft_model/
```

For the custom Bottleneck Adapter implementation, adapter weights are additionally saved as:

```text
medical_adapter_layers.pt
```

Training checkpoints and related output files are stored under:

```text
outputs/
```

---

## Evaluation

After training, the model is evaluated using:

```python
evaluation_results = trainer.evaluate()
```

The evaluation results are displayed in the terminal.

The configured best-model selection metric is:

```python
metric_for_best_model = "eval_loss"
```

The model is configured to load the best checkpoint at the end of training.

---

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Hugging Face Hub
- Hugging Face PEFT
- Accelerate
- BitsAndBytes
- Qwen2.5
- LoRA
- QLoRA
- DoRA
- Prompt Tuning
- Prefix Tuning
- IA3
- BitFit
- Bottleneck Adapters

---

## Repository Workflow

```text
MedInstruct Dataset
        |
        v
Dataset Downloading
        |
        v
Dataset Cleaning
        |
        v
Duplicate Removal
        |
        v
Train / Validation Split
        |
        v
JSONL Dataset Files
        |
        v
Tokenizer and Chat Template
        |
        v
Pretrained Qwen2.5-0.5B-Instruct
        |
        v
Fine-Tuning Method Selection
        |
        v
Model Training
        |
        v
Model Evaluation
        |
        v
Save Fine-Tuned Model
```

---

## Author

**Hasnain Altaf**

GitHub: [HasnainAltaf-DEV](https://github.com/HasnainAltaf-DEV)

---

## License

This repository contains the implementation code for the Medical Instruction Fine-Tuning project.

Dataset and pretrained model usage are subject to their respective licenses and terms of use.