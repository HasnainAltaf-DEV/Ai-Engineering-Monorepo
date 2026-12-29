# Medical DPO Fine-Tuning

A hands-on project to understand and implement Direct Preference Optimization (DPO) for a medical language model.

The project starts with an existing Supervised Fine-Tuned (SFT) model and uses preference pairs to improve how the model distinguishes between preferred and rejected responses.

The implementation uses Hugging Face Transformers, TRL, and Datasets.

## Project Overview

Direct Preference Optimization (DPO) is a preference-based fine-tuning method.

Instead of training the model using only instruction-response examples, DPO uses preference pairs containing:

- Prompt: The input question or instruction.
- Chosen: The preferred response.
- Rejected: The less-preferred response.

DPO trains the policy model to prefer the chosen response over the rejected response while using the reference model as a baseline.

## Learning Objectives

- Understand preference-based fine-tuning.
- Prepare a DPO dataset.
- Understand policy and reference models.
- Calculate sequence log probabilities.
- Understand the DPO objective and sigmoid loss.
- Understand the role of beta.
- Configure DPO training using TRL.
- Evaluate and save the fine-tuned model.

## Dataset

**Dataset:** `FrancoisFormation/project14-dpo`

The project uses the following preference fields:

| Column | Description |
|---|---|
| prompt | Input question or instruction |
| chosen | Preferred response |
| rejected | Less-preferred response |

For practice, the dataset preparation script selects a maximum of 100 samples.

The selected samples are cleaned and divided into training and validation sets.

**Dataset split:**

- Training: 80%
- Validation: 20%
- Random seed: 42

Note: Preference labels represent dataset-provided preferences. They do not independently establish medical accuracy or clinical safety.

## Project Structure

```text
medical-dpo-finetuning/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── medical_dpo_dataset.jsonl
│   │
│   └── processed/
│       ├── train.jsonl
│       └── validation.jsonl
│
├── models/
│   └── medical_sft_model/
│
├── outputs/
│   └── medical_dpo_model/
│
└── src/
    ├── prepare_dpo_dataset.py
    └── train_medical_dpo.py
```

### Directory Description

**data/raw/**

Stores the selected raw preference dataset.

**data/processed/**

Contains the cleaned training and validation datasets.

**models/medical_sft_model/**

Contains the pre-trained SFT checkpoint used as the starting point for DPO.

**outputs/medical_dpo_model/**

Stores DPO checkpoints and the final trained model.

**src/prepare_dpo_dataset.py**

Handles dataset loading, inspection, cleaning, validation, splitting, and saving.

**src/train_medical_dpo.py**

Contains the DPO workflow, including model loading, training configuration, trainer creation, training, and evaluation.

## DPO Training Workflow

The training process follows these steps:

1. Load the training and validation preference datasets.
2. Load the tokenizer.
3. Load the SFT model as the policy model.
4. Configure DPO training arguments.
5. Initialize the DPO trainer.
6. Calculate policy and reference log probabilities.
7. Calculate the DPO loss.
8. Backpropagate gradients and update trainable policy parameters.
9. Evaluate the trained model.
10. Save the resulting model and tokenizer.

## DPO Mathematical Objective

DPO compares the relative log probabilities of chosen and rejected responses under the policy and reference models.

The objective is:

\[
z = \beta [
(\log \pi_\theta(y_w|x)-\log \pi_{ref}(y_w|x))
-
(\log \pi_\theta(y_l|x)-\log \pi_{ref}(y_l|x))
]
\]

The sigmoid DPO loss is:

\[
L_{DPO}=-\log(\sigma(z))
\]

Where:

- \(\pi_\theta\): Policy model.
- \(\pi_{ref}\): Reference model.
- \(y_w\): Chosen response.
- \(y_l\): Rejected response.
- \(\beta\): Controls the strength of reference-model anchoring.
- \(\sigma\): Sigmoid function.

## Training Configuration

The practice configuration includes:

| Parameter | Value |
|---|---:|
| Model | Qwen2.5-0.5B-Instruct SFT checkpoint |
| Maximum sequence length | 512 |
| Maximum prompt length | 256 |
| Epochs | 3 |
| Training batch size | 1 |
| Evaluation batch size | 1 |
| Gradient accumulation | 8 |
| Learning rate | 5e-6 |
| Weight decay | 0.01 |
| Warmup ratio | 0.03 |
| Beta | 0.1 |
| Loss type | Sigmoid |
| Optimizer | AdamW |
| Scheduler | Cosine |
| Random seed | 42 |

These are practice settings, not evidence that training has been completed.

## Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

```bash
cd medical-dpo-finetuning
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Run:

```bash
python src/prepare_dpo_dataset.py
```

This script:

- Loads the Hugging Face dataset.
- Selects up to 100 samples.
- Inspects the dataset structure.
- Saves the selected raw samples.
- Validates required columns.
- Removes empty and duplicate preference pairs.
- Creates training and validation splits.
- Saves the processed datasets.

## Model Training

Before training, make sure the SFT checkpoint exists at:

```text
models/medical_sft_model/
```

Then run:

```bash
python src/train_medical_dpo.py
```

The script initializes the DPO trainer, performs training, evaluates the model, and saves the output.

## Illustrative DPO Calculation

The following is a manually calculated example using one preference pair.

**Prompt:**

What are common symptoms of dehydration?

**Chosen:**

Common symptoms include thirst, dry mouth and dizziness.

**Rejected:**

Dehydration has no symptoms.

### Example Log Probabilities

| Model | Chosen | Rejected |
|---|---:|---:|
| Policy | -1.137 | -1.547 |
| Reference | -2.000 | -2.500 |

### Step 1: Chosen Difference

\[
-1.137 - (-2.000) = 0.863
\]

### Step 2: Rejected Difference

\[
-1.547 - (-2.500) = 0.953
\]

### Step 3: Preference Margin

\[
z = 0.863 - 0.953
\]

\[
z = -0.090
\]

### Step 4: Apply Beta

\[
0.1 \times (-0.090) = -0.009
\]

### Step 5: Apply Sigmoid

\[
\sigma(-0.009) \approx 0.49775
\]

### Step 6: Calculate DPO Loss

\[
Loss = -\log(0.49775)
\]

\[
\boxed{Loss \approx 0.69765}
\]

**Interpretation:**

The negative preference margin indicates that the policy model does not yet have the desired relative preference for the chosen response compared with the reference model.

The DPO objective attempts to reduce this loss during training.

These numbers are illustrative calculations, not actual outputs from Qwen or a completed training run.

## Validation and Training Results

After an actual training run, the trainer can report metrics such as:

- Training loss
- Evaluation loss
- Training runtime
- Samples per second
- Training steps

The actual values depend on the model checkpoint, dataset, hardware, and training configuration.

No actual training metrics are reported in this repository until a training run has been completed.

## Important Notes

- DPO requires a suitable SFT checkpoint.
- The SFT model must be compatible with the tokenizer and training setup.
- Reference-model behavior depends on the TRL and PEFT configuration.
- Training on a small dataset is intended for experimentation and learning.
- Medical preference optimization does not guarantee clinically correct or safe responses.
- Model outputs require appropriate medical evaluation before any real-world use.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Hugging Face TRL
- PEFT
- Accelerate

## License

This project is intended for educational and experimental purposes.