"""
Medical DPO Fine-Tuning
-----------------------
A complete, local-project training script using Hugging Face Transformers + TRL.

Expected project structure:
medical-dpo-finetuning/
├── data/
│   └── processed/
│       ├── train.jsonl
│       └── validation.jsonl
├── models/
│   └── medical_sft_model/       # A locally saved SFT model checkpoint
├── outputs/
│   └── medical_dpo_model/
└── src/
    └── train_medical_dpo.py

Dataset format (one JSON object per line):
{"prompt": "...", "chosen": "...", "rejected": "..."}

This script is provided for learning and adaptation. It is not configured
to run comfortably on a 4 GB RAM laptop. Full fine-tuning a 0.5B model
normally requires substantially more memory. Review the configuration
and available hardware before running a real training job.
"""

from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# __file__ is the path of this Python file.
# parent gives the src directory; parent.parent gives project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
VALIDATION_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "validation.jsonl"

SFT_MODEL_PATH = PROJECT_ROOT / "models" / "medical_sft_model"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "medical_dpo_model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MODEL AND TRAINING CONFIGURATION
# ============================================================

# DPO starts from an instruction-tuned SFT checkpoint.
MODEL_PATH = str(SFT_MODEL_PATH)

# Sequence-length limits used by the DPO trainer.
MAX_LENGTH = 512
MAX_PROMPT_LENGTH = 256

# Training hyperparameters.
NUM_TRAIN_EPOCHS = 3
PER_DEVICE_TRAIN_BATCH_SIZE = 1
PER_DEVICE_EVAL_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8

LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.03
BETA = 0.1

LOGGING_STEPS = 10
RANDOM_SEED = 42
SAVE_TOTAL_LIMIT = 2


# ============================================================
# 3. LOAD AND VALIDATE PREFERENCE DATASETS
# ============================================================

def load_preference_datasets():
    """Load the prepared JSONL train and validation preference pairs."""

    print("\nLoading DPO preference datasets...")

    if not TRAIN_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Training dataset was not found: {TRAIN_DATA_PATH}"
        )

    if not VALIDATION_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Validation dataset was not found: {VALIDATION_DATA_PATH}"
        )

    # The JSON loader reads each JSONL line as one dataset record.
    train_dataset = load_dataset(
        "json",
        data_files=str(TRAIN_DATA_PATH),
        split="train"
    )

    validation_dataset = load_dataset(
        "json",
        data_files=str(VALIDATION_DATA_PATH),
        split="train"
    )

    required_columns = {"prompt", "chosen", "rejected"}

    for dataset_name, dataset in (
        ("training", train_dataset),
        ("validation", validation_dataset)
    ):
        available_columns = set(dataset.column_names)
        missing_columns = required_columns - available_columns

        if missing_columns:
            raise ValueError(
                f"{dataset_name} dataset is missing columns: {missing_columns}"
            )

        if len(dataset) == 0:
            raise ValueError(f"{dataset_name} dataset is empty.")

    print(f"Training examples: {len(train_dataset)}")
    print(f"Validation examples: {len(validation_dataset)}")

    return train_dataset, validation_dataset


# ============================================================
# 4. LOAD THE TOKENIZER
# ============================================================

def load_model_tokenizer():
    """Load the tokenizer belonging to the local SFT checkpoint."""

    print("\nLoading tokenizer...")

    if not SFT_MODEL_PATH.is_dir():
        raise FileNotFoundError(
            "The local SFT model directory does not exist: "
            f"{SFT_MODEL_PATH}\n"
            "Save or copy your completed SFT checkpoint into this directory first."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        use_fast=True
    )

    # DPOTrainer batches preference examples together.
    # Left padding aligns the final tokens of differently sized sequences.
    tokenizer.padding_side = "left"

    # Some tokenizers do not define a separate padding token.
    # In that case, reuse the end-of-sequence token.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Tokenizer loaded successfully.")

    return tokenizer


# ============================================================
# 5. LOAD THE SFT POLICY MODEL
# ============================================================

def load_policy_model(tokenizer):
    """Load the SFT model whose parameters DPO will optimize."""

    print("\nLoading policy model...")

    # This is ordinary full-parameter fine-tuning:
    # the model is not quantized and no PEFT adapter is attached here.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float32
    )

    # Keep model and tokenizer padding configuration consistent.
    model.config.pad_token_id = tokenizer.pad_token_id

    # Gradient checkpointing saves activation memory during training.
    # use_cache must be disabled when gradient checkpointing is enabled.
    model.config.use_cache = False

    print("Policy model loaded successfully.")

    return model


# ============================================================
# 6. CONFIGURE DPO TRAINING
# ============================================================

def create_dpo_training_arguments():
    """Define the DPO objective and the standard Trainer settings."""

    print("\nConfiguring DPO training arguments...")

    training_args = DPOConfig(
        # Where checkpoints and the final trainer output are written.
        output_dir=str(OUTPUT_DIR),

        # Core DPO objective.
        beta=BETA,
        loss_type="sigmoid",

        # Preference-pair sequence limits.
        max_length=MAX_LENGTH,
        max_prompt_length=MAX_PROMPT_LENGTH,

        # Training schedule.
        num_train_epochs=NUM_TRAIN_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        optim="adamw_torch",

        # Batch and gradient settings.
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        max_grad_norm=1.0,

        # Evaluation and checkpoint saving.
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Reproducibility and local execution settings.
        seed=RANDOM_SEED,
        data_seed=RANDOM_SEED,
        report_to="none",
        remove_unused_columns=False,

        # Memory-related settings.
        # Mixed precision is disabled for broad CPU compatibility.
        fp16=False,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        # Pass model-loading options through DPOConfig.
        model_init_kwargs={"torch_dtype": torch.float32},
    )

    return training_args


# ============================================================
# 7. CREATE THE DPO TRAINER
# ============================================================

def create_dpo_trainer(
    model,
    tokenizer,
    train_dataset,
    validation_dataset,
    training_args
):
    """Connect the policy model, reference policy, data, and DPO objective."""

    print("\nCreating DPO trainer...")

    trainer = DPOTrainer(
        model=model,

        # None tells TRL to use the initial policy as the reference policy.
        # The reference policy is used for comparison and is not optimized.
        ref_model=None,

        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
    )

    print("DPO trainer created successfully.")

    return trainer


# ============================================================
# 8. RUN DPO FINE-TUNING
# ============================================================

def train_dpo_model(trainer):
    """Run the optimization loop and save the resulting model."""

    print("\nStarting DPO fine-tuning...")

    train_result = trainer.train()

    print("\nDPO training completed.")

    # Save the trained model and tokenizer to the output directory.
    trainer.save_model(str(OUTPUT_DIR))
    trainer.processing_class.save_pretrained(str(OUTPUT_DIR))

    # Save training metrics for later inspection.
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    print(f"\nDPO model saved to: {OUTPUT_DIR}")


# ============================================================
# 9. EVALUATE THE TRAINED MODEL
# ============================================================

def evaluate_dpo_model(trainer):
    """Evaluate the trained policy on the held-out validation dataset."""

    print("\nEvaluating DPO model...")

    evaluation_metrics = trainer.evaluate()

    trainer.log_metrics("eval", evaluation_metrics)
    trainer.save_metrics("eval", evaluation_metrics)

    print("\nEvaluation completed.")

    return evaluation_metrics


# ============================================================
# 10. MAIN TRAINING PIPELINE
# ============================================================

def main():

    print("\n========== MEDICAL DPO FINE-TUNING ==========")

    # Step 1: Load train and validation preference pairs.
    train_dataset, validation_dataset = load_preference_datasets()

    # Step 2: Load the tokenizer associated with the SFT checkpoint.
    tokenizer = load_model_tokenizer()

    # Step 3: Load the SFT model that will become the trainable policy.
    policy_model = load_policy_model(tokenizer)

    # Step 4: Configure DPO loss and training hyperparameters.
    training_args = create_dpo_training_arguments()

    # Step 5: Build the TRL DPOTrainer.
    trainer = create_dpo_trainer(
        model=policy_model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        training_args=training_args
    )

    # Step 6: Optimize the policy using preference pairs.
    train_dpo_model(trainer)

    # Step 7: Evaluate the resulting policy.
    evaluate_dpo_model(trainer)

    print("\n========== MEDICAL DPO PIPELINE FINISHED ==========")


# ============================================================
# 11. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
