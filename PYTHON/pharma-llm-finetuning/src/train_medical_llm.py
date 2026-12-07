# ============================================================
# PROJECT: MEDICAL LLM TRAINING
# DOMAIN: MEDICAL / BIOMEDICAL RESEARCH
# MODEL: QWEN2.5-0.5B BASE
# TRAINING: CONTINUED PRETRAINING (DAPT)
# OBJECTIVE: CAUSAL LANGUAGE MODELING
# TECHNIQUE: LoRA
# FRAMEWORK: HUGGING FACE TRANSFORMERS + PEFT
# ============================================================


# STEP 1: IMPORT LIBRARIES

import torch

from pathlib import Path

from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)


# STEP 2: PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "data/processed/medical_dataset"

OUTPUT_DIR = PROJECT_ROOT / "outputs/medical_llm_training"

MODEL_DIR = PROJECT_ROOT / "models/medical_llm_lora"


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# STEP 3: SELECT MODEL

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

print("\nSelected Model:", MODEL_NAME)

print("CUDA Available:", torch.cuda.is_available())


# STEP 4: LOAD PROCESSED MEDICAL DATASET

print("\nLoading Medical Dataset...")

dataset = load_from_disk(
    str(DATASET_PATH)
)

print("\nDataset Loaded Successfully!")

print(dataset)

print("Total Medical Chunks:", len(dataset))


# STEP 5: CHECK DATASET

if len(dataset) < 2:

    raise ValueError(
        "Dataset must contain at least two records."
    )

if "text" not in dataset.column_names:

    raise ValueError(
        "Dataset must contain a text column."
    )


# STEP 6: SPLIT DATASET

print("\nSplitting Dataset...")

dataset = dataset.train_test_split(
    test_size=0.1,
    seed=42
)

train_dataset = dataset["train"]

eval_dataset = dataset["test"]

print("Training Records:", len(train_dataset))

print("Validation Records:", len(eval_dataset))


# STEP 7: LOAD TOKENIZER

print("\nLoading Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token

print("\nTokenizer Loaded Successfully!")


# STEP 8: TOKENIZATION

print("\nTokenizing Medical Dataset...")


def tokenize_function(example):

    texts = [
        text + tokenizer.eos_token
        for text in example["text"]
    ]

    return tokenizer(
        texts,
        truncation=False
    )


train_tokenized = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=train_dataset.column_names
)


eval_tokenized = eval_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=eval_dataset.column_names
)


print("\nTokenization Completed!")


# STEP 9: SEQUENCE PACKING

BLOCK_SIZE = 512

print("\nPacking Token Sequences...")


def group_texts(examples):

    concatenated = {
        key: sum(examples[key], [])
        for key in examples.keys()
    }

    total_length = len(
        concatenated["input_ids"]
    )

    total_length = (
        total_length // BLOCK_SIZE
    ) * BLOCK_SIZE

    result = {
        key: [
            values[i:i + BLOCK_SIZE]
            for i in range(
                0,
                total_length,
                BLOCK_SIZE
            )
        ]
        for key, values in concatenated.items()
    }

    return result


train_dataset = train_tokenized.map(
    group_texts,
    batched=True
)

eval_dataset = eval_tokenized.map(
    group_texts,
    batched=True
)


if len(train_dataset) == 0 or len(eval_dataset) == 0:

    raise ValueError(
        "Not enough tokens to create training and validation blocks."
    )


print("Training Blocks:", len(train_dataset))

print("Validation Blocks:", len(eval_dataset))


# STEP 10: LOAD BASE MODEL

print("\nLoading Qwen Base Model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME
)

model.config.use_cache = False

print("\nBase Model Loaded Successfully!")


# STEP 11: CONFIGURE LoRA

print("\nConfiguring LoRA...")


lora_config = LoraConfig(

    task_type=TaskType.CAUSAL_LM,

    r=8,

    lora_alpha=16,

    lora_dropout=0.05,

    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]

)


model = get_peft_model(
    model,
    lora_config
)


print("\nLoRA Configuration Completed!")

model.print_trainable_parameters()


# STEP 12: DATA COLLATOR

data_collator = DataCollatorForLanguageModeling(

    tokenizer=tokenizer,

    mlm=False

)


# STEP 13: TRAINING CONFIGURATION

training_args = TrainingArguments(

    output_dir=str(OUTPUT_DIR),

    num_train_epochs=3,

    per_device_train_batch_size=1,

    per_device_eval_batch_size=1,

    gradient_accumulation_steps=8,

    learning_rate=2e-4,

    weight_decay=0.01,

    warmup_ratio=0.03,

    lr_scheduler_type="cosine",

    logging_steps=10,

    eval_strategy="epoch",

    save_strategy="epoch",

    save_total_limit=2,

    load_best_model_at_end=True,

    metric_for_best_model="eval_loss",

    greater_is_better=False,

    fp16=torch.cuda.is_available(),

    gradient_checkpointing=True,

    report_to="none"

)


# STEP 14: INITIALIZE TRAINER

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=eval_dataset,

    data_collator=data_collator,

    processing_class=tokenizer

)


print("\nTrainer Initialized Successfully!")


# STEP 15: START TRAINING

print("\n================================")

print("MEDICAL LLM TRAINING STARTED")

print("================================")


trainer.train()


# STEP 16: EVALUATE MODEL

print("\nEvaluating Medical LLM...")

evaluation_results = trainer.evaluate()

print("\nEvaluation Results:")

print(evaluation_results)


# STEP 17: SAVE TRAINED LoRA MODEL

print("\nSaving Trained Model...")


trainer.save_model(
    str(MODEL_DIR)
)

tokenizer.save_pretrained(
    str(MODEL_DIR)
)


print("\nMedical LoRA Model Saved Successfully!")


# STEP 18: FINAL SUMMARY

print("\n================================")

print("MEDICAL LLM TRAINING COMPLETED!")

print("================================")

print("Base Model:", MODEL_NAME)

print("Training Technique: LoRA")

print("Training Objective: Causal Language Modeling")

print("Training Records:", len(train_dataset))

print("Validation Records:", len(eval_dataset))

print("Evaluation Results:", evaluation_results)

print("\nModel Location:")

print(MODEL_DIR)

print("\nTraining Checkpoints:")

print(OUTPUT_DIR)

print("================================")