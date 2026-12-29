# ============================================================
# PROJECT: MEDICAL INSTRUCTION FINE-TUNING
# DATASET: MEDINSTRUCT
# FORMAT: ALPACA
# METHOD: SFT DATA PREPARATION
# SAMPLES: 500
# ============================================================


# 1. IMPORT LIBRARIES

import re
import shutil
from pathlib import Path

from datasets import load_dataset, Dataset
from huggingface_hub import hf_hub_download


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


DATASET_NAME = "casey-martin/MedInstruct"
DATASET_FILE = "data/MedInstruct-52k.json"

MAX_SAMPLES = 500
VALIDATION_SIZE = 0.10
RANDOM_SEED = 42


# ============================================================
# 3. DOWNLOAD DATASET
# ============================================================

print("\nDownloading Medical Dataset...")

dataset_file = hf_hub_download(
    repo_id=DATASET_NAME,
    filename=DATASET_FILE,
    repo_type="dataset"
)

# Keep a copy of original dataset in project

raw_file = RAW_DIR / Path(DATASET_FILE).name
shutil.copy2(dataset_file, raw_file)

print("Dataset Downloaded Successfully!")


# ============================================================
# 4. LOAD ONLY 500 RECORDS
# ============================================================

print("\nLoading 500 Records...")

stream_dataset = load_dataset(
    "json",
    data_files=str(dataset_file),
    split="train",
    streaming=True
)

records = list(stream_dataset.take(MAX_SAMPLES))

if not records:
    raise ValueError("Dataset contains no records.")

dataset = Dataset.from_list(records)

print("Loaded Records:", len(dataset))


# ============================================================
# 5. VERIFY ALPACA FORMAT
# ============================================================

required_columns = ["instruction", "input", "output"]

missing_columns = [
    column for column in required_columns
    if column not in dataset.column_names
]

if missing_columns:
    raise ValueError(f"Missing Alpaca columns: {missing_columns}")

print("Alpaca Format Verified!")


# ============================================================
# 6. CLEAN DATASET
# ============================================================

def clean_text(example):

    instruction = example["instruction"]
    input_text = example["input"]
    output = example["output"]

    # Handle missing or invalid values

    instruction = instruction if isinstance(instruction, str) else ""
    input_text = input_text if isinstance(input_text, str) else ""
    output = output if isinstance(output, str) else ""

    # Normalize whitespace

    instruction = re.sub(r"\s+", " ", instruction).strip()
    input_text = re.sub(r"\s+", " ", input_text).strip()
    output = re.sub(r"\s+", " ", output).strip()

    # Handle empty-input placeholders

    if input_text.lower() in ["<noinput>", "no input", "none", "null"]:
        input_text = ""

    return {
        "instruction": instruction,
        "input": input_text,
        "output": output
    }


dataset = dataset.map(clean_text)

print("Text Cleaning Completed!")


# ============================================================
# 7. REMOVE EMPTY RECORDS
# ============================================================

dataset = dataset.filter(
    lambda x:
    len(x["instruction"]) > 0
    and len(x["output"]) > 0
)

print("Empty Records Removed!")


# ============================================================
# 8. REMOVE DUPLICATE RECORDS
# ============================================================

unique_records = []
seen_records = set()

for example in dataset:

    record = (
        example["instruction"],
        example["input"],
        example["output"]
    )

    if record not in seen_records:

        seen_records.add(record)

        unique_records.append({
            "instruction": record[0],
            "input": record[1],
            "output": record[2]
        })


if not unique_records:
    raise ValueError("No valid records remain after cleaning.")

cleaned_dataset = Dataset.from_list(unique_records)

print("Duplicate Records Removed!")


# ============================================================
# 9. TRAIN / VALIDATION SPLIT
# ============================================================

dataset_split = cleaned_dataset.train_test_split(
    test_size=VALIDATION_SIZE,
    seed=RANDOM_SEED,
    shuffle=True
)

train_dataset = dataset_split["train"]
validation_dataset = dataset_split["test"]

print("\nDataset Split Completed!")


# ============================================================
# 10. DATA QUALITY CHECKS
# ============================================================

def check_quality(data):

    empty_instructions = 0
    empty_outputs = 0

    for example in data:

        if not example["instruction"].strip():
            empty_instructions += 1

        if not example["output"].strip():
            empty_outputs += 1

    return {
        "empty_instructions": empty_instructions,
        "empty_outputs": empty_outputs
    }


print("\nTraining Quality:")
print(check_quality(train_dataset))

print("\nValidation Quality:")
print(check_quality(validation_dataset))


# ============================================================
# 11. SAVE PROCESSED DATASETS
# ============================================================

train_dataset.to_json(
    str(PROCESSED_DIR / "train.jsonl"),
    orient="records",
    lines=True,
    force_ascii=False
)

validation_dataset.to_json(
    str(PROCESSED_DIR / "validation.jsonl"),
    orient="records",
    lines=True,
    force_ascii=False
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n====================================")
print("MEDICAL SFT DATA PREPARATION DONE")
print("====================================")

print("Dataset:", DATASET_NAME)
print("Records Loaded:", len(dataset))
print("Records After Cleaning:", len(cleaned_dataset))

print("Training Records:", len(train_dataset))
print("Validation Records:", len(validation_dataset))

print("\nSaved Files:")
print("train.jsonl")
print("validation.jsonl")

print("\nNEXT STEP: SFT + LoRA TRAINING")