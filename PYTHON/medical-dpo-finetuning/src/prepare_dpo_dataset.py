from pathlib import Path
import json

from datasets import load_dataset, Dataset


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. DATASET CONFIGURATION
# ==========================================

DATASET_NAME = "FrancoisFormation/project14-dpo"

SPLIT = "train"

MAX_SAMPLES = 100

VALIDATION_SIZE = 0.20

RANDOM_SEED = 42

REQUIRED_COLUMNS = [
    "prompt",
    "chosen",
    "rejected"
]


# ==========================================
# 3. OUTPUT FILE PATHS
# ==========================================

RAW_DATA_PATH = RAW_DIR / "medical_dpo_dataset.jsonl"

TRAIN_DATA_PATH = PROCESSED_DIR / "train.jsonl"

VALIDATION_DATA_PATH = PROCESSED_DIR / "validation.jsonl"


# ==========================================
# 4. LOAD DATASET FROM HUGGING FACE
# ==========================================

def load_medical_dataset():

    print("\nLoading Medical DPO Dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        split=SPLIT,
        streaming=True
    )

    print("Dataset loaded successfully!")

    return dataset


# ==========================================
# 5. SELECT A SMALL SAMPLE
# ==========================================

def select_samples(dataset):

    print("\nSelecting dataset samples...")

    dataset = dataset.shuffle(
        seed=RANDOM_SEED,
        buffer_size=1000
    )

    samples = list(
        dataset.take(MAX_SAMPLES)
    )

    print(f"Selected samples: {len(samples)}")

    return samples


# ==========================================
# 6. INSPECT DATASET STRUCTURE
# ==========================================

def inspect_dataset(samples):

    if not samples:
        raise ValueError("Dataset contains no samples.")

    print("\nAvailable Dataset Columns:")

    print(list(samples[0].keys()))

    print("\nFirst Dataset Example:")

    print(json.dumps(
        samples[0],
        indent=4,
        ensure_ascii=False
    ))


# ==========================================
# 7. SAVE RAW SAMPLES
# ==========================================

def save_raw_dataset(samples):

    print("\nSaving raw dataset samples...")

    with open(RAW_DATA_PATH, "w", encoding="utf-8") as file:

        for sample in samples:

            file.write(
                json.dumps(sample, ensure_ascii=False) + "\n"
            )

    print(f"Raw dataset saved: {RAW_DATA_PATH}")


# ==========================================
# 8. VALIDATE REQUIRED COLUMNS
# ==========================================

def validate_columns(samples):

    available_columns = set(samples[0].keys())

    missing_columns = (
        set(REQUIRED_COLUMNS) - available_columns
    )

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("\nRequired columns validated successfully.")


# ==========================================
# 9. CLEAN TEXT VALUES
# ==========================================

def clean_text(value):

    if not isinstance(value, str):
        return ""

    return " ".join(value.split())


# ==========================================
# 10. CLEAN AND VALIDATE PREFERENCE PAIRS
# ==========================================

def clean_dataset(samples):

    print("\nCleaning dataset...")

    cleaned_samples = []

    seen_pairs = set()

    for sample in samples:

        prompt = clean_text(sample["prompt"])

        chosen = clean_text(sample["chosen"])

        rejected = clean_text(sample["rejected"])

        # Remove missing or empty values.
        if not prompt or not chosen or not rejected:
            continue

        # Chosen and rejected must be different.
        if chosen == rejected:
            continue

        # Remove duplicate preference pairs.
        pair = (prompt, chosen, rejected)

        if pair in seen_pairs:
            continue

        seen_pairs.add(pair)

        cleaned_samples.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected
        })

    print(f"Original selected samples: {len(samples)}")

    print(f"Cleaned samples: {len(cleaned_samples)}")

    print(
        f"Removed samples: "
        f"{len(samples) - len(cleaned_samples)}"
    )

    if len(cleaned_samples) < 2:

        raise ValueError(
            "Not enough valid samples for dataset splitting."
        )

    return Dataset.from_list(cleaned_samples)


# ==========================================
# 11. SPLIT DATASET
# ==========================================

def split_dataset(dataset):

    print("\nSplitting dataset...")

    dataset_split = dataset.train_test_split(
        test_size=VALIDATION_SIZE,
        seed=RANDOM_SEED,
        shuffle=True
    )

    train_dataset = dataset_split["train"]

    validation_dataset = dataset_split["test"]

    print(f"Training samples: {len(train_dataset)}")

    print(f"Validation samples: {len(validation_dataset)}")

    return train_dataset, validation_dataset


# ==========================================
# 12. SAVE PROCESSED DATASETS
# ==========================================

def save_dataset(dataset, file_path):

    dataset.to_json(
        str(file_path),
        orient="records",
        lines=True,
        force_ascii=False
    )

    print(f"Dataset saved: {file_path}")


# ==========================================
# 13. MAIN EXECUTION PIPELINE
# ==========================================

def main():

    print("\n========== MEDICAL DPO DATA PREPARATION ==========")

    # Load dataset.
    dataset = load_medical_dataset()

    # Select limited samples.
    samples = select_samples(dataset)

    # Inspect dataset.
    inspect_dataset(samples)

    # Save original selected samples.
    save_raw_dataset(samples)

    # Validate required columns.
    validate_columns(samples)

    # Clean and validate preference pairs.
    cleaned_dataset = clean_dataset(samples)

    # Split into training and validation.
    train_dataset, validation_dataset = split_dataset(
        cleaned_dataset
    )

    # Save processed datasets.
    save_dataset(train_dataset, TRAIN_DATA_PATH)

    save_dataset(validation_dataset, VALIDATION_DATA_PATH)

    print("\n========== DATA PREPARATION COMPLETED ==========")

    print(f"Final training samples: {len(train_dataset)}")

    print(f"Final validation samples: {len(validation_dataset)}")


# ==========================================
# 14. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()