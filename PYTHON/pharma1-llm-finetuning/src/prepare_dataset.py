# ============================================================
# PROJECT: MEDICAL LLM DATA PREPARATION
# DOMAIN: MEDICAL / BIOMEDICAL RESEARCH
# DATASET: MEDICAL SLM PRETRAINING DATASET
# SOURCE: HUGGING FACE
# PURPOSE: CONTINUED PRETRAINING DATA PREPARATION
# ============================================================


# STEP 1: IMPORT LIBRARIES

import re

from pathlib import Path
from datasets import load_dataset, Dataset


# PROJECT ROOT DIRECTORY

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

PROCESSED_DIR = DATA_DIR / "processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


print("\nProject Root:")
print(PROJECT_ROOT)


# STEP 2: LOAD MEDICAL DATASET FROM HUGGING FACE

print("\nLoading Medical Dataset...")

dataset = load_dataset(
    "Saminx22/medical_data_for_slm",
    split="train[:500]"
)

print("\nMedical Dataset Loaded Successfully!")


# STEP 3: INSPECT DATASET

print("\n========== DATASET INFORMATION ==========")

print(dataset)

print("\nColumn Names:")
print(dataset.column_names)

print("\nTotal Rows:")
print(len(dataset))

print("\nDataset Features:")
print(dataset.features)


# CHECK REQUIRED TEXT COLUMN

if "text" not in dataset.column_names:

    raise ValueError(
        "Dataset does not contain a 'text' column!"
    )


# STEP 4: READ FIRST FIVE RECORDS

print("\n========== FIRST FIVE RECORDS ==========")

for i in range(min(5, len(dataset))):

    print(f"\nRECORD {i + 1}")

    print("ID:", dataset[i].get("id", "N/A"))

    print("SOURCE:", dataset[i].get("source", "N/A"))

    print("TEXT:")
    print(dataset[i]["text"][:1000])


# STEP 5: TEXT CLEANING

def clean_text(example):

    text = example["text"]

    # Remove leading and trailing spaces
    text = text.strip()

    # Normalize multiple spaces, tabs and newlines
    text = re.sub(r"\s+", " ", text)

    return {
        "text": text
    }


print("\nCleaning Medical Text...")

cleaned_dataset = dataset.map(clean_text)

print("\nText Cleaning Completed!")


# STEP 6: REMOVE EMPTY RECORDS

cleaned_dataset = cleaned_dataset.filter(
    lambda example: len(example["text"]) > 0
)

print("\nEmpty Records Removed!")


# STEP 7: REMOVE VERY SHORT RECORDS

# Keep records containing at least 300 characters

cleaned_dataset = cleaned_dataset.filter(
    lambda example: len(example["text"]) >= 300
)

print("\nShort Records Removed!")


# STEP 8: REMOVE DUPLICATE RECORDS

unique_texts = set()

unique_rows = []

for example in cleaned_dataset:

    text = example["text"]

    if text not in unique_texts:

        unique_texts.add(text)

        unique_rows.append(example)


cleaned_dataset = Dataset.from_list(unique_rows)

print("\nDuplicate Records Removed!")


# STEP 9: INSPECT CLEANED MEDICAL DATA

print("\n========== CLEANED DATASET ==========")

print(cleaned_dataset)

print("\nRemaining Records:")
print(len(cleaned_dataset))


# STEP 10: CREATE TEXT CHUNKS

def create_chunks(text, max_words=200):

    words = text.split()

    chunks = []

    for start in range(0, len(words), max_words):

        chunk_words = words[start:start + max_words]

        chunk = " ".join(chunk_words)

        # Keep chunks containing at least 20 words
        if len(chunk_words) >= 20:

            chunks.append(chunk)

    return chunks


print("\nCreating Medical Text Chunks...")


# STEP 11: PROCESS EACH DOCUMENT SEPARATELY

rows = []

for example in cleaned_dataset:

    document_text = example["text"]

    document_id = example.get("id", "unknown")

    document_source = example.get("source", "unknown")

    chunks = create_chunks(
        document_text,
        max_words=200
    )

    for chunk in chunks:

        rows.append({
            "text": chunk,
            "document_id": document_id,
            "source": document_source
        })


print("\nMedical Text Chunking Completed!")


# STEP 12: CONVERT CHUNKS INTO HUGGING FACE DATASET

if rows:

    processed_dataset = Dataset.from_list(rows)

else:

    processed_dataset = Dataset.from_dict({
        "text": [],
        "document_id": [],
        "source": []
    })


print("\n========== PROCESSED DATASET ==========")

print(processed_dataset)

print("\nTotal Medical Chunks:")
print(len(processed_dataset))


# STEP 13: DISPLAY FIRST THREE CHUNKS

print("\n========== FIRST THREE MEDICAL CHUNKS ==========")

for i in range(min(3, len(processed_dataset))):

    print(f"\nCHUNK {i + 1}")

    print("DOCUMENT ID:")
    print(processed_dataset[i]["document_id"])

    print("SOURCE:")
    print(processed_dataset[i]["source"])

    print("TEXT:")
    print(processed_dataset[i]["text"])


# STEP 14: CHECK DATASET QUALITY

print("\n========== DATA QUALITY CHECKS ==========")


# Check empty chunks

empty_chunks = sum(
    1
    for row in processed_dataset
    if not row["text"].strip()
)

print("Empty Chunks:", empty_chunks)


# Check duplicate chunks

all_texts = processed_dataset["text"]

duplicate_chunks = len(all_texts) - len(set(all_texts))

print("Duplicate Chunks:", duplicate_chunks)


# Calculate average words per chunk

total_words = sum(
    len(row["text"].split())
    for row in processed_dataset
)

average_words = (
    total_words / max(len(processed_dataset), 1)
)

print(
    "Average Words Per Chunk:",
    round(average_words, 2)
)


# Check source information

print("\nMedical Data Sources:")

sources = set(processed_dataset["source"])

for source in sources:

    print("-", source)


# STEP 15: SAVE PROCESSED DATASET

output_path = PROCESSED_DIR / "medical_dataset"

processed_dataset.save_to_disk(
    str(output_path)
)

print("\nProcessed Medical Dataset Saved!")

print("Dataset Location:")
print(output_path)


# STEP 16: SAVE DATASET AS JSONL

jsonl_path = PROCESSED_DIR / "medical_dataset.jsonl"

processed_dataset.to_json(
    str(jsonl_path)
)

print("\nJSONL File Saved!")

print("JSONL Location:")
print(jsonl_path)


# STEP 17: FINAL PROJECT SUMMARY

print("\n============================================")

print("MEDICAL DATA PREPARATION COMPLETED!")

print("============================================")

print("Dataset: Saminx22/medical_data_for_slm")

print("Domain: Medical / Biomedical Research")

print("Original Records Loaded:", len(dataset))

print("Cleaned Records:", len(cleaned_dataset))

print("Final Medical Chunks:", len(processed_dataset))

print("Empty Chunks:", empty_chunks)

print("Duplicate Chunks:", duplicate_chunks)

print("Average Words Per Chunk:", round(average_words, 2))

print("\nSaved Dataset:")
print(output_path)

print("\nSaved JSONL:")
print(jsonl_path)

print("============================================")

print("\nNEXT STAGE: TOKENIZATION AND MODEL TRAINING")

print("============================================")