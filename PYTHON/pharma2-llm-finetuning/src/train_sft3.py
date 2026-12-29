# ============================================================
# PROJECT: MEDICAL INSTRUCTION FINE-TUNING
# TASK: SUPERVISED FINE-TUNING (SFT)
# BASE MODEL: QWEN 2.5 - 0.5B INSTRUCT
#
# TECHNIQUES:
# 1. Full Fine-Tuning
# 2. Partial Fine-Tuning
# 3. Freeze Layers
# 4. Train Selected Layers
# 5. LoRA
# 6. QLoRA
# 7. Prompt Tuning
# 8. Prefix Tuning
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
from pathlib import Path

import torch
import torch.nn as nn

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer
)

from peft import (
    LoraConfig,
    PromptTuningConfig,
    PrefixTuningConfig,
    IA3Config,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training
)


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODEL_SAVE_DIR = MODEL_DIR / "medical_sft_model"


# Create project directories

MODEL_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. MODEL CONFIGURATION
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

MAX_LENGTH = 512

MODEL_REVISION = "main"


# ============================================================
# 4. SELECT FINE-TUNING TECHNIQUE
# ============================================================

# Available methods:
#
# full
# partial
# freeze_layers
# selected_layers
# lora
# qlora
# prompt_tuning
# prefix_tuning
# dora
# adapter
# bitfit
# ia3

FINE_TUNING_METHOD = "lora"


# Number of final transformer layers to train
# in Partial Fine-Tuning.

LAST_N_LAYERS = 4


# Transformer layers to freeze in Freeze Layers method.

FROZEN_LAYER_INDICES = list(range(12))


# Transformer layers to train in Selected Layers method.

SELECTED_LAYER_INDICES = [20, 21, 22, 23]


# ============================================================
# 5. TRAINING CONFIGURATION
# ============================================================

NUM_EPOCHS = 3

BATCH_SIZE = 1

GRADIENT_ACCUMULATION_STEPS = 8

LEARNING_RATE = 2e-4

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.03

LOGGING_STEPS = 10

SAVE_TOTAL_LIMIT = 2

RANDOM_SEED = 42


# ============================================================
# 6. LoRA CONFIGURATION
# ============================================================

LORA_R = 8

LORA_ALPHA = 16

LORA_DROPOUT = 0.05

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]


# ============================================================
# 7. QLoRA CONFIGURATION
# ============================================================

USE_4BIT = True

BNB_4BIT_QUANT_TYPE = "nf4"

BNB_4BIT_COMPUTE_DTYPE = torch.float16

BNB_4BIT_DOUBLE_QUANT = True


# ============================================================
# 7A. PROMPT TUNING CONFIGURATION
# ============================================================

PROMPT_TUNING_NUM_VIRTUAL_TOKENS = 20


# ============================================================
# 7B. PREFIX TUNING CONFIGURATION
# ============================================================

PREFIX_TUNING_NUM_VIRTUAL_TOKENS = 20

PREFIX_TUNING_PROJECTION = False


# ============================================================
# 7C. ADDITIONAL PEFT CONFIGURATION
# ============================================================

# DoRA uses the LoRA rank/alpha/dropout/target-module settings.
DORA_R = 8
DORA_ALPHA = 16
DORA_DROPOUT = 0.05

# Bottleneck size for the custom residual Adapter Layers.
ADAPTER_BOTTLENECK_SIZE = 64


# ============================================================
# 8. LOAD TOKENIZER
# ============================================================

print("\nLoading Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    revision=MODEL_REVISION
)

# Set padding token

if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"


print("Tokenizer Loaded Successfully!")


# ============================================================
# 9. LOAD TRAINING AND VALIDATION DATASETS
# ============================================================

print("\nLoading Medical SFT Dataset...")


train_dataset = load_dataset(
    "json",
    data_files=str(PROCESSED_DIR / "train.jsonl"),
    split="train"
)


validation_dataset = load_dataset(
    "json",
    data_files=str(PROCESSED_DIR / "validation.jsonl"),
    split="train"
)


print("Training Records:", len(train_dataset))

print("Validation Records:", len(validation_dataset))


# ============================================================
# 10. PREPARE ALPACA DATASET FOR CHAT FORMAT
# ============================================================

def create_messages(example):

    instruction = example["instruction"]

    input_text = example["input"]

    output = example["output"]


    # Construct user message

    if input_text.strip():

        user_message = (
            f"{instruction}\n\n"
            f"Additional Information:\n{input_text}"
        )

    else:

        user_message = instruction


    # Create conversation

    messages = [

        {
            "role": "user",
            "content": user_message
        },

        {
            "role": "assistant",
            "content": output
        }

    ]

    return messages


# ============================================================
# 11. TOKENIZATION AND LABEL PREPARATION
# ============================================================

def tokenize_example(example):

    messages = create_messages(example)


    # Create prompt tokens without assistant answer

    prompt_messages = messages[:-1]


    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True
    )


    # Tokenize complete conversation

    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True
    )


    # Truncate sequences

    input_ids = full_ids[:MAX_LENGTH]

    attention_mask = [1] * len(input_ids)


    # Create labels

    labels = input_ids.copy()


    # Ignore user prompt tokens during loss calculation

    prompt_length = min(len(prompt_ids), len(labels))

    labels[:prompt_length] = [-100] * prompt_length


    return {

        "input_ids": input_ids,

        "attention_mask": attention_mask,

        "labels": labels

    }


print("\nTokenizing Training Dataset...")


train_dataset = train_dataset.map(
    tokenize_example,
    remove_columns=train_dataset.column_names
)


print("\nTokenizing Validation Dataset...")


validation_dataset = validation_dataset.map(
    tokenize_example,
    remove_columns=validation_dataset.column_names
)


# ============================================================
# 12. DATA COLLATOR
# ============================================================

data_collator = DataCollatorForSeq2Seq(

    tokenizer=tokenizer,

    padding=True,

    label_pad_token_id=-100,

    return_tensors="pt"

)


# ============================================================
# 13. MODEL LOADING FUNCTION
# ============================================================

def load_base_model(method):

    print("\nLoading Pretrained Model...")


    # --------------------------------------------------------
    # QLoRA: 4-bit Quantization Configuration
    # --------------------------------------------------------

    if method == "qlora":

        quantization_config = BitsAndBytesConfig(

            load_in_4bit=USE_4BIT,

            bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,

            bnb_4bit_compute_dtype=BNB_4BIT_COMPUTE_DTYPE,

            bnb_4bit_use_double_quant=BNB_4BIT_DOUBLE_QUANT

        )


        model = AutoModelForCausalLM.from_pretrained(

            MODEL_NAME,

            revision=MODEL_REVISION,

            quantization_config=quantization_config,

            device_map="auto"

        )


        # Prepare quantized model for LoRA training

        model = prepare_model_for_kbit_training(model)


    # --------------------------------------------------------
    # Other Fine-Tuning Methods
    # --------------------------------------------------------

    else:

        model = AutoModelForCausalLM.from_pretrained(

            MODEL_NAME,

            revision=MODEL_REVISION

        )


    # Disable cache during training

    model.config.use_cache = False


    print("Pretrained Model Loaded Successfully!")

    return model


# ============================================================
# 14. ACCESS TRANSFORMER LAYERS
# ============================================================

def get_transformer_layers(model):

    # Qwen2.5 model transformer blocks

    return model.model.layers


# ============================================================
# 15. DISPLAY MODEL PARAMETERS
# ============================================================

def show_trainable_parameters(model):

    trainable_parameters = 0

    total_parameters = 0


    for parameter in model.parameters():

        total_parameters += parameter.numel()

        if parameter.requires_grad:

            trainable_parameters += parameter.numel()


    trainable_percentage = (

        100 * trainable_parameters / total_parameters

    )


    print("\nModel Parameter Statistics")

    print("--------------------------")

    print("Total Parameters:", total_parameters)

    print("Trainable Parameters:", trainable_parameters)

    print("Trainable Percentage:", trainable_percentage)


# ============================================================
# 16. FULL FINE-TUNING
# ============================================================

def apply_full_fine_tuning(model):

    print("\nApplying Full Fine-Tuning...")


    # Enable training for all model parameters

    for parameter in model.parameters():

        parameter.requires_grad = True


    print("All Model Parameters Are Trainable!")

    return model


# ============================================================
# 17. PARTIAL FINE-TUNING
# ============================================================

def apply_partial_fine_tuning(model):

    print("\nApplying Partial Fine-Tuning...")


    # First freeze all parameters

    for parameter in model.parameters():

        parameter.requires_grad = False


    layers = get_transformer_layers(model)


    # Select last N transformer layers

    for layer in layers[-LAST_N_LAYERS:]:

        for parameter in layer.parameters():

            parameter.requires_grad = True


    # Train final normalization layer

    for parameter in model.model.norm.parameters():

        parameter.requires_grad = True


    # Train language modeling head

    for parameter in model.lm_head.parameters():

        parameter.requires_grad = True


    print("Selected Final Layers Are Trainable!")

    return model


# ============================================================
# 18. FREEZE LAYERS
# ============================================================

def apply_freeze_layers(model):

    print("\nApplying Freeze Layers...")


    layers = get_transformer_layers(model)


    # Freeze selected transformer layers

    for layer_index in FROZEN_LAYER_INDICES:

        if layer_index < len(layers):

            for parameter in layers[layer_index].parameters():

                parameter.requires_grad = False


    print("Selected Transformer Layers Frozen!")

    return model


# ============================================================
# 19. TRAIN SELECTED LAYERS
# ============================================================

def apply_selected_layers(model):

    print("\nApplying Train Selected Layers...")


    # Freeze all model parameters first

    for parameter in model.parameters():

        parameter.requires_grad = False


    layers = get_transformer_layers(model)


    # Unfreeze only selected transformer layers

    for layer_index in SELECTED_LAYER_INDICES:

        if layer_index < len(layers):

            for parameter in layers[layer_index].parameters():

                parameter.requires_grad = True


    # Also train final normalization and LM head

    for parameter in model.model.norm.parameters():

        parameter.requires_grad = True


    for parameter in model.lm_head.parameters():

        parameter.requires_grad = True


    print("Selected Layers Are Trainable!")

    return model


# ============================================================
# 20. LoRA FINE-TUNING
# ============================================================

def apply_lora(model):

    print("\nApplying LoRA Fine-Tuning...")


    lora_config = LoraConfig(

        task_type=TaskType.CAUSAL_LM,

        r=LORA_R,

        lora_alpha=LORA_ALPHA,

        lora_dropout=LORA_DROPOUT,

        target_modules=LORA_TARGET_MODULES,

        bias="none"

    )


    # Attach LoRA adapters to the pretrained model

    model = get_peft_model(

        model,

        lora_config

    )


    print("LoRA Adapters Added Successfully!")

    return model


# ============================================================
# 21. QLoRA FINE-TUNING
# ============================================================

def apply_qlora(model):

    print("\nApplying QLoRA Fine-Tuning...")


    # QLoRA model has already been quantized
    # and prepared in load_base_model().

    # Now attach LoRA adapters.

    model = apply_lora(model)


    print("QLoRA Configuration Applied!")

    return model


# ============================================================
# 21A. PROMPT TUNING
# ============================================================

def apply_prompt_tuning(model):

    print("\nApplying Prompt Tuning...")

    prompt_tuning_config = PromptTuningConfig(

        task_type=TaskType.CAUSAL_LM,

        num_virtual_tokens=PROMPT_TUNING_NUM_VIRTUAL_TOKENS

    )

    # Attach trainable virtual prompt embeddings to the model.

    model = get_peft_model(

        model,

        prompt_tuning_config

    )

    print("Prompt Tuning Virtual Tokens Added Successfully!")

    return model


# ============================================================
# 21B. PREFIX TUNING
# ============================================================

def apply_prefix_tuning(model):

    print("\nApplying Prefix Tuning...")

    prefix_tuning_config = PrefixTuningConfig(

        task_type=TaskType.CAUSAL_LM,

        num_virtual_tokens=PREFIX_TUNING_NUM_VIRTUAL_TOKENS,

        prefix_projection=PREFIX_TUNING_PROJECTION

    )

    # Attach trainable prefix parameters used by attention layers.

    model = get_peft_model(

        model,

        prefix_tuning_config

    )

    print("Prefix Tuning Parameters Added Successfully!")

    return model


# ============================================================
# 21C. DoRA FINE-TUNING
# ============================================================

def apply_dora(model):

    print("\\nApplying DoRA Fine-Tuning...")

    dora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=DORA_R,
        lora_alpha=DORA_ALPHA,
        lora_dropout=DORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        use_dora=True
    )

    model = get_peft_model(model, dora_config)

    print("DoRA Adapters Added Successfully!")

    return model


# ============================================================
# 21D. ADAPTER LAYERS
# ============================================================

class BottleneckAdapter(nn.Module):

    def __init__(self, hidden_size, bottleneck_size):

        super().__init__()

        self.down_projection = nn.Linear(hidden_size, bottleneck_size)
        self.activation = nn.GELU()
        self.up_projection = nn.Linear(bottleneck_size, hidden_size)

        # Start close to an identity transformation.
        nn.init.zeros_(self.up_projection.weight)
        nn.init.zeros_(self.up_projection.bias)

    def forward(self, hidden_states):

        adapter_output = self.down_projection(hidden_states)
        adapter_output = self.activation(adapter_output)
        adapter_output = self.up_projection(adapter_output)

        return hidden_states + adapter_output


def apply_adapter_layers(model):

    print("\\nApplying Bottleneck Adapter Layers...")

    # Freeze the complete pretrained model first.
    for parameter in model.parameters():
        parameter.requires_grad = False

    layers = get_transformer_layers(model)
    hidden_size = model.config.hidden_size

    # Register adapters as model submodules so their parameters
    # are included in the model state_dict and optimizer.
    model.medical_adapters = nn.ModuleList([
        BottleneckAdapter(hidden_size, ADAPTER_BOTTLENECK_SIZE)
        for _ in range(len(layers))
    ])

    # Add one residual adapter after each Transformer block.
    for layer_index, transformer_layer in enumerate(layers):

        def adapter_hook(module, inputs, output, index=layer_index):

            if isinstance(output, tuple):
                hidden_states = output[0]
                adapted = model.medical_adapters[index](hidden_states)
                return (adapted,) + output[1:]

            return model.medical_adapters[index](output)

        transformer_layer.register_forward_hook(adapter_hook)

    print("Trainable Bottleneck Adapters Added Successfully!")

    return model


# ============================================================
# 21E. BitFit
# ============================================================

def apply_bitfit(model):

    print("\\nApplying BitFit...")

    # Freeze all model parameters.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Train only parameters whose names identify bias terms.
    trainable_bias_count = 0

    for name, parameter in model.named_parameters():

        if name.endswith(".bias"):
            parameter.requires_grad = True
            trainable_bias_count += parameter.numel()

    if trainable_bias_count == 0:
        raise ValueError(
            "BitFit found no bias parameters in this model. "
            "Qwen2.5-0.5B uses bias-free linear layers in many "
            "places, so this architecture may not be suitable "
            "for standard BitFit without changing the model."
        )

    print("Trainable Bias Parameters:", trainable_bias_count)

    return model


# ============================================================
# 21F. IA3 FINE-TUNING
# ============================================================

def apply_ia3(model):

    print("\\nApplying IA3 Fine-Tuning...")

    ia3_config = IA3Config(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["k_proj", "v_proj", "down_proj"],
        feedforward_modules=["down_proj"]
    )

    model = get_peft_model(model, ia3_config)

    print("IA3 Scaling Vectors Added Successfully!")

    return model


# ============================================================
# 22. SELECT FINE-TUNING METHOD
# ============================================================

def configure_fine_tuning(model, method):

    if method == "full":

        model = apply_full_fine_tuning(model)


    elif method == "partial":

        model = apply_partial_fine_tuning(model)


    elif method == "freeze_layers":

        model = apply_freeze_layers(model)


    elif method == "selected_layers":

        model = apply_selected_layers(model)


    elif method == "lora":

        model = apply_lora(model)


    elif method == "qlora":

        model = apply_qlora(model)


    elif method == "prompt_tuning":

        model = apply_prompt_tuning(model)


    elif method == "prefix_tuning":

        model = apply_prefix_tuning(model)


    elif method == "dora":

        model = apply_dora(model)


    elif method == "adapter":

        model = apply_adapter_layers(model)


    elif method == "bitfit":

        model = apply_bitfit(model)


    elif method == "ia3":

        model = apply_ia3(model)


    else:

        raise ValueError(

            f"Unsupported Fine-Tuning Method: {method}"

        )


    return model


# ============================================================
# 23. TRAINING ARGUMENTS
# ============================================================

def create_training_arguments():

    training_args = TrainingArguments(

        output_dir=str(OUTPUT_DIR),

        num_train_epochs=NUM_EPOCHS,

        per_device_train_batch_size=BATCH_SIZE,

        per_device_eval_batch_size=BATCH_SIZE,

        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        learning_rate=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,

        warmup_ratio=WARMUP_RATIO,

        lr_scheduler_type="cosine",

        logging_steps=LOGGING_STEPS,

        eval_strategy="epoch",

        save_strategy="epoch",

        save_total_limit=SAVE_TOTAL_LIMIT,

        load_best_model_at_end=True,

        metric_for_best_model="eval_loss",

        greater_is_better=False,

        fp16=torch.cuda.is_available(),

        gradient_checkpointing=True,

        report_to="none",

        seed=RANDOM_SEED

    )


    return training_args


# ============================================================
# 24. INITIALIZE MODEL
# ============================================================

print("\nSelected Fine-Tuning Method:", FINE_TUNING_METHOD)


model = load_base_model(FINE_TUNING_METHOD)


# Apply selected fine-tuning technique

model = configure_fine_tuning(

    model,

    FINE_TUNING_METHOD

)


# Display trainable parameters

show_trainable_parameters(model)


# ============================================================
# 25. INITIALIZE TRAINER
# ============================================================

training_args = create_training_arguments()


trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=validation_dataset,

    data_collator=data_collator,

    processing_class=tokenizer

)


# ============================================================
# 26. START MODEL TRAINING
# ============================================================

print("\nStarting Medical Instruction Fine-Tuning...")


trainer.train()


print("\nFine-Tuning Completed!")


# ============================================================
# 27. EVALUATE FINE-TUNED MODEL
# ============================================================

print("\nEvaluating Fine-Tuned Model...")


evaluation_results = trainer.evaluate()


print("\nEvaluation Results:")

print(evaluation_results)


# ============================================================
# 28. SAVE FINE-TUNED MODEL
# ============================================================

print("\nSaving Fine-Tuned Model...")


trainer.save_model(str(MODEL_SAVE_DIR))

# For the custom bottleneck-adapter method, also save the adapter
# weights separately for convenient inspection/reuse.
if FINE_TUNING_METHOD == "adapter":
    torch.save(
        model.medical_adapters.state_dict(),
        MODEL_SAVE_DIR / "medical_adapter_layers.pt"
    )


tokenizer.save_pretrained(str(MODEL_SAVE_DIR))


print("Fine-Tuned Model Saved Successfully!")


# ============================================================
# 29. MODEL TRAINING SUMMARY
# ============================================================

print("\n====================================")

print("MEDICAL SFT TRAINING SUMMARY")

print("====================================")


print("Base Model:", MODEL_NAME)

print("Fine-Tuning Method:", FINE_TUNING_METHOD)

print("Training Records:", len(train_dataset))

print("Validation Records:", len(validation_dataset))

print("Model Save Location:", MODEL_SAVE_DIR)

print("Evaluation Results:", evaluation_results)


print("\nMedical SFT Pipeline Completed!")