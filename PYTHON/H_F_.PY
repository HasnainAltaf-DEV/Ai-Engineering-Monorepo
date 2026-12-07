from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


# Hugging Face Model Hub ka model name
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


# 1. Tokenizer load
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# 2. Model load
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)


# 3. User ka prompt
prompt = "Explain what Artificial Intelligence is in simple words."


# 4. Prompt ko tokens mein convert
inputs = tokenizer(prompt, return_tensors="pt")
print(inputs)

# 5. Model se text generate
with torch.no_grad():

    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=True,
        temperature=0.7
    )


# 6. Generated token IDs ko text mein convert
generated_text = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)


# 7. Result
print("\nGenerated Text:")
print(generated_text)