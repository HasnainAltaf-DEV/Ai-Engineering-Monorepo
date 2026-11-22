import time
import torch
from transformers import AutoTokenizer,    AutoModelForCausalLM
    
# Configuration
MODEL_NAME = "distilbert/distilgpt2"
PROMPT = "Large language models predict the next token. Inference efficiency matters because"
MAX_NEW_TOKENS = 30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)


def mib(num_bytes):
    return round(num_bytes / (1024 ** 2), 3)


def timed_run(function):
    sync()
    start = time.perf_counter()
    result = function()
    sync()
    return result, time.perf_counter() - start


def cache_bytes(cache):
    if cache is None:
        return 0
    if hasattr(cache, "to_legacy_cache"):
        cache = cache.to_legacy_cache()
    total = 0
    for layer in cache:
        for tensor in layer:
            if isinstance(tensor, torch.Tensor):
                total += tensor.numel() * tensor.element_size()
    return total


# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()

print("Model:", MODEL_NAME)
print("Device:", DEVICE)

# Tokenize prompt
inputs = tokenizer(PROMPT, return_tensors="pt").to(DEVICE)
input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]
prompt_tokens = input_ids.shape[1]

# 1. Model weights in memory
parameter_count = sum(p.numel() for p in model.parameters())
weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
print("\n1. MODEL WEIGHTS IN MEMORY")
print("Parameters:", f"{parameter_count:,}")
print("Weight memory (MiB):", mib(weight_bytes))

# 2. Inference memory requirements
print("\n2. INFERENCE MEMORY REQUIREMENTS")
print("Weights (MiB):", mib(weight_bytes))
if DEVICE.type == "cuda":
    print("GPU allocated (MiB):", mib(torch.cuda.memory_allocated(DEVICE)))
    print("GPU reserved (MiB):", mib(torch.cuda.memory_reserved(DEVICE)))
else:
    print("CPU RAM and all runtime overhead are not measured here.")
print("Actual inference memory also includes activations, KV cache, and framework overhead.")

# 5. Prefill phase: process the entire prompt once
def prefill():
    with torch.inference_mode():
        return model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)

prefill_output, prefill_seconds = timed_run(prefill)
cache = prefill_output.past_key_values
print("\n5. PREFILL PHASE")
print("Prompt tokens:", prompt_tokens)
print("Prefill time (seconds):", round(prefill_seconds, 6))
print("Logits shape:", tuple(prefill_output.logits.shape))

# 3. KV cache
cache_memory = cache_bytes(cache)
print("\n3. KV CACHE")
print("Cache available:", cache is not None)
print("KV cache memory (MiB):", mib(cache_memory))

# 6. Decode phase with KV cache
def generate_cached():
    ids = input_ids.clone()
    mask = attention_mask.clone()
    with torch.inference_mode():
        output = model(input_ids=ids, attention_mask=mask, use_cache=True)
        cache = output.past_key_values
        token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, token], dim=1)
        mask = torch.cat([mask, torch.ones_like(token)], dim=1)
        token_times = []

        for _ in range(MAX_NEW_TOKENS - 1):
            if tokenizer.eos_token_id is not None and token.item() == tokenizer.eos_token_id:
                break
            sync()
            start = time.perf_counter()
            output = model(
                input_ids=token,
                attention_mask=mask,
                past_key_values=cache,
                use_cache=True,
            )
            sync()
            token_times.append(time.perf_counter() - start)
            cache = output.past_key_values
            token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, token], dim=1)
            mask = torch.cat([mask, torch.ones_like(token)], dim=1)
    return ids, token_times

(cached_result, cached_seconds) = timed_run(generate_cached)
cached_ids, decode_token_times = cached_result
cached_count = cached_ids.shape[1] - prompt_tokens
decode_seconds = sum(decode_token_times)

print("\n6. DECODE PHASE")
print("Generated tokens:", cached_count)
print("End-to-end generation time (seconds):", round(cached_seconds, 6))
print("Measured decode token time (seconds):", round(decode_seconds, 6))
print("Generated text:", tokenizer.decode(cached_ids[0], skip_special_tokens=True))

# 4. Why KV caching speeds up generation: compare against no cache
def generate_uncached():
    ids = input_ids.clone()
    mask = attention_mask.clone()
    with torch.inference_mode():
        for _ in range(MAX_NEW_TOKENS):
            output = model(input_ids=ids, attention_mask=mask, use_cache=False)
            token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, token], dim=1)
            mask = torch.cat([mask, torch.ones_like(token)], dim=1)
            if tokenizer.eos_token_id is not None and token.item() == tokenizer.eos_token_id:
                break
    return ids

uncached_ids, uncached_seconds = timed_run(generate_uncached)
uncached_count = uncached_ids.shape[1] - prompt_tokens
print("\n4. WHY KV CACHING SPEEDS UP GENERATION")
print("Cached time (seconds):", round(cached_seconds, 6))
print("Uncached time (seconds):", round(uncached_seconds, 6))
print("KV cache reuses earlier keys/values instead of recalculating them each step.")

# 7. Latency vs throughput
print("\n7. LATENCY VS THROUGHPUT")
print("Single-request end-to-end latency (seconds):", round(cached_seconds, 6))
print("Single-request throughput (tokens/second):",
      round(cached_count / cached_seconds, 3) if cached_seconds else 0)
print("This is not concurrent multi-user server throughput.")

# 8. Tokens per second
print("\n8. TOKENS PER SECOND")
print("Cached (tokens/second):",
      round(cached_count / cached_seconds, 3) if cached_seconds else 0)
print("Uncached (tokens/second):",
      round(uncached_count / uncached_seconds, 3) if uncached_seconds else 0)

# 9. Sequence length and inference cost
print("\n9. SEQUENCE LENGTH AND INFERENCE COST")
sequence_prompts = [
    "AI is useful.",
    "Artificial intelligence is useful for software engineering.",
    "Artificial intelligence is useful for software engineering. Large language models process context and predict tokens.",
]
for text in sequence_prompts:
    seq = tokenizer(text, return_tensors="pt").to(DEVICE)
    seq_len = seq["input_ids"].shape[1]

    def sequence_prefill():
        with torch.inference_mode():
            return model(**seq, use_cache=True)

    output, seconds = timed_run(sequence_prefill)
    print("\nPrompt:", text)
    print("Sequence length (tokens):", seq_len)
    print("Prefill time (seconds):", round(seconds, 6))
    print("KV cache memory (MiB):", mib(cache_bytes(output.past_key_values)))
    due to ai which field fo ai have effected 
i mean by  changing the ai  era  i mean which filed of ai have going to down and which going to up in computer science ki field my iss ka mojy bta dy with the fulll in for me  
and iss ky baad ai ki waja sy kis jobs ki job posting my increment hoa ha and kis my decrement hoa ha iss ka bi mojy bta dy 