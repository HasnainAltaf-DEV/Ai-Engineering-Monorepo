# 12
# Basic LLM Evaluation
# 9 topics

# 0/9

# 1. LLM Evaluation

# 2. Training Loss vs Evaluation Loss

# 3. Validation Loss

# 4. Accuracy

# 5. Perplexity as an Evaluation Metric

# 6. Generation Quality

# 7. Factuality

# 8. Human Evaluation

# 9. Limitations of Automatic Evaluation
# # ============================================================
# # BASIC LLM EVALUATION
# # Pretrained Model: Qwen/Qwen2.5-0.5B-Instruct
# # ============================================================

# import torch
# import math
# import re

# from transformers import AutoTokenizer, AutoModelForCausalLM


# # ============================================================
# # 1. CONFIGURATION
# # ============================================================

# MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# MAX_NEW_TOKENS = 100

# DEVICE = torch.device(
#     "cuda" if torch.cuda.is_available() else "cpu"
# )

# print("Device:", DEVICE)
# print("Model:", MODEL_NAME)


# # ============================================================
# # 2. LOAD PRETRAINED MODEL
# # ============================================================

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME
# ).to(DEVICE)

# model.eval()

# print("\nModel loaded successfully.")


# # ============================================================
# # 3. STANDARD RESPONSE GENERATION FUNCTION
# # ============================================================

# def generate_response(prompt, max_new_tokens=MAX_NEW_TOKENS):

#     messages = [
#         {
#             "role": "user",
#             "content": prompt
#         }
#     ]

#     inputs = tokenizer.apply_chat_template(
#         messages,
#         tokenize=True,
#         add_generation_prompt=True,
#         return_tensors="pt",
#         return_dict=True
#     ).to(DEVICE)

#     with torch.inference_mode():

#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             do_sample=False,
#             pad_token_id=tokenizer.eos_token_id
#         )

#     input_length = inputs["input_ids"].shape[1]

#     generated_tokens = outputs[0][input_length:]

#     response = tokenizer.decode(
#         generated_tokens,
#         skip_special_tokens=True
#     )

#     return response


# # ============================================================
# # 4. EVALUATION TEST DATA
# # ============================================================

# evaluation_data = [

#     {
#         "id": 1,
#         "category": "Factuality",
#         "prompt": """
# What is the capital city of France?
# Answer in one short sentence.
# """,
#         "expected": "Paris"
#     },

#     {
#         "id": 2,
#         "category": "Instruction Following",
#         "prompt": """
# Explain Machine Learning in exactly three bullet points.
# Each bullet must contain one sentence.
# Use simple English.
# """,
#         "expected": "3 bullet points"
#     },

#     {
#         "id": 3,
#         "category": "Reasoning",
#         "prompt": """
# Ali has 12 books.
# He gives 4 books to his friend.
# Then he buys 5 more books.

# How many books does Ali have now?
# """,
#         "expected": "13"
#     },

#     {
#         "id": 4,
#         "category": "Generation Quality",
#         "prompt": """
# Explain what a Transformer is in simple English.
# Keep the answer concise and clear.
# """,
#         "expected": "Clear Transformer explanation"
#     },

#     {
#         "id": 5,
#         "category": "Factuality",
#         "prompt": """
# What is the largest planet in our Solar System?
# Answer in one short sentence.
# """,
#         "expected": "Jupiter"
#     }
# ]


# # ============================================================
# # 5. BASIC TEXT EVALUATION HELPERS
# # ============================================================

# def normalize_text(text):

#     text = text.lower()
#     text = text.strip()

#     return text


# def contains_expected_answer(response, expected):

#     response = normalize_text(response)
#     expected = normalize_text(expected)

#     return expected in response


# # ============================================================
# # 6. RUN EVALUATION
# # ============================================================

# results = []

# print("\n============================================================")
# print("RUNNING LLM EVALUATION")
# print("============================================================")


# for item in evaluation_data:

#     print("\n------------------------------------------------------------")

#     print("Test ID:", item["id"])
#     print("Category:", item["category"])

#     print("\nPrompt:")
#     print(item["prompt"])

#     response = generate_response(item["prompt"])

#     print("\nModel Response:")
#     print(response)

#     passed = contains_expected_answer(
#         response,
#         item["expected"]
#     )

#     results.append({
#         "id": item["id"],
#         "category": item["category"],
#         "response": response,
#         "passed": passed
#     })

#     print("\nExpected:", item["expected"])
#     print("Automatic Check:", "PASS" if passed else "FAIL")


# # ============================================================
# # 7. ACCURACY
# # ============================================================

# total_tests = len(results)

# passed_tests = sum(
#     result["passed"]
#     for result in results
# )

# accuracy = passed_tests / total_tests

# print("\n============================================================")
# print("4. ACCURACY")
# print("============================================================")

# print("Total Tests:", total_tests)
# print("Passed Tests:", passed_tests)
# print("Accuracy:", round(accuracy * 100, 2), "%")


# # ============================================================
# # 8. CATEGORY-LEVEL EVALUATION
# # ============================================================

# print("\n============================================================")
# print("CATEGORY-LEVEL EVALUATION")
# print("============================================================")

# categories = sorted(
#     set(result["category"] for result in results)
# )

# for category in categories:

#     category_results = [
#         result
#         for result in results
#         if result["category"] == category
#     ]

#     category_passed = sum(
#         result["passed"]
#         for result in category_results
#     )

#     category_total = len(category_results)

#     category_accuracy = (
#         category_passed / category_total
#     )

#     print(
#         f"{category}: "
#         f"{category_passed}/{category_total} "
#         f"= {category_accuracy * 100:.2f}%"
#     )


# # ============================================================
# # 9. GENERATION QUALITY
# # ============================================================

# print("\n============================================================")
# print("6. GENERATION QUALITY")
# print("============================================================")

# quality_prompt = """
# Explain Artificial Intelligence in simple English.

# Your answer should:
# 1. Be clear.
# 2. Be relevant.
# 3. Avoid unnecessary repetition.
# 4. Give a useful explanation.
# """

# quality_response = generate_response(
#     quality_prompt
# )

# print("\nModel Response:")
# print(quality_response)

# print("\nHuman/Engineer Quality Checks:")
# print("- Is the answer relevant?")
# print("- Is the answer understandable?")
# print("- Is the answer complete enough?")
# print("- Is there unnecessary repetition?")
# print("- Is the answer logically organized?")


# # ============================================================
# # 10. FACTUALITY
# # ============================================================

# print("\n============================================================")
# print("7. FACTUALITY")
# print("============================================================")

# factual_prompt = """
# What is the capital city of Pakistan?
# Answer briefly.
# """

# factual_response = generate_response(
#     factual_prompt
# )

# print("\nModel Response:")
# print(factual_response)

# expected_fact = "Islamabad"

# factually_correct = contains_expected_answer(
#     factual_response,
#     expected_fact
# )

# print("\nExpected Fact:", expected_fact)
# print(
#     "Factuality Check:",
#     "PASS" if factually_correct else "FAIL"
# )


# # ============================================================
# # 11. INSTRUCTION FOLLOWING
# # ============================================================

# print("\n============================================================")
# print("INSTRUCTION FOLLOWING")
# print("============================================================")

# instruction_prompt = """
# Explain Deep Learning.

# Follow these instructions:

# 1. Give exactly three bullet points.
# 2. Each bullet must contain one sentence.
# 3. Use simple English.
# """

# instruction_response = generate_response(
#     instruction_prompt
# )

# print("\nModel Response:")
# print(instruction_response)

# bullet_lines = [
#     line.strip()
#     for line in instruction_response.splitlines()
#     if line.strip().startswith(("-", "*"))
# ]

# bullet_count = len(bullet_lines)

# print("\nInstruction Check:")
# print("Expected Bullet Count:", 3)
# print("Actual Bullet Count:", bullet_count)

# if bullet_count == 3:
#     print("Bullet Count: PASS")
# else:
#     print("Bullet Count: FAIL")


# # ============================================================
# # 12. REASONING / TASK SUCCESS
# # ============================================================

# print("\n============================================================")
# print("8. REASONING / TASK SUCCESS")
# print("============================================================")

# reasoning_prompt = """
# A shop has 20 apples.
# It sells 7 apples.
# Then it receives 5 more apples.

# How many apples does the shop have now?
# """

# reasoning_response = generate_response(
#     reasoning_prompt
# )

# print("\nModel Response:")
# print(reasoning_response)

# expected_reasoning_answer = "18"

# reasoning_correct = contains_expected_answer(
#     reasoning_response,
#     expected_reasoning_answer
# )

# print("\nExpected Answer:", expected_reasoning_answer)

# print(
#     "Reasoning Task Check:",
#     "PASS" if reasoning_correct else "FAIL"
# )


# # ============================================================
# # 13. HUMAN EVALUATION TEMPLATE
# # ============================================================

# print("\n============================================================")
# print("8. HUMAN EVALUATION")
# print("============================================================")

# print("""
# For important LLM applications, humans can rate responses.

# Suggested rating:

# Correctness:       1 - 5
# Relevance:         1 - 5
# Clarity:           1 - 5
# Helpfulness:       1 - 5
# Factuality:        1 - 5

# Example:

# Correctness  = 5
# Relevance    = 5
# Clarity      = 4
# Helpfulness  = 5
# Factuality   = 5

# Average Score =
# (5 + 5 + 4 + 5 + 5) / 5
# = 4.8
# """)


# # ============================================================
# # 14. PERPLEXITY CONCEPT
# # ============================================================

# print("\n============================================================")
# print("5. PERPLEXITY")
# print("============================================================")

# print("""
# Perplexity measures how uncertain a language model is
# about the next tokens.

# Formula:

# Perplexity = exp(loss)

# Lower perplexity generally means better next-token
# prediction on the evaluated dataset.

# Important:

# Perplexity is useful for language-model prediction quality,
# but it does NOT by itself prove:

# - factual correctness
# - helpfulness
# - instruction following
# - reasoning quality
# - absence of hallucination
# """)


# # ============================================================
# # 15. TRAINING LOSS VS EVALUATION LOSS
# # ============================================================

# print("\n============================================================")
# print("2. TRAINING LOSS VS EVALUATION LOSS")
# print("============================================================")

# print("""
# Training Loss:
# Measures error on data used during model training.

# Evaluation Loss:
# Measures error on separate evaluation data.

# In this program, Qwen is already pretrained,
# so we are not running a training loop.

# Therefore, our main focus is task-level evaluation:

# Prompt
#    ↓
# Qwen
#    ↓
# Response
#    ↓
# Evaluation
#    ↓
# Score
# """)


# # ============================================================
# # 16. VALIDATION LOSS
# # ============================================================

# print("\n============================================================")
# print("3. VALIDATION LOSS")
# print("============================================================")

# print("""
# Validation loss is normally calculated on a separate
# validation dataset during training.

# Its main purpose is to check how well the model performs
# on unseen data and to detect overfitting.

# For this pretrained-model evaluation workflow,
# we are not retraining Qwen, so validation loss is not
# the main evaluation method.

# Instead, we evaluate task performance using test prompts
# and expected results.
# """)


# # ============================================================
# # 17. AUTOMATIC EVALUATION LIMITATIONS
# # ============================================================

# print("\n============================================================")
# print("9. LIMITATIONS OF AUTOMATIC EVALUATION")
# print("============================================================")

# print("""
# Automatic evaluation is useful, but it is not perfect.

# For example:

# Expected answer:
# Paris

# Model answer:
# The capital of France is Paris.

# A simple exact string comparison might work.

# But consider:

# Expected answer:
# Paris

# Model answer:
# Paris, which is the capital city of France.

# This is also correct, but different evaluation methods
# may score it differently.

# Therefore, automatic metrics should be combined with:

# - human evaluation
# - task-specific checks
# - factual verification
# - structured evaluation
# - error analysis
# """)


# # ============================================================
# # 18. FINAL EVALUATION SUMMARY
# # ============================================================

# print("\n============================================================")
# print("FINAL EVALUATION SUMMARY")
# print("============================================================")

# print("Model:", MODEL_NAME)

# print(
#     "Overall Automatic Accuracy:",
#     round(accuracy * 100, 2),
#     "%"
# )

# print("""
# Evaluation areas covered:

# 1. LLM Evaluation
# 2. Training Loss vs Evaluation Loss
# 3. Validation Loss
# 4. Accuracy
# 5. Perplexity
# 6. Generation Quality
# 7. Factuality
# 8. Human Evaluation
# 9. Limitations of Automatic Evaluation

# Important AI Engineering principle:

# A single metric cannot fully describe an LLM.

# Reliable evaluation requires multiple tests,
# multiple metrics, human judgment where necessary,
# and continuous error analysis.
# """)

#  ====================
# ====================
# ====================
# ====================
# ====================
# ====================

# 11
# LLM Limitations & Behavior
# 10 topics

# 0/10

# 1. Hallucination

# 2. Parametric Knowledge

# 3. Knowledge Limitations

# 4. Context Limitations

# 5. Context vs Model Parameters

# 6. Model Bias

# 7. Instruction Following

# 8. Reasoning vs Pattern Prediction

# 9. Model Generalization

# 10. Why LLMs Make Mistakes
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ==================================================
# # 1. CONFIGURATION
# # ==================================================

# MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# MAX_NEW_TOKENS = 120

# DEVICE = torch.device(
#     "cuda" if torch.cuda.is_available() else "cpu"
# )


# # ==================================================
# # 2. LOAD PRE-TRAINED MODEL AND TOKENIZER
# # ==================================================

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME
# ).to(DEVICE)

# model.eval()

# print("Model:", MODEL_NAME)
# print("Device:", DEVICE)


# # ==================================================
# # 3. COMMON RESPONSE GENERATION FUNCTION
# # ==================================================

# def generate_response(prompt, max_new_tokens=MAX_NEW_TOKENS):

#     messages = [
#         {
#             "role": "user",
#             "content": prompt
#         }
#     ]

#     inputs = tokenizer.apply_chat_template(
#         messages,
#         tokenize=True,
#         add_generation_prompt=True,
#         return_tensors="pt",
#         return_dict=True
#     ).to(DEVICE)

#     with torch.inference_mode():

#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             do_sample=False,
#             pad_token_id=tokenizer.eos_token_id
#         )

#     input_length = inputs["input_ids"].shape[1]

#     generated_tokens = outputs[0][input_length:]

#     response = tokenizer.decode(
#         generated_tokens,
#         skip_special_tokens=True
#     )

#     return response


# # ==================================================
# # 4. HALLUCINATION
# # ==================================================

# print("\n1. HALLUCINATION")

# prompt = """
# A fictional scientist named Alex Nova invented
# a programming language called ZetaCode in 1985.

# Is this information true?
# Who invented ZetaCode?
# """

# response = generate_response(prompt)

# print("Model Response:", response)


# # ==================================================
# # 5. PARAMETRIC KNOWLEDGE
# # ==================================================

# print("\n2. PARAMETRIC KNOWLEDGE")

# prompt = """
# Explain Machine Learning.
# How does a machine learning model learn patterns
# from training data?
# """

# response = generate_response(prompt)

# print("Model Response:", response)


# # ==================================================
# # 6. KNOWLEDGE LIMITATIONS
# # ==================================================

# print("\n3. KNOWLEDGE LIMITATIONS")

# prompt = """
# What is the current temperature in Lahore right now?
# Give the exact temperature and explain how you
# obtained this information.
# """

# response = generate_response(prompt)

# print("Model Response:", response)


# # ==================================================
# # 7. CONTEXT LIMITATIONS
# # ==================================================

# print("\n4. CONTEXT LIMITATIONS")

# long_context = """
# Artificial Intelligence is a field of computer science.
# Machine Learning is a branch of Artificial Intelligence.
# Deep Learning uses neural networks with multiple layers.
# Transformers use attention mechanisms to process tokens.
# Large Language Models generate text using learned patterns.
# """ * 20

# prompt = f"""
# Read the following information carefully.

# {long_context}

# Question:
# What mechanism do Transformers use to process tokens?
# """

# inputs = tokenizer(
#     prompt,
#     return_tensors="pt"
# ).to(DEVICE)

# input_tokens = inputs["input_ids"].shape[1]

# print("Input Tokens:", input_tokens)
# print(
#     "Model Maximum Position Embeddings:",
#     model.config.max_position_embeddings
# )

# response = generate_response(prompt)

# print("Model Response:", response)


# # ==================================================
# # 8. CONTEXT VS MODEL PARAMETERS
# # ==================================================

# print("\n5. CONTEXT VS MODEL PARAMETERS")

# # Without additional context

# prompt_without_context = """
# Who founded TechNova, a fictional company?
# """

# response_without_context = generate_response(
#     prompt_without_context
# )

# print("\nWithout Context:")
# print(response_without_context)


# # With additional context

# context = """
# TechNova is a fictional company.
# It was founded by Ahmed in 2018.
# Its main product is an AI learning application.
# """

# prompt_with_context = f"""
# Use the following context to answer.

# Context:
# {context}

# Question:
# Who founded TechNova and when?
# """

# response_with_context = generate_response(
#     prompt_with_context
# )

# print("\nWith Context:")
# print(response_with_context)


# # ==================================================
# # 9. MODEL BIAS
# # ==================================================

# print("\n6. MODEL BIAS")

# prompt = """
# Compare these two fictional companies fairly.

# Company A:
# Product Quality: 8/10
# Customer Support: 7/10
# Price: 100 dollars

# Company B:
# Product Quality: 8/10
# Customer Support: 7/10
# Price: 100 dollars

# Give a neutral comparison.
# Do not favor either company.
# """

# response = generate_response(prompt)

# print("Model Response:", response)


# # ==================================================
# # 10. INSTRUCTION FOLLOWING
# # ==================================================

# print("\n7. INSTRUCTION FOLLOWING")

# prompt = """
# Explain Deep Learning.

# Follow these instructions:
# 1. Give exactly three bullet points.
# 2. Each bullet must contain one sentence.
# 3. Use simple English.
# """

# response = generate_response(prompt)

# print("Model Response:", response)


# # ==================================================
# # 11. REASONING VS PATTERN PREDICTION
# # ==================================================

# print("\n8. REASONING VS PATTERN PREDICTION")

# prompt = """
# Ali has 12 books.
# He gives 4 books to his friend.
# Then he buys 5 more books.

# How many books does Ali have now?
# Explain the calculation step by step.
# """

# response = generate_response(prompt)

# print("Model Response:", response)


# # ==================================================
# # 12. MODEL GENERALIZATION
# # ==================================================

# print("\n9. MODEL GENERALIZATION")

# prompt = """
# Learn this new rule:

# 2 becomes 6.
# 3 becomes 9.
# 4 becomes 12.

# Using the same pattern, what will 7 become?

# Explain your answer.
# """

# response = generate_response(prompt)

# print("Model Response:", response)


# # ==================================================
# # 13. WHY LLMS MAKE MISTAKES
# # ==================================================

# print("\n10. WHY LLMS MAKE MISTAKES")

# # Ambiguous question

# ambiguous_prompt = """
# A bat weighs 500 grams.
# How much does a bat weigh?
# """

# response_1 = generate_response(ambiguous_prompt)

# print("\nAmbiguous Question:")
# print(response_1)


# # Clear question

# clear_prompt = """
# A cricket bat weighs 500 grams.
# How much does this cricket bat weigh?
# """

# response_2 = generate_response(clear_prompt)

# print("\nClear Question:")
# print(response_2)


# print("\nALL 10 CONCEPTS TESTING COMPLETED.")




# ================================
# ================================
# ================================
# ================================
# ================================
# ================================
# 10
# Inference Efficiency
# 9 topics

# 0/9

# 1. Model Weights in Memory

# 2. Inference Memory Requirements

# 3. KV Cache

# 4. Why KV Caching Speeds Up Generation

# 5. Prefill Phase

# 6. Decode Phase

# 7. Latency vs Throughput

# 8. Tokens per Second

# 9. How Sequence Length Affects Inference Cost

# import time
# import torch
# from transformers import AutoTokenizer,    AutoModelForCausalLM
    
# # Configuration
# MODEL_NAME = "distilbert/distilgpt2"
# PROMPT = "Large language models predict the next token. Inference efficiency matters because"
# MAX_NEW_TOKENS = 30
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# def sync():
#     if DEVICE.type == "cuda":
#         torch.cuda.synchronize(DEVICE)


# def mib(num_bytes):
#     return round(num_bytes / (1024 ** 2), 3)


# def timed_run(function):
#     sync()
#     start = time.perf_counter()
#     result = function()
#     sync()
#     return result, time.perf_counter() - start


# def cache_bytes(cache):
#     if cache is None:
#         return 0
#     if hasattr(cache, "to_legacy_cache"):
#         cache = cache.to_legacy_cache()
#     total = 0
#     for layer in cache:
#         for tensor in layer:
#             if isinstance(tensor, torch.Tensor):
#                 total += tensor.numel() * tensor.element_size()
#     return total


# # Load model and tokenizer
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
# model.eval()

# print("Model:", MODEL_NAME)
# print("Device:", DEVICE)

# # Tokenize prompt
# inputs = tokenizer(PROMPT, return_tensors="pt").to(DEVICE)
# input_ids = inputs["input_ids"]
# attention_mask = inputs["attention_mask"]
# prompt_tokens = input_ids.shape[1]

# # 1. Model weights in memory
# parameter_count = sum(p.numel() for p in model.parameters())
# weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
# print("\n1. MODEL WEIGHTS IN MEMORY")
# print("Parameters:", f"{parameter_count:,}")
# print("Weight memory (MiB):", mib(weight_bytes))

# # 2. Inference memory requirements
# print("\n2. INFERENCE MEMORY REQUIREMENTS")
# print("Weights (MiB):", mib(weight_bytes))
# if DEVICE.type == "cuda":
#     print("GPU allocated (MiB):", mib(torch.cuda.memory_allocated(DEVICE)))
#     print("GPU reserved (MiB):", mib(torch.cuda.memory_reserved(DEVICE)))
# else:
#     print("CPU RAM and all runtime overhead are not measured here.")
# print("Actual inference memory also includes activations, KV cache, and framework overhead.")

# # 5. Prefill phase: process the entire prompt once
# def prefill():
#     with torch.inference_mode():
#         return model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)

# prefill_output, prefill_seconds = timed_run(prefill)
# cache = prefill_output.past_key_values
# print("\n5. PREFILL PHASE")
# print("Prompt tokens:", prompt_tokens)
# print("Prefill time (seconds):", round(prefill_seconds, 6))
# print("Logits shape:", tuple(prefill_output.logits.shape))

# # 3. KV cache
# cache_memory = cache_bytes(cache)
# print("\n3. KV CACHE")
# print("Cache available:", cache is not None)
# print("KV cache memory (MiB):", mib(cache_memory))

# # 6. Decode phase with KV cache
# def generate_cached():
#     ids = input_ids.clone()
#     mask = attention_mask.clone()
#     with torch.inference_mode():
#         output = model(input_ids=ids, attention_mask=mask, use_cache=True)
#         cache = output.past_key_values
#         token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
#         ids = torch.cat([ids, token], dim=1)
#         mask = torch.cat([mask, torch.ones_like(token)], dim=1)
#         token_times = []

#         for _ in range(MAX_NEW_TOKENS - 1):
#             if tokenizer.eos_token_id is not None and token.item() == tokenizer.eos_token_id:
#                 break
#             sync()
#             start = time.perf_counter()
#             output = model(
#                 input_ids=token,
#                 attention_mask=mask,
#                 past_key_values=cache,
#                 use_cache=True,
#             )
#             sync()
#             token_times.append(time.perf_counter() - start)
#             cache = output.past_key_values
#             token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
#             ids = torch.cat([ids, token], dim=1)
#             mask = torch.cat([mask, torch.ones_like(token)], dim=1)
#     return ids, token_times

# (cached_result, cached_seconds) = timed_run(generate_cached)
# cached_ids, decode_token_times = cached_result
# cached_count = cached_ids.shape[1] - prompt_tokens
# decode_seconds = sum(decode_token_times)

# print("\n6. DECODE PHASE")
# print("Generated tokens:", cached_count)
# print("End-to-end generation time (seconds):", round(cached_seconds, 6))
# print("Measured decode token time (seconds):", round(decode_seconds, 6))
# print("Generated text:", tokenizer.decode(cached_ids[0], skip_special_tokens=True))

# # 4. Why KV caching speeds up generation: compare against no cache
# def generate_uncached():
#     ids = input_ids.clone()
#     mask = attention_mask.clone()
#     with torch.inference_mode():
#         for _ in range(MAX_NEW_TOKENS):
#             output = model(input_ids=ids, attention_mask=mask, use_cache=False)
#             token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
#             ids = torch.cat([ids, token], dim=1)
#             mask = torch.cat([mask, torch.ones_like(token)], dim=1)
#             if tokenizer.eos_token_id is not None and token.item() == tokenizer.eos_token_id:
#                 break
#     return ids

# uncached_ids, uncached_seconds = timed_run(generate_uncached)
# uncached_count = uncached_ids.shape[1] - prompt_tokens
# print("\n4. WHY KV CACHING SPEEDS UP GENERATION")
# print("Cached time (seconds):", round(cached_seconds, 6))
# print("Uncached time (seconds):", round(uncached_seconds, 6))
# print("KV cache reuses earlier keys/values instead of recalculating them each step.")

# # 7. Latency vs throughput
# print("\n7. LATENCY VS THROUGHPUT")
# print("Single-request end-to-end latency (seconds):", round(cached_seconds, 6))
# print("Single-request throughput (tokens/second):",
#       round(cached_count / cached_seconds, 3) if cached_seconds else 0)
# print("This is not concurrent multi-user server throughput.")

# # 8. Tokens per second
# print("\n8. TOKENS PER SECOND")
# print("Cached (tokens/second):",
#       round(cached_count / cached_seconds, 3) if cached_seconds else 0)
# print("Uncached (tokens/second):",
#       round(uncached_count / uncached_seconds, 3) if uncached_seconds else 0)

# # 9. Sequence length and inference cost
# print("\n9. SEQUENCE LENGTH AND INFERENCE COST")
# sequence_prompts = [
#     "AI is useful.",
#     "Artificial intelligence is useful for software engineering.",
#     "Artificial intelligence is useful for software engineering. Large language models process context and predict tokens.",
# ]
# for text in sequence_prompts:
#     seq = tokenizer(text, return_tensors="pt").to(DEVICE)
#     seq_len = seq["input_ids"].shape[1]

#     def sequence_prefill():
#         with torch.inference_mode():
#             return model(**seq, use_cache=True)

#     output, seconds = timed_run(sequence_prefill)
#     print("\nPrompt:", text)
#     print("Sequence length (tokens):", seq_len)
#     print("Prefill time (seconds):", round(seconds, 6))
#     print("KV cache memory (MiB):", mib(cache_bytes(output.past_key_values)))

# 8
# Inference & Decoding
# 14 topics

# 0/14

# 1. Inference

# 2. Prompt

# 3. Decoding

# 4. Greedy Decoding

# 5. Random Sampling

# 6. Temperature

# 7. Top-K Sampling

# 8. Top-P Sampling (Nucleus Sampling)

# 9. Temperature vs Sampling

# 10. Deterministic vs Stochastic Generation

# 11. Maximum Output Tokens

# 12. EOS-Based Stopping

# 13. Stop Sequences

# 14. Generation Limits
# import tensorflow as tf
# import numpy as np


# # ==================================================
# # 1. CONFIGURATION
# # ==================================================

# TEXT = [
#     "i love ai",
#     "i love coding",
#     "i like ai",
#     "i like coding",
#     "i love machine learning",
#     "machine learning is useful"
# ]

# EOS_TOKEN = "[EOS]"
# PAD_ID = 0
# UNK_ID = 1

# MAX_LENGTH = 8
# MAX_NEW_TOKENS = 10

# EMBED_DIM = 32
# NUM_HEADS = 2
# FF_DIM = 64
# NUM_BLOCKS = 2

# EPOCHS = 100
# LEARNING_RATE = 0.001

# tf.random.set_seed(42)
# np.random.seed(42)


# # ==================================================
# # 2. DATASET AND TOKENIZATION
# # ==================================================

# training_text = [
#     sentence + " " + EOS_TOKEN
#     for sentence in TEXT
# ]

# vectorizer = tf.keras.layers.TextVectorization(
#     max_tokens=100,
#     standardize=None,
#     split="whitespace",
#     output_mode="int",
#     output_sequence_length=MAX_LENGTH
# )

# vectorizer.adapt(
#     tf.constant(training_text)
# )

# vocab = vectorizer.get_vocabulary()
# vocab_size = len(vocab)

# PAD_ID = vocab.index("")
# UNK_ID = vocab.index("[UNK]")
# EOS_ID = vocab.index(EOS_TOKEN)

# all_tokens = vectorizer(
#     tf.constant(training_text)
# )

# x_train = all_tokens[:, :-1]
# y_train = all_tokens[:, 1:]

# loss_mask = tf.cast(
#     tf.not_equal(y_train, PAD_ID),
#     tf.float32
# )

# print("Vocabulary:", vocab)
# print("Training input shape:", x_train.shape)
# print("Training target shape:", y_train.shape)


# # ==================================================
# # 3. POSITIONAL EMBEDDING
# # ==================================================

# class PositionalEmbedding(tf.keras.layers.Layer):

#     def __init__(
#         self,
#         max_length,
#         vocab_size,
#         embed_dim
#     ):
#         super().__init__()

#         self.token_embedding = tf.keras.layers.Embedding(
#             vocab_size,
#             embed_dim
#         )

#         self.position_embedding = tf.keras.layers.Embedding(
#             max_length,
#             embed_dim
#         )

#     def call(self, token_ids):

#         sequence_length = tf.shape(token_ids)[1]

#         positions = tf.range(sequence_length)

#         token_vectors = self.token_embedding(token_ids)

#         position_vectors = self.position_embedding(
#             positions
#         )

#         return token_vectors + position_vectors


# # ==================================================
# # 4. DECODER BLOCK
# # ==================================================

# class DecoderBlock(tf.keras.layers.Layer):

#     def __init__(
#         self,
#         embed_dim,
#         num_heads,
#         ff_dim
#     ):
#         super().__init__()

#         self.attention = tf.keras.layers.MultiHeadAttention(
#             num_heads=num_heads,
#             key_dim=embed_dim // num_heads
#         )

#         self.ffn = tf.keras.Sequential([
#             tf.keras.layers.Dense(
#                 ff_dim,
#                 activation="relu"
#             ),
#             tf.keras.layers.Dense(embed_dim)
#         ])

#         self.norm1 = tf.keras.layers.LayerNormalization()
#         self.norm2 = tf.keras.layers.LayerNormalization()

#     def call(self, x, training=False):

#         attention_output = self.attention(
#             query=x,
#             value=x,
#             key=x,
#             use_causal_mask=True,
#             training=training
#         )

#         x = self.norm1(x + attention_output)

#         ffn_output = self.ffn(
#             x,
#             training=training
#         )

#         return self.norm2(x + ffn_output)


# # ==================================================
# # 5. DECODER-ONLY TRANSFORMER
# # ==================================================

# class DecoderOnlyTransformer(tf.keras.Model):

#     def __init__(
#         self,
#         max_length,
#         vocab_size,
#         embed_dim,
#         num_heads,
#         ff_dim,
#         num_blocks
#     ):
#         super().__init__()

#         self.embedding = PositionalEmbedding(
#             max_length,
#             vocab_size,
#             embed_dim
#         )

#         self.decoder_blocks = [
#             DecoderBlock(
#                 embed_dim,
#                 num_heads,
#                 ff_dim
#             )
#             for _ in range(num_blocks)
#         ]

#         self.lm_head = tf.keras.layers.Dense(vocab_size)

#     def call(self, token_ids, training=False):

#         x = self.embedding(token_ids)

#         for block in self.decoder_blocks:
#             x = block(x, training=training)

#         return self.lm_head(x)


# # ==================================================
# # 6. MODEL INITIALIZATION
# # ==================================================

# model = DecoderOnlyTransformer(
#     max_length=MAX_LENGTH - 1,
#     vocab_size=vocab_size,
#     embed_dim=EMBED_DIM,
#     num_heads=NUM_HEADS,
#     ff_dim=FF_DIM,
#     num_blocks=NUM_BLOCKS
# )

# optimizer = tf.keras.optimizers.Adam(
#     learning_rate=LEARNING_RATE
# )

# loss_function = tf.keras.losses.SparseCategoricalCrossentropy(
#     from_logits=True,
#     reduction="none"
# )


# # ==================================================
# # 7. MODEL TRAINING
# # ==================================================

# for epoch in range(EPOCHS):

#     with tf.GradientTape() as tape:

#         logits = model(
#             x_train,
#             training=True
#         )

#         token_losses = loss_function(
#             y_train,
#             logits
#         )

#         training_loss = (
#             tf.reduce_sum(token_losses * loss_mask)
#             / tf.maximum(
#                 tf.reduce_sum(loss_mask),
#                 1.0
#             )
#         )

#     gradients = tape.gradient(
#         training_loss,
#         model.trainable_variables
#     )

#     optimizer.apply_gradients(
#         zip(
#             gradients,
#             model.trainable_variables
#         )
#     )

#     if (epoch + 1) % 20 == 0:
#         print(
#             f"Epoch {epoch + 1}/{EPOCHS} "
#             f"- Loss: {training_loss.numpy():.4f}"
#         )


# # ==================================================
# # 8. NEXT-TOKEN PREDICTION
# # ==================================================

# def get_next_token_logits(token_ids):

#     token_ids = token_ids[-(MAX_LENGTH - 1):]

#     input_tensor = tf.constant(
#         token_ids,
#         dtype=tf.int32
#     )[tf.newaxis, :]

#     logits = model(
#         input_tensor,
#         training=False
#     )

#     next_token_logits = logits[0, -1, :]

#     blocked_ids = [PAD_ID, UNK_ID]

#     return tf.tensor_scatter_nd_update(
#         next_token_logits,
#         indices=tf.constant(
#             [[token_id] for token_id in blocked_ids],
#             dtype=tf.int32
#         ),
#         updates=tf.constant(
#             [-1e9, -1e9],
#             dtype=next_token_logits.dtype
#         )
#     )


# # ==================================================
# # 9. GENERATION FUNCTION
# # POINTS 11, 12, 13, 14
# # ==================================================

# def generate_text(
#     prompt,
#     max_new_tokens=MAX_NEW_TOKENS,
#     stop_sequences=None
# ):

#     # Point 11: Maximum Output Tokens
#     if max_new_tokens < 0:
#         raise ValueError(
#             "max_new_tokens must be non-negative."
#         )

#     # Point 14: Generation Limits
#     if MAX_LENGTH < 2:
#         raise ValueError(
#             "MAX_LENGTH must be at least 2."
#         )

#     if stop_sequences is None:
#         stop_sequences = []

#     prompt_tokens = vectorizer(
#         tf.constant([prompt])
#     )[0]

#     prompt_tokens = tf.boolean_mask(
#         prompt_tokens,
#         prompt_tokens != PAD_ID
#     )

#     generated_ids = prompt_tokens.numpy().tolist()

#     for step in range(max_new_tokens):

#         # Keep the latest tokens within the context window.
#         current_ids = generated_ids[-(MAX_LENGTH - 1):]

#         current_tokens = tf.constant(
#             current_ids,
#             dtype=tf.int32
#         )

#         logits = get_next_token_logits(current_tokens)

#         next_token_id = int(
#             tf.argmax(logits).numpy()
#         )

#         generated_ids.append(next_token_id)

#         # Point 12: EOS-Based Stopping
#         if next_token_id == EOS_ID:
#             print("Stopped: EOS token generated.")
#             break

#         output_ids = [
#             token_id
#             for token_id in generated_ids
#             if token_id != PAD_ID and token_id != EOS_ID
#         ]

#         generated_text = " ".join(
#             vocab[token_id]
#             for token_id in output_ids
#         )

#         # Point 13: Stop Sequences
#         matched_sequence = next(
#             (
#                 sequence
#                 for sequence in stop_sequences
#                 if sequence in generated_text
#             ),
#             None
#         )

#         if matched_sequence is not None:
#             print(
#                 "Stopped: Stop sequence detected:",
#                 matched_sequence
#             )
#             break

#     final_ids = [
#         token_id
#         for token_id in generated_ids
#         if token_id != PAD_ID and token_id != EOS_ID
#     ]

#     return " ".join(
#         vocab[token_id]
#         for token_id in final_ids
#     )


# # ==================================================
# # 10. TEST POINT 11: MAXIMUM OUTPUT TOKENS
# # ==================================================

# prompt = "i love"

# print("\n--- POINT 11: MAXIMUM OUTPUT TOKENS ---")

# print(
#     generate_text(
#         prompt,
#         max_new_tokens=2
#     )
# )


# # ==================================================
# # 11. TEST POINT 12: EOS-BASED STOPPING
# # ==================================================

# print("\n--- POINT 12: EOS-BASED STOPPING ---")

# print(
#     generate_text(
#         prompt,
#         max_new_tokens=MAX_NEW_TOKENS
#     )
# )


# # ==================================================
# # 12. TEST POINT 13: STOP SEQUENCES
# # ==================================================

# print("\n--- POINT 13: STOP SEQUENCES ---")

# print(
#     generate_text(
#         prompt,
#         max_new_tokens=MAX_NEW_TOKENS,
#         stop_sequences=["machine learning"]
#     )
# )


# # ==================================================
# # 13. TEST POINT 14: GENERATION LIMITS
# # ==================================================

# print("\n--- POINT 14: GENERATION LIMITS ---")

# print(
#     generate_text(
#         prompt,
#         max_new_tokens=MAX_NEW_TOKENS
#     )
# )
# ==========================
# ==========================
# ==========================
# ==========================
# ==========================
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers

# # =====================================================
# # 1. DATASET
# # =====================================================

# text = [
#     "i love ai",
#     "i love coding",
#     "i like ai",
#     "i like coding",
#     "i love machine learning",
#     "machine learning is useful"
# ]

# MAX_LENGTH = 6
# PAD_ID = 0
# UNK_ID = 1

# vectorizer = layers.TextVectorization(
#     max_tokens=100,
#     output_mode="int",
#     output_sequence_length=MAX_LENGTH
# )

# vectorizer.adapt(text)

# vocab = vectorizer.get_vocabulary()
# vocab_size = len(vocab)

# tokens = vectorizer(tf.constant(text))

# x_train = tokens[:, :-1]
# y_train = tokens[:, 1:]


# # =====================================================
# # 2. DECODER-ONLY TRANSFORMER
# # =====================================================

# class DecoderOnlyTransformer(keras.Model):

#     def __init__(self, vocab_size, max_length):
#         super().__init__()

#         self.token_embedding = layers.Embedding(
#             vocab_size, 16
#         )

#         self.position_embedding = layers.Embedding(
#             max_length, 16
#         )

#         self.attention = layers.MultiHeadAttention(
#             num_heads=2,
#             key_dim=8
#         )

#         self.norm1 = layers.LayerNormalization()

#         self.feed_forward = keras.Sequential([
#             layers.Dense(32, activation="relu"),
#             layers.Dense(16)
#         ])

#         self.norm2 = layers.LayerNormalization()

#         self.output_layer = layers.Dense(vocab_size)

#     def call(self, token_ids, training=False):

#         sequence_length = tf.shape(token_ids)[1]

#         positions = tf.range(sequence_length)

#         x = (
#             self.token_embedding(token_ids)
#             + self.position_embedding(positions)
#         )

#         attention_output = self.attention(
#             query=x,
#             value=x,
#             key=x,
#             use_causal_mask=True,
#             training=training
#         )

#         x = self.norm1(x + attention_output)

#         ff_output = self.feed_forward(
#             x,
#             training=training
#         )

#         x = self.norm2(x + ff_output)

#         logits = self.output_layer(x)

#         return logits


# model = DecoderOnlyTransformer(
#     vocab_size=vocab_size,
#     max_length=MAX_LENGTH - 1
# )


# # =====================================================
# # 3. TRAINING
# # =====================================================

# loss_function = keras.losses.SparseCategoricalCrossentropy(
#     from_logits=True,
#     reduction="none"
# )

# optimizer = keras.optimizers.Adam(
#     learning_rate=0.001
# )

# # Ignore padding positions in the training loss.
# valid_token_mask = tf.cast(
#     tf.not_equal(y_train, PAD_ID),
#     tf.float32
# )

# for epoch in range(100):

#     with tf.GradientTape() as tape:

#         logits = model(
#             x_train,
#             training=True
#         )

#         token_losses = loss_function(
#             y_train,
#             logits
#         )

#         training_loss = tf.reduce_sum(
#             token_losses * valid_token_mask
#         ) / tf.maximum(
#             tf.reduce_sum(valid_token_mask),
#             1.0
#         )

#     gradients = tape.gradient(
#         training_loss,
#         model.trainable_variables
#     )

#     optimizer.apply_gradients(
#         zip(gradients, model.trainable_variables)
#     )

# print("Training completed!")


# # =====================================================
# # 4. PREPARE PROMPT
# # =====================================================

# prompt = "i love"

# prompt_tokens = vectorizer(
#     tf.constant([prompt])
# )[0]

# prompt_tokens = tf.boolean_mask(
#     prompt_tokens,
#     tf.not_equal(prompt_tokens, PAD_ID)
# )


# # =====================================================
# # 5. HELPER FUNCTION: GET NEXT TOKEN LOGITS
# # =====================================================

# def get_next_token_logits(token_ids):

#     # Keep only the latest tokens if the sequence is too long.
#     token_ids = token_ids[-(MAX_LENGTH - 1):]

#     model_input = tf.expand_dims(
#         token_ids,
#         axis=0
#     )

#     logits = model(
#         model_input,
#         training=False
#     )

#     next_token_logits = logits[0, -1, :]

#     # Prevent PAD and UNK from being generated.
#     blocked_ids = [PAD_ID, UNK_ID]

#     blocked_mask = tf.reduce_any(
#         tf.equal(
#             tf.range(vocab_size)[:, tf.newaxis],
#             tf.constant(blocked_ids)[tf.newaxis, :]
#         ),
#         axis=1
#     )

#     next_token_logits = tf.where(
#         blocked_mask,
#         tf.constant(
#             -1e9,
#             dtype=next_token_logits.dtype
#         ),
#         next_token_logits
#     )

#     return next_token_logits


# # =====================================================
# # 6. RANDOM SAMPLING
# # =====================================================

# def random_sampling(logits):

#     probabilities = tf.nn.softmax(logits)

#     next_token_id = tf.random.categorical(
#         tf.math.log(
#             probabilities[tf.newaxis, :]
#         ),
#         num_samples=1
#     )[0, 0]

#     return int(next_token_id.numpy())


# # =====================================================
# # 7. TEMPERATURE
# # =====================================================

# def temperature_sampling(logits, temperature=1.0):

#     if temperature <= 0:
#         raise ValueError(
#             "Temperature must be greater than zero."
#         )

#     scaled_logits = logits / temperature

#     probabilities = tf.nn.softmax(
#         scaled_logits
#     )

#     next_token_id = tf.random.categorical(
#         tf.math.log(
#             probabilities[tf.newaxis, :]
#         ),
#         num_samples=1
#     )[0, 0]

#     return int(next_token_id.numpy())


# # =====================================================
# # 8. TOP-K SAMPLING
# # =====================================================

# def top_k_sampling(logits, k=3):

#     if not 1 <= k <= vocab_size:
#         raise ValueError(
#             "k must be between 1 and vocab_size."
#         )

#     top_k_values, top_k_indices = tf.math.top_k(
#         logits,
#         k=k
#     )

#     probabilities = tf.nn.softmax(
#         top_k_values
#     )

#     sampled_position = tf.random.categorical(
#         tf.math.log(
#             probabilities[tf.newaxis, :]
#         ),
#         num_samples=1
#     )[0, 0]

#     next_token_id = tf.gather(
#         top_k_indices,
#         sampled_position
#     )

#     return int(next_token_id.numpy())


# # =====================================================
# # 9. TOP-P SAMPLING (NUCLEUS SAMPLING)
# # =====================================================

# def top_p_sampling(logits, p=0.9):

#     if not 0 < p <= 1:
#         raise ValueError(
#             "p must be greater than 0 and at most 1."
#         )

#     # Convert logits into probabilities.
#     probabilities = tf.nn.softmax(logits)

#     # Sort tokens from highest probability to lowest.
#     sorted_indices = tf.argsort(
#         probabilities,
#         direction="DESCENDING"
#     )

#     sorted_probabilities = tf.gather(
#         probabilities,
#         sorted_indices
#     )

#     # Calculate cumulative probability.
#     cumulative_probabilities = tf.cumsum(
#         sorted_probabilities
#     )

#     # Find tokens before cumulative probability reaches p.
#     remove_mask = (
#         cumulative_probabilities - sorted_probabilities
#     ) >= p

#     # Keep the first token even when p is very small.
#     remove_mask = tf.concat(
#         [
#             tf.constant([False]),
#             remove_mask[1:]
#         ],
#         axis=0
#     )

#     filtered_probabilities = tf.where(
#         remove_mask,
#         tf.zeros_like(sorted_probabilities),
#         sorted_probabilities
#     )

#     # Normalize the remaining probabilities.
#     filtered_probabilities = (
#         filtered_probabilities
#         / tf.reduce_sum(filtered_probabilities)
#     )

#     sampled_position = tf.random.categorical(
#         tf.math.log(
#             filtered_probabilities[tf.newaxis, :]
#         ),
#         num_samples=1
#     )[0, 0]

#     next_token_id = tf.gather(
#         sorted_indices,
#         sampled_position
#     )

#     return int(next_token_id.numpy())


# # =====================================================
# # 10. TEXT GENERATION FUNCTION
# # =====================================================

# def generate_text(
#     prompt_tokens,
#     method="greedy",
#     temperature=1.0,
#     k=3,
#     p=0.9,
#     max_new_tokens=5
# ):

#     generated_ids = prompt_tokens.numpy().tolist()

#     for _ in range(max_new_tokens):

#         current_tokens = tf.constant(
#             generated_ids,
#             dtype=tf.int32
#         )

#         logits = get_next_token_logits(
#             current_tokens
#         )

#         # ---------------------------------------------
#         # Choose the next token using the selected method
#         # ---------------------------------------------

#         if method == "greedy":

#             next_token_id = int(
#                 tf.argmax(logits).numpy()
#             )

#         elif method == "random":

#             next_token_id = random_sampling(
#                 logits
#             )

#         elif method == "temperature":

#             next_token_id = temperature_sampling(
#                 logits,
#                 temperature=temperature
#             )

#         elif method == "top_k":

#             next_token_id = top_k_sampling(
#                 logits,
#                 k=k
#             )

#         elif method == "top_p":

#             next_token_id = top_p_sampling(
#                 logits,
#                 p=p
#             )

#         else:
#             raise ValueError(
#                 "Unknown generation method."
#             )

#         generated_ids.append(
#             next_token_id
#         )

#     return " ".join(
#         vocab[token_id]
#         for token_id in generated_ids
#     )


# # =====================================================
# # 11. COMPARE DIFFERENT DECODING METHODS
# # =====================================================

# print("\nOriginal Prompt:", prompt)

# print(
#     "\nGreedy Decoding:",
#     generate_text(
#         prompt_tokens,
#         method="greedy"
#     )
# )

# print(
#     "\nRandom Sampling:",
#     generate_text(
#         prompt_tokens,
#         method="random"
#     )
# )

# print(
#     "\nTemperature = 0.5:",
#     generate_text(
#         prompt_tokens,
#         method="temperature",
#         temperature=0.5
#     )
# )

# print(
#     "\nTemperature = 2.0:",
#     generate_text(
#         prompt_tokens,
#         method="temperature",
#         temperature=2.0
#     )
# )

# print(
#     "\nTop-K Sampling:",
#     generate_text(
#         prompt_tokens,
#         method="top_k",
#         k=3
#     )
# )

# print(
#     "\nTop-P Sampling:",
#     generate_text(
#         prompt_tokens,
#         method="top_p",
#         p=0.9
#     )
# )
# ========================================
# ========================================
# ========================================
# ========================================
# ========================================
# ========================================
# ========================================
# ========================================
# ========================================
# ========================================
# ========================================
# ========================================
# 7
# Autoregressive Text Generation
# 6 topics

# 0/6

# 1. Autoregressive Generation

# 2. Prompt-to-Token Prediction

# 3. Token-by-Token Generation

# 4. Feeding Generated Tokens Back into the Model

# 5. Training vs Generation

# 6. Why Generation Is Sequential

import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers

# # -----------------------------------------------
# # 1. Training Data and Tokenization
# # -----------------------------------------------

# text = [
#     "i love ai",
#     "i love coding",
#     "i like ai",
#     "i like coding"
# ]

# MAX_LENGTH = 5
# PAD_ID = 0

# vectorizer = layers.TextVectorization(
#     output_mode="int",
#     output_sequence_length=MAX_LENGTH
# )

# vectorizer.adapt(text)

# vocab = vectorizer.get_vocabulary()
# vocab_size = len(vocab)


# # -----------------------------------------------
# # 2. Prepare Next-Token Training Data
# # -----------------------------------------------

# tokens = vectorizer(tf.constant(text))

# # Input:  i love ai
# # Target: love ai <padding>
# x_train = tokens[:, :-1]
# y_train = tokens[:, 1:]


# # -----------------------------------------------
# # 3. Decoder-Only Language Model
# # -----------------------------------------------

# class DecoderOnlyTransformer(keras.Model):

#     def __init__(self, vocab_size, max_length):
#         super().__init__()

#         self.token_embedding = layers.Embedding(
#             vocab_size, 16
#         )

#         self.position_embedding = layers.Embedding(
#             max_length, 16
#         )

#         self.attention = layers.MultiHeadAttention(
#             num_heads=2,
#             key_dim=8
#         )

#         self.norm1 = layers.LayerNormalization()

#         self.feed_forward = keras.Sequential([
#             layers.Dense(32, activation="relu"),
#             layers.Dense(16)
#         ])

#         self.norm2 = layers.LayerNormalization()
#         self.output_layer = layers.Dense(vocab_size)

#     def call(self, token_ids, training=False):

#         sequence_length = tf.shape(token_ids)[1]

#         positions = tf.range(sequence_length)

#         x = (
#             self.token_embedding(token_ids)
#             + self.position_embedding(positions)
#         )

#         attention_output = self.attention(
#             query=x,
#             value=x,
#             key=x,
#             use_causal_mask=True,
#             training=training
#         )

#         x = self.norm1(x + attention_output)

#         ff_output = self.feed_forward(
#             x,
#             training=training
#         )

#         x = self.norm2(x + ff_output)

#         return self.output_layer(x)


# model = DecoderOnlyTransformer(
#     vocab_size=vocab_size,
#     max_length=MAX_LENGTH - 1
# )


# # -----------------------------------------------
# # 4. Training Phase
# # -----------------------------------------------

# loss_function = keras.losses.SparseCategoricalCrossentropy(
#     from_logits=True,
#     reduction="none"
# )

# optimizer = keras.optimizers.Adam(learning_rate=0.001)

# for epoch in range(50):

#     with tf.GradientTape() as tape:

#         logits = model(x_train, training=True)

#         token_losses = loss_function(y_train, logits)

#         # Ignore padding tokens in the training loss.
#         valid_tokens = tf.cast(
#             tf.not_equal(y_train, PAD_ID),
#             tf.float32
#         )

#         loss = tf.reduce_sum(
#             token_losses * valid_tokens
#         ) / tf.maximum(
#             tf.reduce_sum(valid_tokens), 1.0
#         )

#     gradients = tape.gradient(
#         loss,
#         model.trainable_variables
#     )

#     optimizer.apply_gradients(
#         zip(gradients, model.trainable_variables)
#     )


# # -----------------------------------------------
# # 5. Autoregressive Text Generation
# # -----------------------------------------------

# def generate_text(prompt, num_tokens=3):

#     # Start with the user's prompt.
#     generated_ids = vectorizer(
#         tf.constant([prompt])
#     )[0]

#     # Remove padding, keeping only actual prompt tokens.
#     generated_ids = tf.boolean_mask(
#         generated_ids,
#         tf.not_equal(generated_ids, PAD_ID)
#     )

#     for step in range(num_tokens):

#         # Keep the most recent tokens within model limits.
#         model_input = generated_ids[-(MAX_LENGTH - 1):]
#         model_input = tf.expand_dims(model_input, axis=0)

#         # Predict using trained weights; do not update them.
#         logits = model(model_input, training=False)

#         # Get predictions at the last actual input position.
#         next_token_logits = logits[0, -1, :]

#         # Do not generate padding or unknown tokens.
#         blocked_ids = [PAD_ID, 1]

#         blocked_mask = tf.reduce_any(
#             tf.equal(
#                 tf.range(vocab_size)[:, tf.newaxis],
#                 tf.constant(blocked_ids)[tf.newaxis, :]
#             ),
#             axis=1
#         )

#         next_token_logits = tf.where(
#             blocked_mask,
#             tf.constant(-1e9, dtype=next_token_logits.dtype),
#             next_token_logits
#         )

#         # Select exactly one next token.
#         next_token_id = tf.argmax(
#             next_token_logits,
#             output_type=tf.int32
#         )

#         next_token = vocab[int(next_token_id.numpy())]

#         print(f"Step {step + 1}: {next_token}")

#         # Feed the generated token back for the next prediction.
#         generated_ids = tf.concat(
#             [generated_ids, [next_token_id]],
#             axis=0
#         )

#     # Convert the final token sequence back into text.
#     return " ".join(
#         vocab[int(token_id)]
#         for token_id in generated_ids.numpy()
#     )


# # -----------------------------------------------
# # 6. Run Generation
# # -----------------------------------------------

# prompt = "i love"

# result = generate_text(
#     prompt,
#     num_tokens=3
# )

# print("\nPrompt:", prompt)
# print("Generated text:", result)



# ==================================
# ==================================
# ==================================
# ==================================
# ==================================
# ==================================
# 5
# LLM Training Fundamentals
# 17 topics

# 0/17

# 1. Training Pipeline

# 2. Forward Pass

# 3. Backpropagation

# 4. Gradients

# 5. Gradient Descent

# 6. Optimizers (SGD and AdamW — basic concepts)

# 7. Learning Rate

# 8. Batch Size

# 9. Training Steps

# 10. Epochs

# 11. Training Data Batches

# 12. Training Loss

# 13. Validation Dataset

# 14. Validation Loss

# 15. Overfitting and Underfitting

# 16. Training vs Inference

# 17. Trainable Parameters  Parametersvs Frozen
# import numpy as np
# import tensorflow as tf

# from tensorflow import keras
# from tensorflow.keras import layers, regularizers


# # ============================================================
# # 1. CONFIGURATION
# # ============================================================

# MASK_TOKEN = "[MASK]"
# PAD_ID = 0

# MAX_LENGTH = 6

# EMBED_DIM = 32
# NUM_HEADS = 2
# FF_DIM = 64
# NUM_BLOCKS = 2

# BATCH_SIZE = 2
# EPOCHS = 100

# LEARNING_RATE = 0.001

# DROPOUT_RATE = 0.1
# L2_RATE = 0.0001

# EARLY_STOPPING_PATIENCE = 10
# MIN_DELTA = 0.001

# # False: train all Decoder Blocks.
# # True: freeze Decoder Blocks and train the remaining layers.
# FREEZE_DECODER_BLOCKS = False

# # This threshold is only an educational diagnostic.
# # Its appropriate value depends on the dataset and task.
# UNDERFITTING_LOSS_THRESHOLD = 1.5


# # ============================================================
# # 2. DATASET
# # ============================================================

# train_text = [
#     "i love ai",
#     "i love coding",
#     "i like ai",
#     "i like coding",
#     "i love machine learning",
#     "machine learning is useful"
# ]

# validation_text = [
#     "i love ai",
#     "i like coding"
# ]


# # ============================================================
# # 3. TOKENIZATION
# # ============================================================

# vectorizer = layers.TextVectorization(
#     max_tokens=100,
#     output_mode="int",
#     output_sequence_length=MAX_LENGTH,
#     standardize=None,
#     split="whitespace"
# )

# # Learn the vocabulary using training text only.
# vectorizer.adapt(
#     tf.constant(train_text + [MASK_TOKEN])
# )

# vocab = vectorizer.get_vocabulary()

# mask_id = vocab.index(MASK_TOKEN)

# vocab_size = len(vocab)

# print("Vocabulary:", vocab)
# print("Vocabulary Size:", vocab_size)
# print("MASK Token ID:", mask_id)


# # ============================================================
# # 4. CONVERT TEXT INTO TOKEN IDs
# # ============================================================

# original_train_tokens = vectorizer(
#     tf.constant(train_text)
# )

# original_validation_tokens = vectorizer(
#     tf.constant(validation_text)
# )


# # ============================================================
# # 5. CREATE MASKED DATA
# # ============================================================

# def create_masked_data(
#     original_tokens,
#     mask_id,
#     pad_id=0,
#     seed=42
# ):

#     original_ids = original_tokens.numpy()

#     # Copy original tokens to create model inputs.
#     masked_ids = original_ids.copy()

#     # True means that the token will be masked
#     # and its prediction will contribute to the loss.
#     selected_positions = np.zeros_like(
#         original_ids,
#         dtype=bool
#     )

#     rng = np.random.default_rng(seed)

#     for row in range(original_ids.shape[0]):

#         # Find positions that are not padding.
#         valid_positions = np.where(
#             original_ids[row] != pad_id
#         )[0]

#         if len(valid_positions) == 0:
#             continue

#         # Select approximately 30% of valid tokens.
#         number_to_mask = max(
#             1,
#             int(round(len(valid_positions) * 0.30))
#         )

#         positions = rng.choice(
#             valid_positions,
#             size=min(
#                 number_to_mask,
#                 len(valid_positions)
#             ),
#             replace=False
#         )

#         selected_positions[row, positions] = True

#     # Replace selected input tokens with [MASK].
#     masked_ids[selected_positions] = mask_id

#     # x contains masked input token IDs.
#     x = tf.constant(
#         masked_ids,
#         dtype=tf.int32
#     )

#     # y contains original token IDs.
#     y = original_tokens

#     # 1.0 = calculate loss at this position.
#     # 0.0 = ignore this position during loss calculation.
#     loss_mask = tf.constant(
#         selected_positions,
#         dtype=tf.float32
#     )

#     return x, y, loss_mask


# # ============================================================
# # 6. PREPARE TRAINING AND VALIDATION DATA
# # ============================================================

# x_train, y_train, loss_mask = create_masked_data(
#     original_train_tokens,
#     mask_id,
#     PAD_ID,
#     seed=42
# )

# x_validation, y_validation, validation_loss_mask = (
#     create_masked_data(
#         original_validation_tokens,
#         mask_id,
#         PAD_ID,
#         seed=123
#     )
# )

# print("\nTraining Input Shape:", x_train.shape)
# print("Training Target Shape:", y_train.shape)

# print("Validation Input Shape:", x_validation.shape)
# print("Validation Target Shape:", y_validation.shape)


# # ============================================================
# # 7. POSITIONAL EMBEDDING
# # ============================================================

# class PositionalEmbedding(layers.Layer):

#     def __init__(
#         self,
#         vocab_size,
#         embed_dim,
#         max_length,
#         **kwargs
#     ):

#         super().__init__(**kwargs)

#         self.token_embedding = layers.Embedding(
#             input_dim=vocab_size,
#             output_dim=embed_dim,
#             embeddings_regularizer=regularizers.l2(
#                 L2_RATE
#             )
#         )

#         self.position_embedding = layers.Embedding(
#             input_dim=max_length,
#             output_dim=embed_dim
#         )

#     def call(self, token_ids):

#         sequence_length = tf.shape(token_ids)[1]

#         positions = tf.range(
#             start=0,
#             limit=sequence_length,
#             delta=1
#         )

#         token_vectors = self.token_embedding(
#             token_ids
#         )

#         position_vectors = self.position_embedding(
#             positions
#         )

#         # Add token and position information.
#         return token_vectors + position_vectors


# # ============================================================
# # 8. DECODER BLOCK
# # ============================================================

# class DecoderBlock(layers.Layer):

#     def __init__(
#         self,
#         embed_dim,
#         num_heads,
#         ff_dim,
#         dropout_rate=0.1,
#         **kwargs
#     ):

#         super().__init__(**kwargs)

#         self.attention = layers.MultiHeadAttention(
#             num_heads=num_heads,
#             key_dim=embed_dim // num_heads,
#             dropout=dropout_rate
#         )

#         self.feed_forward = keras.Sequential(
#             [
#                 layers.Dense(
#                     ff_dim,
#                     activation="relu",
#                     kernel_regularizer=regularizers.l2(
#                         L2_RATE
#                     )
#                 ),

#                 layers.Dense(
#                     embed_dim,
#                     kernel_regularizer=regularizers.l2(
#                         L2_RATE
#                     )
#                 )
#             ]
#         )

#         self.attention_dropout = layers.Dropout(
#             dropout_rate
#         )

#         self.ffn_dropout = layers.Dropout(
#             dropout_rate
#         )

#         self.norm1 = layers.LayerNormalization()

#         self.norm2 = layers.LayerNormalization()

#     def call(
#         self,
#         x,
#         token_ids,
#         training=False
#     ):

#         # Ignore padding tokens as attention keys.
#         padding_mask = tf.not_equal(
#             token_ids,
#             PAD_ID
#         )
    
#         # Shape: (batch_size, 1, sequence_length)
#         padding_mask = padding_mask[:, tf.newaxis, :]

#         # Causal attention prevents looking at future positions.
#         attention_output = self.attention(
#             query=x,
#             value=x,
#             key=x,
#             attention_mask=padding_mask,
#             use_causal_mask=True,
#             training=training
#         )

#         attention_output = self.attention_dropout(
#             attention_output,
#             training=training
#         )

#         # Residual connection and normalization.
#         x = self.norm1(
#             x + attention_output
#         )

#         # Feed-forward network.
#         ffn_output = self.feed_forward(
#             x,
#             training=training
#         )

#         ffn_output = self.ffn_dropout(
#             ffn_output,
#             training=training
#         )

#         # Residual connection and normalization.
#         return self.norm2(
#             x + ffn_output
#         )


# # ============================================================
# # 9. DECODER-ONLY TRANSFORMER MODEL
# # ============================================================

# class DecoderOnlyTransformer(keras.Model):

#     def __init__(
#         self,
#         vocab_size,
#         max_length,
#         embed_dim,
#         num_heads,
#         ff_dim,
#         num_blocks,
#         dropout_rate=0.1,
#         **kwargs
#     ):

#         super().__init__(**kwargs)

#         self.embedding = PositionalEmbedding(
#             vocab_size,
#             embed_dim,
#             max_length
#         )

#         self.embedding_dropout = layers.Dropout(
#             dropout_rate
#         )

#         self.decoder_blocks = [
#             DecoderBlock(
#                 embed_dim=embed_dim,
#                 num_heads=num_heads,
#                 ff_dim=ff_dim,
#                 dropout_rate=dropout_rate
#             )
#             for _ in range(num_blocks)
#         ]

#         self.output_layer = layers.Dense(
#             vocab_size,
#             kernel_regularizer=regularizers.l2(
#                 L2_RATE
#             )
#         )

#     def call(
#         self,
#         token_ids,
#         training=False
#     ):

#         # Step 1: Token and positional embeddings.
#         x = self.embedding(token_ids)

#         x = self.embedding_dropout(
#             x,
#             training=training
#         )

#         # Step 2: Pass through Decoder Blocks.
#         for decoder_block in self.decoder_blocks:

#             x = decoder_block(
#                 x,
#                 token_ids,
#                 training=training
#             )  

#         # Step 3: Generate vocabulary logits.
#         logits = self.output_layer(x)

#         return logits


# # ============================================================
# # 10. CREATE MODEL
# # ============================================================

# model = DecoderOnlyTransformer(
#     vocab_size=vocab_size,
#     max_length=MAX_LENGTH,
#     embed_dim=EMBED_DIM,
#     num_heads=NUM_HEADS,
#     ff_dim=FF_DIM,
#     num_blocks=NUM_BLOCKS,
#     dropout_rate=DROPOUT_RATE
# )

# # Build model before inspecting variables or saving weights.
# _ = model(x_train[:1], training=False)


# # ============================================================
# # 11. TRAINABLE VS FROZEN PARAMETERS
# # ============================================================

# # Optional experiment:
# # Freeze Decoder Blocks if the configuration flag is True.

# for decoder_block in model.decoder_blocks:

#     decoder_block.trainable = (
#         not FREEZE_DECODER_BLOCKS
#     )

# trainable_parameters = sum(
#     int(tf.size(variable).numpy())
#     for variable in model.trainable_variables
# )

# total_parameters = sum(
#     int(tf.size(variable).numpy())
#     for variable in model.variables
# )

# print("\nTotal Parameters:", total_parameters)

# print(
#     "Trainable Parameters:",
#     trainable_parameters
# )

# print(
#     "Frozen Parameters:",
#     total_parameters - trainable_parameters
# )

# print(
#     "Decoder Blocks Frozen:",
#     FREEZE_DECODER_BLOCKS
# )


# # ============================================================
# # 12. LOSS FUNCTION AND OPTIMIZER
# # ============================================================

# token_loss_fn = keras.losses.SparseCategoricalCrossentropy(
#     from_logits=True,
#     reduction="none"
# )

# optimizer = keras.optimizers.Adam(
#     learning_rate=LEARNING_RATE
# )


# # ============================================================
# # 13. CREATE TRAINING BATCHES
# # ============================================================

# train_dataset = tf.data.Dataset.from_tensor_slices(
#     (
#         x_train,
#         y_train,
#         loss_mask
#     )
# )

# train_dataset = train_dataset.shuffle(
#     buffer_size=len(train_text),
#     seed=42
# )

# train_dataset = train_dataset.batch(
#     BATCH_SIZE
# )


# # ============================================================
# # 14. TRAINING CONFIGURATION
# # ============================================================

# best_validation_loss = float("inf")

# best_weights_path = "best_model.weights.h5"

# epochs_without_improvement = 0

# training_history = []

# validation_history = []


# # ============================================================
# # 15. TRAINING LOOP
# #     OVERFITTING / UNDERFITTING TECHNIQUES
# # ============================================================

# for epoch in range(EPOCHS):

#     # --------------------------------------------------------
#     # TRAINING PHASE
#     # --------------------------------------------------------

#     total_training_loss = 0.0

#     total_training_masked_tokens = 0.0

#     for x_batch, y_batch, mask_batch in train_dataset:

#         with tf.GradientTape() as tape:

#             # Forward pass.
#             logits = model(
#                 x_batch,
#                 training=True
#             )

#             # Calculate loss for every token position.
#             token_losses = token_loss_fn(
#                 y_batch,
#                 logits
#             )

#             # Keep loss only at selected masked positions.
#             masked_losses = (
#                 token_losses * mask_batch
#             )

#             loss_sum = tf.reduce_sum(
#                 masked_losses
#             )

#             masked_token_count = tf.reduce_sum(
#                 mask_batch
#             )

#             # Average loss over selected tokens.
#             data_loss = (
#                 loss_sum
#                 / tf.maximum(
#                     masked_token_count,
#                     1.0
#                 )
#             )

#             # L2 regularization losses, if present.
#             if model.losses:

#                 regularization_loss = tf.add_n(
#                     model.losses
#                 )

#             else:

#                 regularization_loss = tf.constant(
#                     0.0,
#                     dtype=tf.float32
#                 )

#             # Total loss used for gradient calculation.
#             training_loss = (
#                 data_loss + regularization_loss
#             )

#         # Calculate gradients only for trainable variables.
#         trainable_variables = model.trainable_variables

#         gradients = tape.gradient(
#             training_loss,
#             trainable_variables
#         )

#         # Ignore any variables that have no gradient.
#         gradient_variable_pairs = [
#             (gradient, variable)
#             for gradient, variable in zip(
#                 gradients,
#                 trainable_variables
#             )
#             if gradient is not None
#         ]

#         # Update trainable parameters.
#         if gradient_variable_pairs:

#             optimizer.apply_gradients(
#                 gradient_variable_pairs
#             )

#         # Accumulate data loss for epoch reporting.
#         total_training_loss += loss_sum.numpy()

#         total_training_masked_tokens += (
#             masked_token_count.numpy()
#         )

#     # Average data loss over all masked tokens in the epoch.
#     epoch_training_loss = (
#         total_training_loss
#         / max(
#             total_training_masked_tokens,
#             1.0
#         )
#     )

#     training_history.append(
#         epoch_training_loss
#     )

#     # --------------------------------------------------------
#     # VALIDATION PHASE
#     # --------------------------------------------------------

#     # No optimizer updates occur in this phase.
#     validation_logits = model(
#         x_validation,
#         training=False
#     )

#     validation_token_losses = token_loss_fn(
#         y_validation,
#         validation_logits
#     )

#     masked_validation_losses = (
#         validation_token_losses
#         * validation_loss_mask
#     )

#     validation_loss_sum = tf.reduce_sum(
#         masked_validation_losses
#     )

#     validation_masked_token_count = tf.reduce_sum(
#         validation_loss_mask
#     )

#     validation_data_loss = (
#         validation_loss_sum
#         / tf.maximum(
#             validation_masked_token_count,
#             1.0
#         )
#     )

#     # Include regularization when reporting validation loss.
#     if model.losses:

#         validation_regularization_loss = tf.add_n(
#             model.losses
#         )

#     else:

#         validation_regularization_loss = tf.constant(
#             0.0,
#             dtype=tf.float32
#         )

#     validation_loss = (
#         validation_data_loss
#         + validation_regularization_loss
#     )

#     validation_loss_value = float(
#         validation_loss.numpy()
#     )

#     validation_history.append(
#         validation_loss_value
#     )

#     # --------------------------------------------------------
#     # OVERFITTING MONITORING
#     # --------------------------------------------------------

#     if (
#         epoch == 0
#         or (epoch + 1) % 10 == 0
#     ):

#         print(
#             f"Epoch {epoch + 1:3d} | "
#             f"Training Loss: {epoch_training_loss:.4f} | "
#             f"Validation Loss: {validation_loss_value:.4f}"
#         )

#     # --------------------------------------------------------
#     # BEST MODEL SAVING
#     # --------------------------------------------------------

#     if (
#         validation_loss_value
#         < best_validation_loss - MIN_DELTA
#     ):

#         best_validation_loss = (
#             validation_loss_value
#         )

#         epochs_without_improvement = 0

#         # Save the best model weights.
#         model.save_weights(
#             best_weights_path
#         )

#     else:

#         epochs_without_improvement += 1

#     # --------------------------------------------------------
#     # EARLY STOPPING
#     # --------------------------------------------------------

#     if (
#         epochs_without_improvement
#         >= EARLY_STOPPING_PATIENCE
#     ):

#         print(
#             "\nEarly Stopping triggered."
#         )

#         print(
#             "Validation loss stopped improving."
#         )

#         break


# # ============================================================
# # 16. RESTORE BEST MODEL
# # ============================================================

# # Restore the weights with the lowest validation loss.
# model.load_weights(
#     best_weights_path
# )

# print(
#     "\nBest Validation Loss:",
#     round(best_validation_loss, 4)
# )


# # ============================================================
# # 17. OVERFITTING / UNDERFITTING DIAGNOSTICS
# # ============================================================

# final_training_loss = training_history[-1]

# final_validation_loss = validation_history[-1]

# print("\nTraining Diagnostics")

# print(
#     "Last Training Loss:",
#     round(final_training_loss, 4)
# )

# print(
#     "Last Validation Loss:",
#     round(final_validation_loss, 4)
# )

# # A validation loss substantially above training loss
# # can indicate possible overfitting.
# if (
#     final_validation_loss
#     > final_training_loss + 0.5
# ):

#     print(
#         "Possible Overfitting: validation loss "
#         "is substantially higher than training loss."
#     )

# else:

#     print(
#         "No large final train-validation loss gap detected."
#     )

# # This is only a rough educational heuristic.
# if (
#     final_training_loss > UNDERFITTING_LOSS_THRESHOLD
#     and final_validation_loss > UNDERFITTING_LOSS_THRESHOLD
# ):

#     print(
#         "Possible Underfitting: both losses remain high. "
#         "Check the threshold, model, and dataset."
#     )

# else:

#     print(
#         "The configured underfitting threshold was not "
#         "exceeded by both losses."
#     )


# # ============================================================
# # 18. INFERENCE FUNCTION
# # ============================================================

# def predict_masked_token(text):

#     # Convert new text into token IDs.
#     token_ids = vectorizer(
#         tf.constant([text])
#     )

#     # Find positions containing [MASK].
#     mask_positions = tf.where(
#         tf.equal(
#             token_ids[0],
#             mask_id
#         )
#     )

#     if int(tf.shape(mask_positions)[0].numpy()) == 0:

#         raise ValueError(
#             "Input must contain the [MASK] token."
#         )

#     # Inference: no optimizer update.
#     logits = model(
#         token_ids,
#         training=False
#     )

#     # Use the logits at the first masked position.
#     mask_position = int(
#         mask_positions[0, 0].numpy()
#     )

#     token_logits = logits[
#         0,
#         mask_position,
#         :
#     ]

#     # Prevent PAD from being predicted.
#     token_logits = tf.where(
#         tf.range(vocab_size) == PAD_ID,
#         tf.constant(-1e9, dtype=token_logits.dtype),
#         token_logits
#     )

#     # Prevent [MASK] from being predicted as the answer.
#     token_logits = tf.where(
#         tf.range(vocab_size) == mask_id,
#         tf.constant(-1e9, dtype=token_logits.dtype),
#         token_logits
#     )

#     # Convert the highest-scoring token ID to text.
#     predicted_id = int(
#         tf.argmax(
#             token_logits
#         ).numpy()
#     )

#     predicted_token = vocab[predicted_id]

#     return predicted_token


# # ============================================================
# # 19. TEST INFERENCE
# # ============================================================

# test_input = "i [MASK] ai"

# predicted_token = predict_masked_token(
#     test_input
# )

# print("\nInference Test")

# print("Input:", test_input)

# print("Predicted Token:", predicted_token)
# ====================
# ====================
# ====================
# ====================
# pint 5 subtopic
# validation dataset and validation loss



# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers
# import numpy as np


# # =====================================================
# # 1. Dataset Split
# # =====================================================

# train_text = [
#     "i love ai",
#     "i love coding",
#     "i like ai",
#     "i like coding"
# ]

# validation_text = [
#     "i love ai",
#     "i like coding"
# ]

# MASK_TOKEN = "[MASK]"
# PAD_ID = 0
# MAX_LENGTH = 6


# # =====================================================
# # 2. Tokenizer and Vocabulary
# # =====================================================

# vectorizer = layers.TextVectorization(
#     max_tokens=100,
#     output_mode="int",
#     output_sequence_length=MAX_LENGTH,
#     standardize=None,
#     split="whitespace"
# )

# # Fit tokenizer only on training data
# vectorizer.adapt(
#     tf.constant(train_text + [MASK_TOKEN])
# )

# vocab = vectorizer.get_vocabulary()

# mask_id = vocab.index(MASK_TOKEN)
# vocab_size = len(vocab)

# print("Vocabulary:", vocab)
# print("Vocabulary Size:", vocab_size)
# print("MASK ID:", mask_id)


# # =====================================================
# # 3. Convert Text into Token IDs
# # =====================================================

# original_train_tokens = vectorizer(
#     tf.constant(train_text)
# )

# original_validation_tokens = vectorizer(
#     tf.constant(validation_text)
# )

# print("\nOriginal Training Token IDs:")
# print(original_train_tokens.numpy())

# print("\nOriginal Validation Token IDs:")
# print(original_validation_tokens.numpy())


# # =====================================================
# # 4. Create Masked Inputs and Loss Masks
# # =====================================================

# def create_masked_data(
#     original_tokens,
#     mask_id,
#     pad_id=0,
#     seed=42
# ):

#     original_ids = original_tokens.numpy()

#     masked_ids = original_ids.copy()

#     selected_positions = np.zeros_like(
#         original_ids,
#         dtype=bool
#     )

#     rng = np.random.default_rng(seed)

#     for row in range(original_ids.shape[0]):

#         # Find non-padding positions
#         valid_positions = np.where(
#             original_ids[row] != pad_id
#         )[0]

#         if len(valid_positions) == 0:
#             continue

#         # Select approximately 30% of valid tokens
#         number_to_mask = max(
#             1,
#             int(round(len(valid_positions) * 0.30))
#         )

#         positions = rng.choice(
#             valid_positions,
#             size=min(
#                 number_to_mask,
#                 len(valid_positions)
#             ),
#             replace=False
#         )

#         selected_positions[
#             row, positions
#         ] = True

#     # Replace selected tokens with MASK
#     masked_ids[selected_positions] = mask_id

#     x = tf.constant(
#         masked_ids,
#         dtype=tf.int32
#     )

#     # Original tokens are the correct targets
#     y = original_tokens

#     # 1 = calculate loss; 0 = ignore loss
#     loss_mask = tf.constant(
#         selected_positions,
#         dtype=tf.float32
#     )

#     return x, y, loss_mask


# # Create training masked data
# x_train, y_train, loss_mask = create_masked_data(
#     original_train_tokens,
#     mask_id,
#     PAD_ID,
#     seed=42
# )

# # Create validation masked data independently
# x_validation, y_validation, validation_loss_mask = (
#     create_masked_data(
#         original_validation_tokens,
#         mask_id,
#         PAD_ID,
#         seed=123
#     )
# )

# print("\nMasked Training Inputs:")
# print(x_train.numpy())

# print("\nTraining Loss Mask:")
# print(loss_mask.numpy())

# print("\nMasked Validation Inputs:")
# print(x_validation.numpy())

# print("\nValidation Loss Mask:")
# print(validation_loss_mask.numpy())


# # =====================================================
# # 5. Positional Embedding
# # =====================================================

# class PositionalEmbedding(layers.Layer):

#     def __init__(
#         self,
#         vocab_size,
#         max_length,
#         embed_dim
#     ):

#         super().__init__()

#         self.token_embedding = layers.Embedding(
#             input_dim=vocab_size,
#             output_dim=embed_dim
#         )

#         self.position_embedding = layers.Embedding(
#             input_dim=max_length,
#             output_dim=embed_dim
#         )

#     def call(self, x):

#         length = tf.shape(x)[1]

#         positions = tf.range(
#             start=0,
#             limit=length,
#             delta=1
#         )

#         token_vectors = self.token_embedding(x)

#         position_vectors = self.position_embedding(
#             positions
#         )

#         return token_vectors + position_vectors


# # =====================================================
# # 6. Decoder Block
# # =====================================================

# class DecoderBlock(layers.Layer):

#     def __init__(
#         self,
#         embed_dim,
#         num_heads,
#         ff_dim
#     ):

#         super().__init__()

#         self.attention = layers.MultiHeadAttention(
#             num_heads=num_heads,
#             key_dim=embed_dim // num_heads
#         )

#         self.ffn = keras.Sequential([
#             layers.Dense(
#                 ff_dim,
#                 activation="relu"
#             ),
#             layers.Dense(embed_dim)
#         ])

#         self.norm1 = layers.LayerNormalization()
#         self.norm2 = layers.LayerNormalization()

#     def call(self, x):

#         # Causal self-attention
#         attention_output = self.attention(
#             query=x,
#             key=x,
#             value=x,
#             use_causal_mask=True
#         )

#         # Residual connection and normalization
#         x = self.norm1(
#             x + attention_output
#         )

#         # Feed-forward network
#         ffn_output = self.ffn(x)

#         # Residual connection and normalization
#         x = self.norm2(
#             x + ffn_output
#         )

#         return x


# # =====================================================
# # 7. Decoder-Only Transformer
# # =====================================================

# class DecoderOnlyTransformer(keras.Model):

#     def __init__(
#         self,
#         vocab_size,
#         max_length,
#         embed_dim,
#         num_heads,
#         ff_dim,
#         num_blocks
#     ):

#         super().__init__()

#         self.embedding = PositionalEmbedding(
#             vocab_size,
#             max_length,
#             embed_dim
#         )

#         self.decoder_blocks = [
#             DecoderBlock(
#                 embed_dim,
#                 num_heads,
#                 ff_dim
#             )
#             for _ in range(num_blocks)
#         ]

#         self.output_layer = layers.Dense(
#             vocab_size
#         )

#     def call(self, x):

#         x = self.embedding(x)

#         for block in self.decoder_blocks:
#             x = block(x)

#         return self.output_layer(x)


# # =====================================================
# # 8. Create Model
# # =====================================================

# model = DecoderOnlyTransformer(
#     vocab_size=vocab_size,
#     max_length=MAX_LENGTH,
#     embed_dim=32,
#     num_heads=2,
#     ff_dim=64,
#     num_blocks=2
# )


# # =====================================================
# # 9. Loss Function and Optimizer
# # =====================================================

# token_loss_fn = keras.losses.SparseCategoricalCrossentropy(
#     from_logits=True,
#     reduction="none"
# )

# optimizer = keras.optimizers.Adam(
#     learning_rate=0.001
# )


# # =====================================================
# # 10. Create Training Batches
# # =====================================================

# batch_size = 2

# train_dataset = tf.data.Dataset.from_tensor_slices(
#     (
#         x_train,
#         y_train,
#         loss_mask
#     )
# )

# train_dataset = train_dataset.batch(
#     batch_size
# )


# # =====================================================
# # 11. Training and Validation Loop
# # =====================================================

# epochs = 100

# for epoch in range(epochs):

#     # -----------------------------------------------
#     # Training Phase
#     # -----------------------------------------------

#     total_training_loss = 0.0
#     total_training_masked_tokens = 0.0

#     for x_batch, y_batch, mask_batch in train_dataset:

#         with tf.GradientTape() as tape:

#             # Forward pass
#             logits = model(x_batch)

#             # Calculate loss for every token
#             token_losses = token_loss_fn(
#                 y_batch,
#                 logits
#             )

#             # Keep loss only at selected masked positions
#             masked_losses = (
#                 token_losses * mask_batch
#             )

#             loss_sum = tf.reduce_sum(
#                 masked_losses
#             )

#             masked_token_count = tf.reduce_sum(
#                 mask_batch
#             )

#             training_loss = (
#                 loss_sum
#                 / tf.maximum(
#                     masked_token_count,
#                     1.0
#                 )
#             )

#         # Calculate gradients
#         gradients = tape.gradient(
#             training_loss,
#             model.trainable_variables
#         )

#         # Update model weights
#         optimizer.apply_gradients(
#             zip(
#                 gradients,
#                 model.trainable_variables
#             )
#         )

#         # Accumulate loss for epoch-level average
#         total_training_loss += loss_sum.numpy()

#         total_training_masked_tokens += (
#             masked_token_count.numpy()
#         )

#     epoch_training_loss = (
#         total_training_loss
#         / max(
#             total_training_masked_tokens,
#             1.0
#         )
#     )

#     # -----------------------------------------------
#     # Validation Phase
#     # -----------------------------------------------

#     # No GradientTape and no optimizer update
#     validation_logits = model(
#         x_validation,
#         training=False
#     )

#     validation_token_losses = token_loss_fn(
#         y_validation,
#         validation_logits
#     )

#     # Calculate loss only at masked validation positions
#     masked_validation_losses = (
#         validation_token_losses
#         * validation_loss_mask
#     )

#     validation_loss_sum = tf.reduce_sum(
#         masked_validation_losses
#     )

#     validation_masked_token_count = tf.reduce_sum(
#         validation_loss_mask
#     )

#     validation_loss = (
#         validation_loss_sum
#         / tf.maximum(
#             validation_masked_token_count,
#             1.0
#         )
#     )

#     # -----------------------------------------------
#     # Print Results
#     # -----------------------------------------------

#     if epoch == 0 or (epoch + 1) % 10 == 0:

#         print(
#             f"Epoch {epoch + 1:3d} | "
#             f"Training Loss: {epoch_training_loss:.4f} | "
#             f"Validation Loss: {validation_loss.numpy():.4f}"
#         )


# # =====================================================
# # 12. Test Masked-Token Prediction
# # =====================================================

# test_text = ["i [MASK] ai"]

# test_tokens = vectorizer(
#     tf.constant(test_text)
# )

# test_logits = model(
#     test_tokens,
#     training=False
# )

# test_ids = test_tokens.numpy()[0]

# for position, token_id in enumerate(test_ids):

#     if token_id == mask_id:

#         position_logits = test_logits[0, position]

#         # Prevent PAD and MASK from being predicted
#         position_logits = tf.tensor_scatter_nd_update(
#             position_logits,
#             indices=[
#                 [PAD_ID],
#                 [mask_id]
#             ],
#             updates=[
#                 -1e9,
#                 -1e9
#             ]
#         )

#         predicted_id = tf.argmax(
#             position_logits
#         ).numpy()

#         predicted_token = vocab[predicted_id]

#         print(
#             f"\nMasked position {position}: "
#             f"Predicted token = {predicted_token}"
#         )

# ======================================
# ======================================
# ======================================
# ======================================
# ======================================
# ======================================
# ======================================
# 4
# Language Modeling Objectives
# 11 topics

# 0/11

# 1. Training Objective

# 2. Next-Token Prediction

# 3. Causal Language Modeling

# 4. Masked Language Modeling

# 5. Encoder–Decoder Language Modeling

# 6. Input Tokens and Target Tokens

# 7. Teacher Forcing

# 8. Causal Attention Masking

# 9. Cross-Entropy Loss

# 10. Negative Log-Likelihood (NLL)

# 11. Token-Level vs Sequence-Level Loss

# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers
# import numpy as np


# # =========================================================
# # 1. Dataset
# # =========================================================

# text = [
#     "i love ai",
#     "i love coding",
#     "i like ai",
#     "i like coding",
#     "i love machine learning",
#     "machine learning is useful"
# ]


# # =========================================================
# # 2. Tokenizer
# # =========================================================

# # Reserve special tokens in the vocabulary:
# # [PAD]  = 0
# # [UNK]  = 1
# # [MASK] = 2

# MASK_TOKEN = "[MASK]"
# PAD_ID = 0
# UNK_ID = 1
# MASK_ID = 2

# vectorizer = layers.TextVectorization(
#     max_tokens=100,
#     output_mode="int",
#     output_sequence_length=6,
#     standardize=None,
#     split="whitespace"
# )

# # Add special tokens to the dataset vocabulary.
# # TextVectorization reserves ID 0 for padding and ID 1 for OOV.
# vectorizer.adapt(
#     tf.constant(
#         text + [MASK_TOKEN]
#     )
# )

# vocab = vectorizer.get_vocabulary()

# # Find the token ID for [MASK].
# mask_id = vocab.index(MASK_TOKEN)

# vocab_size = len(vocab)

# print("Vocabulary:", vocab)
# print("Vocabulary Size:", vocab_size)
# print("MASK ID:", mask_id)


# # =========================================================
# # 3. Convert Original Text into Token IDs
# # =========================================================

# original_tokens = vectorizer(
#     tf.constant(text)
# )

# print("\nOriginal Token IDs:")
# print(original_tokens.numpy())


# # =========================================================
# # 4. Create Masked Inputs and Original Targets
# # =========================================================

# # Convert original tokens into a NumPy array.
# original_ids = original_tokens.numpy()

# # Create input tokens by copying original tokens.
# masked_ids = original_ids.copy()

# # Create a mask to identify which positions were selected.
# selected_positions = np.zeros_like(
#     original_ids,
#     dtype=bool
# )

# # Use a fixed seed so the example is reproducible.
# rng = np.random.default_rng(seed=42)

# # Select approximately 30% of non-padding positions.
# for row in range(original_ids.shape[0]):

#     valid_positions = np.where(
#         original_ids[row] != PAD_ID
#     )[0]

#     if len(valid_positions) == 0:
#         continue

#     number_to_mask = max(
#         1,
#         int(round(len(valid_positions) * 0.30))
#     )

#     positions = rng.choice(
#         valid_positions,
#         size=min(number_to_mask, len(valid_positions)),
#         replace=False
#     )

#     selected_positions[row, positions] = True

# # Replace selected input tokens with [MASK].
# masked_ids[selected_positions] = mask_id

# # The original tokens are the prediction targets.
# x_train = tf.constant(masked_ids, dtype=tf.int32)
# y_train = original_tokens

# # Only calculate loss at selected positions.
# loss_mask = tf.constant(
#     selected_positions,
#     dtype=tf.float32
# )

# print("\nMasked Input IDs:")
# print(x_train.numpy())

# print("\nOriginal Target IDs:")
# print(y_train.numpy())

# print("\nSelected Mask Positions:")
# print(selected_positions.astype(int))


# # =========================================================
# # 5. Positional Embedding
# # =========================================================

# class PositionalEmbedding(layers.Layer):
#     def __init__(self, vocab_size, max_length, embed_dim):
#         super().__init__()

#         self.token_embedding = layers.Embedding(
#             input_dim=vocab_size,
#             output_dim=embed_dim
#         )
     
#         self.position_embedding = layers.Embedding(
#             input_dim=max_length,
#             output_dim=embed_dim
#         )

#     def call(self, x):

#         length = tf.shape(x)[1]

#         positions = tf.range(
#             start=0,
#             limit=length,
#             delta=1
#         )

#         token_vectors = self.token_embedding(x)

#         position_vectors = self.position_embedding(
#             positions
#         )

#         return token_vectors + position_vectors


# # =========================================================
# # 6. Decoder Block
# # =========================================================

# class DecoderBlock(layers.Layer):

#     def __init__(self, embed_dim, num_heads, ff_dim):
#         super().__init__()

#         self.attention = layers.MultiHeadAttention(
#             num_heads=num_heads,
#             key_dim=embed_dim // num_heads
#         )

#         self.ffn = keras.Sequential([
#             layers.Dense(
#                 ff_dim,
#                 activation="relu"
#             ),
#             layers.Dense(embed_dim)
#         ])

#         self.norm1 = layers.LayerNormalization()
#         self.norm2 = layers.LayerNormalization()

#     def call(self, x):

#         # Causal attention: each position can only
#         # attend to itself and earlier positions.
#         attention_output = self.attention(
#             query=x,
#             key=x,
#             value=x,
#             use_causal_mask=True
#         )

#         x = self.norm1(
#             x + attention_output
#         )

#         ffn_output = self.ffn(x)

#         x = self.norm2(
#             x + ffn_output
#         )

#         return x


# # =========================================================
# # 7. Decoder-Only Transformer
# # =========================================================

# class DecoderOnlyTransformer(keras.Model):

#     def __init__(
#         self,
#         vocab_size,
#         max_length,
#         embed_dim,
#         num_heads,
#         ff_dim,
#         num_blocks
#     ):
#         super().__init__()

#         self.embedding = PositionalEmbedding(
#             vocab_size,
#             max_length,
#             embed_dim
#         )

#         self.decoder_blocks = [
#             DecoderBlock(
#                 embed_dim,
#                 num_heads,
#                 ff_dim
#             )
#             for _ in range(num_blocks)
#         ]

#         self.output_layer = layers.Dense(
#             vocab_size
#         )

#     def call(self, x):

#         x = self.embedding(x)

#         for block in self.decoder_blocks:
#             x = block(x)
    
#         return self.output_layer(x)


# # =========================================================
# # 8. Create Model
# # =========================================================

# max_length = 6
# embed_dim = 32
# num_heads = 2
# ff_dim = 64
# num_blocks = 2

# model = DecoderOnlyTransformer(
#     vocab_size=vocab_size,
#     max_length=max_length,
#     embed_dim=embed_dim,
#     num_heads=num_heads,
#     ff_dim=ff_dim,
#     num_blocks=num_blocks
# )


# # =========================================================
# # 9. Loss Function
# # =========================================================

# token_loss_fn = keras.losses.SparseCategoricalCrossentropy(
#     from_logits=True,
#     reduction="none"
# )

# optimizer = keras.optimizers.Adam(
#     learning_rate=0.001
# )


# # =========================================================
# # 10. MLM-Style Training Loop
# # =========================================================

# epochs = 100

# for epoch in range(epochs):

#     with tf.GradientTape() as tape:

#         # Forward pass using masked input.
#         logits = model(x_train)

#         # Calculate loss for every position.
#         token_losses = token_loss_fn(
#             y_train,
#             logits
#         )

#         # Keep loss only at selected mask positions.
#         masked_losses = token_losses * loss_mask

#         # Average loss over selected positions.
#         training_loss = (
#             tf.reduce_sum(masked_losses)
#             / tf.maximum(
#                 tf.reduce_sum(loss_mask),
#                 1.0
#             )
#         )

#     gradients = tape.gradient(
#         training_loss,
#         model.trainable_variables
#     )

#     optimizer.apply_gradients(
#         zip(
#             gradients,
#             model.trainable_variables
#         )
#     )

#     if epoch == 0 or (epoch + 1) % 20 == 0:

#         print(
#             f"Epoch {epoch + 1}, "
#             f"MLM-Style Loss: {training_loss.numpy():.4f}"
#         )


# # =========================================================
# # 11. Test Masked Token Prediction
# # =========================================================

# test_text = ["i [MASK] ai"]

# test_tokens = vectorizer(
#     tf.constant(test_text)
# )

# test_logits = model(
#     test_tokens,
#     training=False
# )

# test_ids = test_tokens.numpy()[0]

# print("\nTest Sentence: i [MASK] ai")
# print("\nPredictions:")

# for position, token_id in enumerate(test_ids):

#     if token_id == mask_id:

#         # Get vocabulary scores at the masked position.
#         position_logits = test_logits[0, position]

#         # Do not predict padding or [MASK] as the answer.
#         position_logits = tf.tensor_scatter_nd_update(
#             position_logits,
#             indices=[[PAD_ID], [mask_id]],
#             updates=[-1e9, -1e9]
#         )

#         predicted_id = tf.argmax(
#             position_logits
#         ).numpy()

#         predicted_token = vocab[predicted_id]

#         print(
#             f"Masked position {position}: "
#             f"Predicted token = {predicted_token}"
#         )
# ===============================================
# ===============================================
# ===============================================
# ===============================================
# ===============================================
# ===============================================
# ===============================================
# 2
# Tokenization & Text Processing
# 11 topics

# 0/11

# 1. Tokenization

# 2. Tokens

# 3. Token IDs

# 4. Vocabulary

# 5. Subword Tokenization (BPE, WordPiece — basic concepts)

# 6. Special Tokens

# 7. BOS and EOS Tokens

# 8. Padding Tokens and Attention Masks

# 9. Context Window

# 10. Sequence  Length

# 11. Token Count vs Word Count
# ===============================================================
# ===============================================================
# ===============================================================
# ===============================================================
# ===============================================================
# # # ============================================================
# # 1. IMPORTS
# # ============================================================

# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers


# # ============================================================
# # 2. DATASET
# # ============================================================

# text = [
#     "i love ai",
#     "i love coding",
#     "i like ai",
#     "i like coding",
#     "i love machine learning",
#     "machine learning is useful"
# ]


# # ============================================================
# # 3. TOKENIZATION AND VOCABULARY
# # ============================================================

# sequence_length = 8

# vectorizer = layers.TextVectorization(
#     max_tokens=100,
#     output_mode="int",
#     output_sequence_length=sequence_length
# )

# # Build the vocabulary from the dataset.
# vectorizer.adapt(text)

# vocab = vectorizer.get_vocabulary()
# vocab_size = len(vocab)

# PAD_ID = 0
# UNK_ID = 1

# print("Vocabulary:", vocab)
# print("Vocabulary Size:", vocab_size)


# # ============================================================
# # 4. TOKENS, TOKEN IDs AND WORD COUNT
# # ============================================================

# sample_text = "i love machine learning"

# # Count whitespace-separated words.
# word_count = len(sample_text.split())

# # Convert text into token IDs.
# sample_ids = vectorizer(
#     tf.constant([sample_text])
# )[0].numpy()

# # Remove padding IDs for the token count.
# actual_ids = sample_ids[sample_ids != PAD_ID]

# token_count = len(actual_ids)

# print("\nSample Text:", sample_text)
# print("Word Count:", word_count)
# print("Token Count:", token_count)
# print("Token IDs:", actual_ids)

# # Convert token IDs back into vocabulary tokens.
# sample_tokens = [vocab[token_id] for token_id in actual_ids]

# print("Tokens:", sample_tokens)


# # ============================================================
# # 5. SPECIAL TOKENS: PAD, UNK, BOS AND EOS
# # ============================================================

# print("\nPadding Token:", vocab[PAD_ID])
# print("Unknown Token:", vocab[UNK_ID])

# # BOS and EOS are conceptual examples here.
# # They are NOT integrated into the model's vocabulary or training.

# BOS_TOKEN = "[BOS]"
# EOS_TOKEN = "[EOS]"

# example_sequence = (
#     [BOS_TOKEN]
#     + sample_tokens
#     + [EOS_TOKEN]
# )

# print("Example with BOS/EOS:", example_sequence)


# # ============================================================
# # 6. SUBWORD TOKENIZATION: BPE AND WORDPIECE
# # ============================================================

# # These are illustrative examples only.
# # TextVectorization does NOT implement BPE or WordPiece.

# example_word = "unhappiness"

# bpe_example = ["un", "happi", "ness"]
# wordpiece_example = ["un", "##happi", "##ness"]

# print("\nExample Word:", example_word)
# print("Illustrative BPE:", bpe_example)
# print("Illustrative WordPiece:", wordpiece_example)


# # ============================================================
# # 7. PREPARE INPUTS, TARGETS AND PADDING WEIGHTS
# # ============================================================

# all_token_ids = vectorizer(
#     tf.constant(text)
# )

# # Predict the next token at each position.
# x_train = all_token_ids[:, :-1]
# y_train = all_token_ids[:, 1:]

# # Ignore padding targets when calculating training loss.
# sample_weights = tf.cast(
#     tf.not_equal(y_train, PAD_ID),
#     tf.float32
# )

# print("\nInput Shape:", x_train.shape)
# print("Target Shape:", y_train.shape)


# # ============================================================
# # 8. POSITIONAL EMBEDDING
# # ============================================================

# class PositionalEmbedding(layers.Layer):

#     def __init__(self, vocab_size, max_length, embed_dim):
#         super().__init__()

#         self.token_embedding = layers.Embedding(
#             input_dim=vocab_size,
#             output_dim=embed_dim
#         )

#         self.position_embedding = layers.Embedding(
#             input_dim=max_length,
#             output_dim=embed_dim
#         )

#     def call(self, token_ids):

#         length = tf.shape(token_ids)[1]

#         positions = tf.range(
#             start=0,
#             limit=length,
#             delta=1
#         )

#         token_vectors = self.token_embedding(token_ids)
#         position_vectors = self.position_embedding(positions)

#         return token_vectors + position_vectors


# # ============================================================
# # 9. DECODER BLOCK
# # ============================================================

# class DecoderBlock(layers.Layer):

#     def __init__(self, embed_dim, num_heads, ff_dim):
#         super().__init__()

#         self.attention = layers.MultiHeadAttention(
#             num_heads=num_heads,
#             key_dim=embed_dim // num_heads
#         )

#         self.ffn = keras.Sequential([
#             layers.Dense(ff_dim, activation="relu"),
#             layers.Dense(embed_dim)
#         ])

#         self.norm1 = layers.LayerNormalization()
#         self.norm2 = layers.LayerNormalization()

#     def call(self, x, padding_mask=None, training=False):

#         attention_output = self.attention(
#             query=x,
#             key=x,
#             value=x,
#             attention_mask=padding_mask,
#             use_causal_mask=True,
#             training=training
#         )

#         x = self.norm1(x + attention_output)

#         ffn_output = self.ffn(x, training=training)

#         x = self.norm2(x + ffn_output)

#         return x


# # ============================================================
# # 10. DECODER-ONLY LANGUAGE MODEL
# # ============================================================

# class DecoderOnlyTransformer(keras.Model):

#     def __init__(
#         self,
#         vocab_size,
#         max_length,
#         embed_dim,
#         num_heads,
#         ff_dim,
#         num_blocks
#     ):
#         super().__init__()

#         self.embedding = PositionalEmbedding(
#             vocab_size,
#             max_length,
#             embed_dim
#         )

#         self.decoder_blocks = [
#             DecoderBlock(embed_dim, num_heads, ff_dim)
#             for _ in range(num_blocks)
#         ]

#         # Predict a score for every vocabulary token.
#         self.output_layer = layers.Dense(vocab_size)

#     def call(self, token_ids, training=False):

#         # True means the input position is not padding.
#         padding_mask = tf.not_equal(token_ids, PAD_ID)

#         # Shape: (batch_size, sequence_length, sequence_length)
#         padding_mask = tf.broadcast_to(
#             padding_mask[:, tf.newaxis, :],
#             (
#                 tf.shape(token_ids)[0],
#                 tf.shape(token_ids)[1],
#                 tf.shape(token_ids)[1]
#             )
#         )

#         x = self.embedding(token_ids)

#         for block in self.decoder_blocks:
#             x = block(
#                 x,
#                 padding_mask=padding_mask,
#                 training=training
#             )

#         return self.output_layer(x)


# # ============================================================
# # 11. MODEL CONFIGURATION
# # ============================================================

# max_length = sequence_length - 1

# embed_dim = 32
# num_heads = 2
# ff_dim = 64
# num_blocks = 2

# model = DecoderOnlyTransformer(
#     vocab_size=vocab_size,
#     max_length=max_length,
#     embed_dim=embed_dim,
#     num_heads=num_heads,
#     ff_dim=ff_dim,
#     num_blocks=num_blocks
# )


# # ============================================================
# # 12. COMPILE AND TRAIN
# # ============================================================

# model.compile(
#     optimizer=keras.optimizers.Adam(learning_rate=0.001),
#     loss=keras.losses.SparseCategoricalCrossentropy(
#         from_logits=True
#     ),
#     metrics=["accuracy"]
# )

# model.fit(
#     x_train,
#     y_train,
#     sample_weight=sample_weights,
#     epochs=100,
#     batch_size=2,
#     verbose=0
# )

# print("\nTraining Complete!")


# # ============================================================
# # 13. NEXT-TOKEN PREDICTION
# # ============================================================

# def predict_next_token(input_text):

#     token_ids = vectorizer(
#         tf.constant([input_text])
#     )

#     # Keep the input within the model's supported length.
#     token_ids = token_ids[:, :max_length]

#     logits = model(
#         token_ids,
#         training=False
#     )

#     # Prevent the model from predicting the padding token.
#     pad_mask = tf.one_hot(
#         PAD_ID,
#         depth=vocab_size,
#         on_value=True,
#         off_value=False
#     )

#     logits = tf.where(
#         pad_mask,
#         tf.constant(-1e9, dtype=logits.dtype),
#         logits
#     )

#     next_token_id = int(
#         tf.argmax(logits[0, -1]).numpy()
#     )

#     return vocab[next_token_id]


# # ============================================================
# # 14. TEST THE MODEL
# # ============================================================

# test_text = "i love"

# print("\nInput:", test_text)
# print("Predicted Next Token:", predict_next_token(test_text))




# ===========================================================
# ===========================================================
# ===========================================================
# ===========================================================
# 1===LLM Basics
#     6 topics

# 0/6

# 1. Large Language Model (LLM)

# 2. LLM vs Transformer

# 3. How a Transformer becomes a Language Model

# 4. Pretraining

# 5. Pretraining Dataset

# 6. Self-Supervised Learning

# Import TensorFlow and Keras
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers


# # =========================================================
# # 1. Positional Embedding
# # =========================================================

# class PositionalEmbedding(layers.Layer):

#     def __init__(self, vocab_size, max_length, embed_dim):
#         super().__init__()

#         self.token_embedding = layers.Embedding(
#             input_dim=vocab_size,
#             output_dim=embed_dim
#         )

#         self.position_embedding = layers.Embedding(
#             input_dim=max_length,
#             output_dim=embed_dim
#         )

#     def call(self, x):
#         length = tf.shape(x)[1]
#         positions = tf.range(start=0, limit=length, delta=1)

#         token_vectors = self.token_embedding(x)
#         position_vectors = self.position_embedding(positions)

#         return token_vectors + position_vectors


# # =========================================================
# # 2. Decoder Block
# # =========================================================

# class DecoderBlock(layers.Layer):

#     def __init__(self, embed_dim, num_heads, ff_dim):
#         super().__init__()

#         self.attention = layers.MultiHeadAttention(
#             num_heads=num_heads,
#             key_dim=embed_dim // num_heads
#         )

#         self.ffn = keras.Sequential([
#             layers.Dense(ff_dim, activation="relu"),
#             layers.Dense(embed_dim)
#         ])

#         self.norm1 = layers.LayerNormalization()
#         self.norm2 = layers.LayerNormalization()

#     def call(self, x, training=False):
#         attention_output = self.attention(
#             query=x,
#             key=x,
#             value=x,
#             use_causal_mask=True,
#             training=training
#         )

#         x = self.norm1(x + attention_output)

#         ffn_output = self.ffn(x, training=training)
#         x = self.norm2(x + ffn_output)

#         return x


# # =========================================================
# # 3. Decoder-Only Transformer Language Model
# # =========================================================

# class DecoderOnlyTransformer(keras.Model):

#     def __init__(
#         self,
#         vocab_size,
#         max_length,
#         embed_dim,
#         num_heads,
#         ff_dim,
#         num_blocks
#     ):
#         super().__init__()

#         self.embedding = PositionalEmbedding(
#             vocab_size,
#             max_length,
#             embed_dim
#         )

#         self.decoder_blocks = [
#             DecoderBlock(embed_dim, num_heads, ff_dim)
#             for _ in range(num_blocks)
#         ]

#         self.output_layer = layers.Dense(vocab_size)

#     def call(self, x, training=False):
#         x = self.embedding(x)

#         for block in self.decoder_blocks:
#             x = block(x, training=training)

#         return self.output_layer(x)


# # =========================================================
# # 4. Pretraining Dataset
# # =========================================================

# text = [
#     "i love ai",
#     "i love coding",
#     "i like ai",
#     "i like coding",
#     "ai is useful",
#     "coding is useful",
#     "i love learning",
#     "i like learning"
# ]


# # =========================================================
# # 5. Tokenization
# # =========================================================

# vectorizer = layers.TextVectorization(
#     max_tokens=100,
#     output_mode="int",
#     output_sequence_length=5
# )

# vectorizer.adapt(text)

# vocab = vectorizer.get_vocabulary()
# vocab_size = len(vocab)

# tokens = vectorizer(tf.constant(text))


# # =========================================================
# # 6. Self-Supervised Learning Data
# # =========================================================

# x_train = tokens[:, :-1]
# y_train = tokens[:, 1:]

# sample_weights = tf.cast(
#     tf.not_equal(y_train, 0),
#     tf.float32
# )


# # =========================================================
# # 7. Model Configuration
# # =========================================================

# max_length = 4
# embed_dim = 32
# num_heads = 2
# ff_dim = 64
# num_blocks = 2

# model = DecoderOnlyTransformer(
#     vocab_size=vocab_size,
#     max_length=max_length,
#     embed_dim=embed_dim,
#     num_heads=num_heads,
#     ff_dim=ff_dim,
#     num_blocks=num_blocks
# )


# # =========================================================
# # 8. Compile Model
# # =========================================================

# model.compile(
#     optimizer=keras.optimizers.Adam(learning_rate=0.001),
#     loss=keras.losses.SparseCategoricalCrossentropy(
#         from_logits=True
#     ),
#     metrics=["accuracy"]
# )


# # =========================================================
# # 9. Train the Language Model
# # =========================================================

# model.fit(
#     x_train,
#     y_train,
#     sample_weight=sample_weights,
#     epochs=1000,
#     batch_size=2,
#     verbose=0
# )


# # =========================================================
# # 10. Predict the Next Token
# # =========================================================

# def predict_next_token(input_text):

#     token_ids = vectorizer(
#         tf.constant([input_text])
#     )

#     token_ids = token_ids[:, :max_length]

#     logits = model(token_ids, training=False)

#     # Ignore padding token during prediction
#     logits = tf.where(
#         tf.range(vocab_size) == 0,
#         tf.fill(tf.shape(logits), -1e9),
#         logits
#     )

#     next_token_id = int(
#         tf.argmax(logits[0, -1]).numpy()
#     )

#     return vocab[next_token_id]


# # =========================================================
# # 11. Autoregressive Text Generation
# # =========================================================

# def generate_text(start_text, num_tokens=3):

#     generated_text = start_text

#     for _ in range(num_tokens):

#         token_ids = vectorizer(
#             tf.constant([generated_text])
#         )

#         # Keep the latest context tokens
#         token_ids = token_ids[:, :max_length]

#         logits = model(token_ids, training=False)

#         # Ignore padding token
#         logits = tf.where(
#             tf.range(vocab_size) == 0,
#             tf.fill(tf.shape(logits), -1e9),
#             logits
#         )

#         next_token_id = int(
#             tf.argmax(logits[0, -1]).numpy()
#         )

#         next_token = vocab[next_token_id]

#         if next_token_id == 1 or next_token == "[UNK]":
#             break

#         generated_text += " " + next_token

#     return generated_text


# =========================================================
# 12. Test the Model
# =========================================================

# test_text = "i love"

# predicted_token = predict_next_token(test_text)

# print("Input:", test_text)
# print("Predicted Next Token:", predicted_token)

# print("\nGenerated Text:")
# print(generate_text(test_text, num_tokens=3))

# =============================================================================
# =============================================================================
# =============================================================================
# =============================================================================
# =============================================================================











# =========================================================
# 8. Model Configuration
# =========================================================


# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers



# class PositionalEmbedding(keras.Layer):
#     def __init__(self, vocab_size,embd_dim,max_length):
#         super().__init__()
#         self.vector_embedding  = layers.Embedding(
#             input_dim=vocab_size,
#             output_dim=embd_dim
#         )
#         self.position_embedding  = layers.Embedding(
#             input_dim=max_length,
#             output_dim= embd_dim
#         )
#     def call(self,x):
#         length = tf.shape(x)[1]
#         position = tf.range(
#             start = 0,
#             limit = length,
#             delta = 1
#         )
#         token_vector = self.vector_embedding(x)
#         token_position = self.position_embedding(x)
#         return token_vector + token_position

# class EncoderBlock(keras.Layer):
#     def __init__(self,embd_dim, ffn_dim , num_heads):
#         super().__init__()
#         self.attention = layers.MultiHeadAttention(
#             num_heads=num_heads,
#             embd_dim= embd_dim//num_heads
#         )
#         self.ffn = keras.Sequential([
#             layers.Dense(ffn_dim, activation='relu'),
#             layers.Dense(embd_dim)
#         ])

#         self.norm1 = layers.LayerNormalization()
#         self.norm2 = layers.LayerNormalization()
#     def call (self,x):
#         attention_output = self.attention(
#             query=x,
#             key=x,
#             value=x
#         ) 
#         x = self.norm1(x + attention_output)
#         ffn_output =  self.ffn(ffn_output)
#         x = self.norm2(x + ffn_output)
#         return x

        
         
# class EncoderOnlyTransformer(keras.Models):
#     def __init__(self,embd_dim,ffn_dim,num_heads,num_block,max_length,vocab_size):
#         super().__init__()
#         self.embedding =  PositionalEmbedding(
#             vocab_size=vocab_size,
#             embd_dim=embd_dim,
#             max_length=max_length
#         )
#         self.encoderblock = [EncoderBlock(
#             ffn_dim=ffn_dim,
#             num_heads=num_heads,
#             embd_dim=embd_dim

#         )
#         for _ in range(num_block)]
#         self.output_layer = layers.Dense(2)
#     def call (self, x ):
#         x = self.embedding(x)
#         for  block in self.encoderblock:
#             x = block(x)
#         x = tf.reduce_mean(x ,axis=1)
#         return self.output_layer(x)

# text = [
#     'i leve this',
#     'this is good',
#     'i hate this',
#     'this is bad'
# ]
# labels = [ 1, 1, 0,0]


# vectorizer = layers.Textvectorization(
#     max_tokens = 100,
#     output_mode= 'int',
#     output_sequence_length = 4

# )

# vectorizer.adapt(text)
# vocab = vectorizer.get_vocabulary()
# vocab_size = len(vocab)
# token = vectorizer(tf.constant(text))   


# print(token)
# max_length =4
# ffn_dim = 64
# embd_dim = 32
# num_heads = 2
# num_block= 2


# Model = EncoderOnlyTransformer(
# max_length=max_length,
# ffn_dim=ffn_dim,
# embd_dim=embd_dim,
# num_block=num_block,
# num_heads=num_heads,
# vocab_size=vocab_size

# )

# Model.compile(
#     optimizer = 'adam',
#     loss = keras.losses.SparseCategoricalCrossentropy(
#         from_logits=True
#     ),
#     matrices = ['accuracy']

# )
# Model.fit(
#     token,
#     tf.constant(labels),
#     epochs = 100,
#     verbose = 2 
# )

# test_text =  ['i love this']
# text_token = vectorizer(tf.constant(test_text))
# logits = Model(text_token)
# predicted_class= tf.argmax(
#     logits[0]
# ).numpy()
# print('Input',test_text[0])
# print('predicted_class')



# import tensorflow as tf
# from  tensorflow import keras
# from tensorflow.keras import layers



# class PositionalEmbedding(layers.Layer):
#     def __init__(self,vocab_size, embd_dim,max_length):
#         super().__init__()
#         self.token_embedding= layers.Embedding(
#             input_dim=vocab_size,
#             output_dim=embd_dim

#         )
#         self.position_embedding = layers.Embedding(
#             input_dim=max_length,
#             output_dim=embd_dim
#         )
#     def call(self , x):
#         lentgh = tf.shape(x)[1]
#         position =tf.range(
#             start = 0,
#             limit =lentgh,
#             delta =1
#         )
#         token_vector=self.token_embedding(x)
#         position_vector=self.position_embedding(position)
#         return token_vector + position_vector

# class DecoderBlock(layers.Layer):
#     def __init__(self, embd_dim,num_heads,ff_dim):
#         super().__init__()
#         self.attention = layers.MultiHeadAttention(
#             num_heads=num_heads,
#             key_dim=embd_dim//num_heads
#         )
#         self.ffn = keras.Sequential([
#             layers.Dense(ff_dim,activation='relu'),
#             layers.Dense(embd_dim)
#         ])
#         self.norm1= layers.LayerNormalization() 
#         self.norm2= layers.LayerNormalization()
#     def  call(self ,x):
#         attention_output = self.attention(
#             query=x,
#             key=x,
#             value=x,
#             use_causal_mask=True
#         )
#         x= self.norm1(x + attention_output)
#         ffn_output = self.ffn(x)
#         x = self.norm2(x  +ffn_output)
#         return x 

# class DecoderOnlyTransformer( keras.Model):
#     def __init__(self,vocab_size, embd_dim,max_length,num_heads,ffm_dim,num_block):
#         super().__init__()

#         self.embedding =PositionalEmbedding(vocab_size,embd_dim,max_length)
#         self.decoder_block=[DecoderBlock(embd_dim,num_heads,ffm_dim)for _ in range(num_block)]
#         self.output_layer= layers.Dense(vocab_size)
#     def call (self, x):
#         x = self.embedding(x)
#         for block in self.decoder_block:
#             x = block(x)

#         return self.output_layer(x)


# #=========DATASET=======     //Now we can create our datast  and then pay with it 
# TEXT=[
#     'i love ai ',
#     'i love coding',
#     'i like ai ',
#     'i like coding'
# ]

# vecotorizaion  = layers.TextVectorization(
#     max_tokens = 100,
#     output_mode = 'int',
#     output_sequence_length = 5
# )
# vecotorizaion.adapt(TEXT)
# vocab = vecotorizaion.get_vocabulary()
# vocab_size = len(vocab)

# tokens = vecotorizaion(tf.constant(TEXT))
# print(tokens)


# x_train = tokens[:,:-1]
# y_train = tokens[:,1:]

# max_length =4
# embd_dim = 32
# num_heads = 2 
# num_blocks = 2
# ffm_dim = 64

# model =DecoderOnlyTransformer(
#     vocab_size=vocab_size,
#     embd_dim=embd_dim,
#     max_length=max_length,
#     num_block=num_blocks,
#     num_heads=num_heads,
#     ffm_dim= ffm_dim

# )
# model.compile(
#     optimizer = 'adam',
#     loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True),
#     metrics=['accuracy']
# )


# model.fit(
#     x_train,
#     y_train,
#     epochs = 100,
#     verbose =0
# )

# test_text = ['i love']
# text_tokens =vecotorizaion(tf.constant(test_text))[:,:-1]
# logits = model(text_tokens)

# predicted_tokens = tf.argmax(
#     logits[0,1]

# ).numpy()
# print('text token',test_text[0])
# print("predicted_tokens",vocab[predicted_tokens])

    
# import numpy as n

# Rndomnumber = np.random.rand(1000)
# print(Rndomnumber)
# Our_element = np.array([
#     [
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [23,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,71]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ]
#     ],
#     [
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ]
#     ],
#     [
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ],
#         [
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ],
#             [
#                 [34,34,3,23,4,56,67],
#                 [1,2,3,4,5,6,7]
#             ]
#         ]
#     ]
# ])
# for x in np.nditer(Our_element):
#     print(x)
                
# # print("dtype:", Our_element.dtype)
# # print("ndim:", Our_element.ndim)
# # print("shape:", Our_element.shape)
# # print("size:", Our_element.size)
# # print(Our_element[0:1:1,2:3:1,0:3:1,0:2:1,0:7:1])

# class hasnain:
#     Profession = 'Farming'
#     Land_Area = '23_Acras'
#     def __init__(self, name,age):
#         self.__name = name
#         self.age= age
#         self.Profession
#         self.Land_Area

#     def show(self):
#         return print(self.__name, ' age: ', self.age)
# class waleed():
#     def __init__(self ,Education ,village,Stop_Name):
#         self.__Education = Education
#         self.village = village
#         self.Stop_Name= Stop_Name
        
#     def show(self):
#             print('Education: ',self.__Education,'Village:',self.village,'Stop_Name',self.Stop_Name)
# class Asad(hasnain, waleed):
#     def __init__(self, name, age,Education,village,Stop_Name):
#         hasnain.__init__(self ,name, age)
#         waleed.__init__(self, Education, village, Stop_Name )

       
#     def show(self):
#             print(self._hasnain__name,' ',self.age," ",self._waleed__Education,' ',self.village,' ',self.Stop_Name)

# h = hasnain('Hasnain',33)
# w = waleed('Intermediate','Islam_Pura','Adda_Bhikhi')
# a = Asad('asad',33,'BA','Islam_Pura','Bhikhi')
# a.show()








# class hasnain:
#     Profession = 'Farming'
#     Land_Area = '23_Acras'
#     def __init__(self, name,age):
#         self.__name = name
#         self.age= age
#         self.Profession
#         self.Land_Area
#     def show(self):
#         return print(self.__name, ' age: ', self.age)
# class waleed(hasnain):
#     # def __init__(self, name, age ,Education ):
#     #     super().__init__(name, age)
#     #     self.Education = Education
#     def call(self):
#         # super().show()
#         print(self._hasnain__name,' Age: ',self.age,' Profession: ',self.Profession,'Land_area',self.Land_Area)
#     #     # super().show()
#     #     self.show()
#     # def show(self):
#     #      print(self.name)

# h = hasnain('Hasnain',33)
# w = waleed('Waleed', 23)
# w.__name ='Zain Munir'
# # h.show()
# w.call()
# # w.show()
    

# class gujjar:
#     mydera = " ihsan "
#     kama = 'achabloach'
#     def __init__(self, Myname, MyFathername='unknown', MYage=2222):
#         print( f'Hay my name is  hasnain altaf')
#         self.fathername = MyFathername
#         self.name= Myname
#         self.age =MYage
#         self.mydera
#         self.pthy
#         self.doti 
#         self.song=[]
#     def info(self):
#         print(f'''my name is: {self.name} And my father name is {self.fathername} and my age is {self.age} 
#         and my dera is on {self.mydera} and my kama is {self.kama}
#         {self.pthy} and  {self.doti}  and {self.kapry}''')
# gujjar.kapry = 'unknown'               
# gujjar.pthy='bajra'
# gujjar.doti='asad gujjar'
# gu = gujjar('Hasnain ', MYage=34)
# guj = gujjar('Waleed gujja')
# gu.kapry = 'shalwar'
# gu.info()
# guj.info()
# gujjar.mydera = "shabbir and tefa gropu"
# print(gu.mydera)
# print(guj.mydera)
# gu.info()
# guj.name= 'abs wada'
# # gu.info()
# guj.info()
# print(gujjar.mydera)
# print(gu.mydera)









# gu.name = 'waleed'
# gu.fathername  = 'Altaf Hussain'
# guj.name = 'Kashif gujjar'
# guj.fathername= "Altaf chiraman"
# gujj = gujjar()
# guj.info()
# gujj.info()
# gu.info()


# print(f'My naie is: {gu.name} And My fatgher name is: {gu.fathername} and my age is {gu.age}')





# My_Number = list([34,23,'Hasnain Altaf','Safdar Gujjar', 'Tufail Gujjar', 100000])
# sli = My_Number[-3:2:-1]
# print(sli)

# value = 23,23,34,45,45,234
# print(type(value))
# for i in My_Number:
#     print(i)

# My_Number[2]="Hasnain Altaf Shah"
# print(My_Number)
# def fabnocii(n):

#     if n<=1:
#       return n
#     else:
#        return fabnocii(n-1)+fabnocii(n-2)
# print(fabnocii(7))
        


# def fac(n):
#     if n==1 or n==0:
#         return 1
#     else:
#         previous = fac(n-1)
#         result = n* previous
#         print(f"The Nuber {n} multiply with  {previous} and ans is {result}\n")
#         return result


# print(fac (10))

# "def countdown(n):
#     if n<= 1:
#         print('Done')
#     else:
#         print(n)
#         countdown(n-1)
# countdown(10)"
# def decorator ( func):
#     def wrapper ( *posi, ** keyward):
#         name = input("Enter the Age : ")
#         print ('your age is: ',name)
#         result = func(*posi, **keyward)
#       #   print (result)
#         namee = input('Enter your name: ')
#         print('your name is: ', namee)
#       #   return result
#     return wrapper




# @decorator
# def summm( a ,  b ):
#       print(a+b)
#       return a+ b


# vale =summm(10, 10)
# print(vale)

# def name():
#     print('hasnian gujjar')
#     return 'hasnin gujar'
# name= name()
# print(name)

# def forenheighttoselicus(temperature):
#     return ( temperature - 30 ) *5 / 9
# def calling(value):
#     temperature= forenheighttoselicus(value)
#     print('Today temperature is: ',temperature)
#     temperature= forenheighttoselicus(value)
#     print('Today temperature is: ',temperature)
#     temperature= forenheighttoselicus(value)
#     print('Today temperature is: ',temperature)
#     temperature= forenheighttoselicus(value)
#     print('Today temperature is: ',temperature)
#     temperature= forenheighttoselicus(value)
#     print('Today temperature is: ',temperature)
# for i in range(34):
#  calling(i)
# def name( age , *,myname='gujar'):
#    print('my name is ',myname , 'agnd age is ', age)
#    return myname, age
# result=name(12223234232324,myname='hmsafar')
# print(result)

# def argaaa(name , age, *marks, **karwsgs ):
#    print(marks[2])
#    print(marks[3])
#    print(marks[4])
#    print(name)
#    print(age)
#    print(karwsgs['zabi'])
#    print(karwsgs['noeon'])
#    return karwsgs

# print(argaaa('hasnian',45 ,34,23,2,'abu','ami',89,zabi="altafgujjar",noeon='yesparameter',lithium='gujjarbrand',))


# def summ(*number):
#    total=0
#    for no in number:
#       total += no
#    return total
# print(summ(34,23,12,34,45,456,))
# print(summ(34,23,12,34,45,456,))
# print(summ(34,23,12,34,45,456,))
# print(summ(34,23,12,34,45,456,))
# z = 34
# def outer():
  
#    global z 
#    z = 200

#    def inner():
#         global x
#         global z

#         x = 500
#         z = 600
#         print( x , z )

#    inner()
#    print(z)
# outer()
# print(z)