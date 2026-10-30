
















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
# ============================
# ============================
# # # Import TensorFlow and Keras
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers


# # =========================================================
# # 1. Rotary Position Embedding (RoPE)
# # =========================================================

# class RotaryPositionEmbedding(layers.Layer):

#     def __init__(self, head_dim, base=10000):
#         super().__init__()

#         if head_dim % 2 != 0:
#             raise ValueError("head_dim must be even for this RoPE implementation.")

#         self.head_dim = head_dim
#         self.base = base

#         # Calculate frequencies for dimension pairs
#         inv_freq = 1.0 / (
#             base ** (
#                 tf.cast(tf.range(0, head_dim, 2), tf.float32)
#                 / head_dim
#             )
#         )

#         self.inv_freq = inv_freq

#     def call(self, x):

#         # x shape: (batch, heads, sequence_length, head_dim)

#         seq_length = tf.shape(x)[2]

#         # Positions: 0, 1, 2, ...
#         positions = tf.cast(
#             tf.range(seq_length),
#             tf.float32
#         )

#         # Calculate rotation angles
#         angles = tf.einsum(
#             "i,j->ij",
#             positions,
#             self.inv_freq
#         )

#         # Shape: (sequence_length, head_dim // 2)
#         cos = tf.cos(angles)[tf.newaxis, tf.newaxis, :, :]
#         sin = tf.sin(angles)[tf.newaxis, tf.newaxis, :, :]

#         # Divide dimensions into pairs
#         x1 = x[..., 0::2]
#         x2 = x[..., 1::2]

#         # Rotate each pair
#         rotated_x1 = x1 * cos - x2 * sin
#         rotated_x2 = x1 * sin + x2 * cos

#         # Interleave rotated pairs
#         rotated_x = tf.stack(
#             [rotated_x1, rotated_x2],
#             axis=-1
#         )

#         # Restore original shape
#         return tf.reshape(
#             rotated_x,
#             tf.shape(x)
#         )


# # =========================================================
# # 2. Token Embedding
# # =========================================================

# class TokenEmbedding(layers.Layer):

#     def __init__(self, vocab_size, embed_dim):
#         super().__init__()

#         self.token_embedding = layers.Embedding(
#             input_dim=vocab_size,
#             output_dim=embed_dim
#         )

#     def call(self, x):

#         # Only token embeddings.
#         # No learned positional embeddings are added here.
#         return self.token_embedding(x)


# # =========================================================
# # 3. Self-Attention with RoPE
# # =========================================================

# class SelfAttentionWithRoPE(layers.Layer):

#     def __init__(self, embed_dim, num_heads):

#         super().__init__()

#         if embed_dim % num_heads != 0:
#             raise ValueError(
#                 "embed_dim must be divisible by num_heads."
#             )

#         self.embed_dim = embed_dim
#         self.num_heads = num_heads
#         self.head_dim = embed_dim // num_heads

#         # Separate learned projections for Q, K and V
#         self.query_dense = layers.Dense(embed_dim)
#         self.key_dense = layers.Dense(embed_dim)
#         self.value_dense = layers.Dense(embed_dim)

#         # RoPE operates on each attention head
#         self.rope = RotaryPositionEmbedding(
#             head_dim=self.head_dim
#         )

#         # Combine attention heads
#         self.output_dense = layers.Dense(embed_dim)

#     def split_heads(self, x):

#         batch_size = tf.shape(x)[0]
#         seq_length = tf.shape(x)[1]

#         # (batch, sequence_length, embed_dim)
#         # ->
#         # (batch, sequence_length, heads, head_dim)

#         x = tf.reshape(
#             x,
#             [
#                 batch_size,
#                 seq_length,
#                 self.num_heads,
#                 self.head_dim
#             ]
#         )

#         # ->
#         # (batch, heads, sequence_length, head_dim)

#         return tf.transpose(x, [0, 2, 1, 3])

#     def call(self, x):

#         # -----------------------------------------
#         # Step 1: Calculate Q, K and V
#         # -----------------------------------------

#         Q = self.query_dense(x)
#         K = self.key_dense(x)
#         V = self.value_dense(x)

#         # -----------------------------------------
#         # Step 2: Split into multiple attention heads
#         # -----------------------------------------

#         Q = self.split_heads(Q)
#         K = self.split_heads(K)
#         V = self.split_heads(V)

#         # -----------------------------------------
#         # Step 3: Apply RoPE to Q and K
#         # -----------------------------------------

#         Q = self.rope(Q)
#         K = self.rope(K)

#         # V is not directly rotated by RoPE.

#         # -----------------------------------------
#         # Step 4: Calculate attention scores
#         # -----------------------------------------

#         scores = tf.matmul(
#             Q,
#             K,
#             transpose_b=True
#         )

#         scores = scores / tf.math.sqrt(
#             tf.cast(self.head_dim, tf.float32)
#         )

#         # -----------------------------------------
#         # Step 5: Apply causal mask
#         # -----------------------------------------

#         seq_length = tf.shape(x)[1]

#         causal_mask = tf.linalg.band_part(
#             tf.ones(
#                 (seq_length, seq_length),
#                 dtype=tf.bool
#             ),
#             -1,
#             0
#         )

#         # Prevent attention to future tokens
#         scores = tf.where(
#             causal_mask[tf.newaxis, tf.newaxis, :, :],
#             scores,
#             tf.cast(-1e9, scores.dtype)
#         )

#         # -----------------------------------------
#         # Step 6: Convert scores into probabilities
#         # -----------------------------------------

#         attention_weights = tf.nn.softmax(
#             scores,
#             axis=-1
#         )

#         # -----------------------------------------
#         # Step 7: Multiply attention weights by V
#         # -----------------------------------------

#         attention_output = tf.matmul(
#             attention_weights,
#             V
#         )

#         # -----------------------------------------
#         # Step 8: Combine attention heads
#         # -----------------------------------------

#         attention_output = tf.transpose(
#             attention_output,
#             [0, 2, 1, 3]
#         )

#         batch_size = tf.shape(x)[0]
#         seq_length = tf.shape(x)[1]

#         attention_output = tf.reshape(
#             attention_output,
#             [
#                 batch_size,
#                 seq_length,
#                 self.embed_dim
#             ]
#         )

#         return self.output_dense(attention_output)


# # =========================================================
# # 4. Decoder Block
# # =========================================================

# class DecoderBlock(layers.Layer):

#     def __init__(self, embed_dim, num_heads, ff_dim):

#         super().__init__()

#         self.attention = SelfAttentionWithRoPE(
#             embed_dim=embed_dim,
#             num_heads=num_heads
#         )

#         self.ffn = keras.Sequential([
#             layers.Dense(ff_dim, activation="relu"),
#             layers.Dense(embed_dim)
#         ])

#         self.norm1 = layers.LayerNormalization()
#         self.norm2 = layers.LayerNormalization()

#     def call(self, x):

#         # Self-attention with RoPE
#         attention_output = self.attention(x)

#         # Residual connection + LayerNorm
#         x = self.norm1(x + attention_output)

#         # Feed Forward Network
#         ffn_output = self.ffn(x)

#         # Residual connection + LayerNorm
#         x = self.norm2(x + ffn_output)

#         return x


# # =========================================================
# # 5. Decoder-Only Transformer
# # =========================================================

# class DecoderOnlyTransformer(keras.Model):

#     def __init__(
#         self,
#         vocab_size,
#         embed_dim,
#         num_heads,
#         ff_dim,
#         num_blocks
#     ):

#         super().__init__()

#         self.embedding = TokenEmbedding(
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

#         self.output_layer = layers.Dense(vocab_size)

#     def call(self, x):

#         # Token embeddings
#         x = self.embedding(x)

#         # Decoder blocks
#         for block in self.decoder_blocks:
#             x = block(x)

#         # Vocabulary logits
#         return self.output_layer(x)


# # =========================================================
# # 6. Dataset
# # =========================================================

# text = [
#     "i love ai",
#     "i love coding",
#     "i like ai",
#     "i like coding"
# ]


# # =========================================================
# # 7. Tokenizer
# # =========================================================

# vectorizer = layers.TextVectorization(
#     max_tokens=100,
#     output_mode="int",
#     output_sequence_length=5
# )

# vectorizer.adapt(text)

# vocab = vectorizer.get_vocabulary()
# vocab_size = len(vocab)

# print("Vocabulary:", vocab)
# print("Vocabulary Size:", vocab_size)


# # =========================================================
# # 8. Convert Text into Token IDs
# # =========================================================

# tokens = vectorizer(tf.constant(text))

# print("\nToken IDs:")
# print(tokens.numpy())


# # =========================================================
# # 9. Create Input and Target
# # =========================================================

# x_train = tokens[:, :-1]
# y_train = tokens[:, 1:]

# # Ignore padding tokens when calculating training loss
# sample_weights = tf.cast(
#     tf.not_equal(y_train, 0),
#     tf.float32
# )


# # =========================================================
# # 10. Model Configuration
# # =========================================================

# embed_dim = 32
# num_heads = 2
# ff_dim = 64
# num_blocks = 2

# # Each attention head has 16 dimensions
# head_dim = embed_dim // num_heads

# print("\nEmbedding Dimension:", embed_dim)
# print("Number of Heads:", num_heads)
# print("Head Dimension:", head_dim)


# # =========================================================
# # 11. Create Model
# # =========================================================

# model = DecoderOnlyTransformer(
#     vocab_size=vocab_size,
#     embed_dim=embed_dim,
#     num_heads=num_heads,
#     ff_dim=ff_dim,
#     num_blocks=num_blocks
# )


# # =========================================================
# # 12. Compile
# # =========================================================

# model.compile(
#     optimizer="adam",
#     loss=keras.losses.SparseCategoricalCrossentropy(
#         from_logits=True
#     ),
#     metrics=["accuracy"]
# )


# # =========================================================
# # 13. Train
# # =========================================================

# model.fit(
#     x_train,
#     y_train,
#     sample_weight=sample_weights,
#     epochs=100,
#     verbose=0
# )


# # =========================================================
# # 14. Predict Next Token
# # =========================================================

# test_text = ["i love"]

# # Keep only the two real tokens: i and love
# test_tokens = vectorizer(
#     tf.constant(test_text)
# )[:, :2]

# logits = model(test_tokens)

# predicted_token_id = tf.argmax(
#     logits[0, -1],
#     axis=-1
# ).numpy()

# print("\nInput:", test_text[0])
# print("Predicted next token:", vocab[predicted_token_id])