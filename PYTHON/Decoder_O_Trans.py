# Import TensorFlow and Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# =========================================================
# 1. Positional Embedding
# =========================================================

class PositionalEmbedding(layers.Layer):

    def __init__(self, vocab_size, max_length, embed_dim):
        super().__init__()

        self.token_embedding = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embed_dim
        )

        self.position_embedding = layers.Embedding(
            input_dim=max_length,
            output_dim=embed_dim
        )

    def call(self, x):

        length = tf.shape(x)[1]

        positions = tf.range(
            start=0,
            limit=length,
            delta=1
        )

        token_vectors = self.token_embedding(x)
        position_vectors = self.position_embedding(positions)

        return token_vectors + position_vectors


# =========================================================
# 2. Decoder Block
# =========================================================

class DecoderBlock(layers.Layer):

    def __init__(self, embed_dim, num_heads, ff_dim):

        super().__init__()
        
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads
        )

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim)
        ])

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
    def call(self, x):

        # Masked self-attention
        attention_output = self.attention(
            query=x,
            key=x,
            value=x,
            use_causal_mask=True
        )

        # Residual connection + LayerNorm
        x = self.norm1(x + attention_output)

        # Feed Forward Network
        ffn_output = self.ffn(x)
        
        # Residual connection + LayerNorm
        x = self.norm2(x + ffn_output)

        return x


# =========================================================
# 3. Decoder-Only Transformer
# =========================================================

class DecoderOnlyTransformer(keras.Model):

    def __init__(
        self,
        vocab_size,
        max_length,
        embed_dim,
        num_heads,
        ff_dim,
        num_blocks
    ):

        super().__init__()

        self.embedding = PositionalEmbedding(
            vocab_size,
            max_length,
            embed_dim
        )

        self.decoder_blocks = [
            DecoderBlock(
                embed_dim,
                num_heads,
                ff_dim
            )
            for _ in range(num_blocks)
        ]

        self.output_layer = layers.Dense(vocab_size)

    def call(self, x):

        # Token + positional embeddings
        x = self.embedding(x)

        # Pass through decoder blocks
        for block in self.decoder_blocks:
            x = block(x)

        # Convert representation into vocabulary logits
        return self.output_layer(x)


# =========================================================
# 4. Dataset
# =========================================================

text = [
    "i love ai",
    "i love coding",
    "i like ai",
    "i like coding"
]


# =========================================================
# 5. Tokenizer
# =========================================================

vectorizer = layers.TextVectorization(
    max_tokens=100,
    output_mode="int",
    output_sequence_length=5
)

vectorizer.adapt(text)

vocab = vectorizer.get_vocabulary()

vocab_size = len(vocab)

print("Vocabulary:", vocab)
print("Vocabulary Size:", vocab_size)


# =========================================================
# 6. Convert text into token IDs
# =========================================================

tokens = vectorizer(tf.constant(text))

print("\nToken IDs:")
print(tokens)


# =========================================================
# 7. Create Input and Target
# =========================================================

# Input:
# [i, love, ai, ...]
#
# Target:
# [love, ai, ..., ...]

x_train = tokens[:, :-1]

y_train = tokens[:, 1:]


# =========================================================
# 8. Model Configuration
# =========================================================

max_length = 4

embed_dim = 32
num_heads = 2
ff_dim = 64

num_blocks = 2


# =========================================================
# 9. Create Decoder-Only Transformer
# =========================================================

model = DecoderOnlyTransformer(
    vocab_size=vocab_size,
    max_length=max_length,
    embed_dim=embed_dim,
    num_heads=num_heads,
    ff_dim=ff_dim,
    num_blocks=num_blocks
)


# =========================================================
# 10. Compile Model
# =========================================================

model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),
    metrics=["accuracy"]
)


# =========================================================
# 11. Train
# =========================================================

model.fit(
    x_train,
    y_train,
    epochs=100,
    verbose=0
)


# =========================================================
# 12. Test Next Token Prediction
# =========================================================

test_text = ["i love"]

test_tokens = vectorizer(tf.constant(test_text))[:, :-1]

logits = model(test_tokens)

predicted_token = tf.argmax(
    logits[0, -1]
).numpy()

print("\nInput:", test_text[0])
print("Predicted next token:", vocab[predicted_token])

# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers


# # =========================================================
# # 1. Training Text
# # =========================================================

# text = """
# I love artificial intelligence.
# Artificial intelligence is changing the world.
# Deep learning is a part of artificial intelligence.
# Transformers are used to build modern language models.
# Language models learn to predict the next token.
# Generative AI can generate new text.
# I love learning AI engineering.
# """


# # =========================================================
# # 2. Tokenizer
# # =========================================================

# vectorizer = layers.TextVectorization(
#     max_tokens=1000,
#     standardize="lower_and_strip_punctuation",
#     split="whitespace",
#     output_mode="int"
# )

# vectorizer.adapt([text])

# vocab = vectorizer.get_vocabulary()

# vocab_size = len(vocab)

# print("Vocabulary size:", vocab_size)


# # =========================================================
# # 3. Text → Token IDs
# # =========================================================

# tokens = vectorizer([text])[0]

# tokens = tf.cast(
#     tokens,
#     tf.int32
# )


# # =========================================================
# # 4. Input and Target
# # =========================================================

# input_tokens = tokens[:-1]

# target_tokens = tokens[1:]


# # =========================================================
# # 5. Create Training Sequences
# # =========================================================

# sequence_length = 8

# inputs = []
# targets = []

# for i in range(
#     len(input_tokens) - sequence_length + 1
# ):

#     inputs.append(
#         input_tokens[
#             i:i + sequence_length
#         ]
#     )

#     targets.append(
#         target_tokens[
#             i:i + sequence_length
#         ]
#     )


# inputs = tf.stack(inputs)

# targets = tf.stack(targets)


# # =========================================================
# # 6. Positional Embedding
# # =========================================================

# class PositionalEmbedding(layers.Layer):

#     def __init__(
#         self,
#         vocab_size,
#         max_length,
#         embed_dim
#     ):
#         super().__init__()

#         self.token_embedding = layers.Embedding(
#             vocab_size,
#             embed_dim
#         )

#         self.position_embedding = layers.Embedding(
#             max_length,
#             embed_dim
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

#         return (
#             token_vectors
#             + position_vectors
#         )


# # =========================================================
# # 7. Decoder Block
# # =========================================================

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
#             key_dim=embed_dim
#         )

#         self.ffn = keras.Sequential([
#             layers.Dense(
#                 ff_dim,
#                 activation="relu"
#             ),

#             layers.Dense(
#                 embed_dim
#             )
#         ])

#         self.norm1 = layers.LayerNormalization()

#         self.norm2 = layers.LayerNormalization()

#     def call(self, x):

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
# # 8. Decoder-Only LLM
# # =========================================================

# class DecoderOnlyLLM(keras.Model):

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

#         self.lm_head = layers.Dense(
#             vocab_size
#         )

#     def call(self, x):

#         x = self.embedding(x)

#         for block in self.decoder_blocks:

#             x = block(x)

#         logits = self.lm_head(x)

#         return logits


# # =========================================================
# # 9. Model Configuration
# # =========================================================

# max_length = sequence_length

# embed_dim = 64

# num_heads = 4

# ff_dim = 128

# num_blocks = 2


# # =========================================================
# # 10. Create LLM
# # =========================================================

# model = DecoderOnlyLLM(
#     vocab_size=vocab_size,
#     max_length=max_length,
#     embed_dim=embed_dim,
#     num_heads=num_heads,
#     ff_dim=ff_dim,
#     num_blocks=num_blocks
# )


# # =========================================================
# # 11. Loss Function
# # =========================================================

# loss_function = keras.losses.SparseCategoricalCrossentropy(
#     from_logits=True
# )


# # =========================================================
# # 12. Optimizer
# # =========================================================

# optimizer = keras.optimizers.Adam(
#     learning_rate=0.001
# )


# # =========================================================
# # 13. Training
# # =========================================================

# epochs = 100

# for epoch in range(epochs):

#     with tf.GradientTape() as tape:

#         logits = model(inputs)

#         loss = loss_function(
#             targets,
#             logits
#         )

#     gradients = tape.gradient(
#         loss,
#         model.trainable_variables
#     )

#     optimizer.apply_gradients(
#         zip(
#             gradients,
#             model.trainable_variables
#         )
#     )

#     if (epoch + 1) % 10 == 0:

#         print(
#             f"Epoch {epoch + 1}, "
#             f"Loss: {loss.numpy():.4f}"
#         )


# # =========================================================
# # 14. Text Generation
# # =========================================================

# def generate_text(
#     prompt,
#     max_new_tokens=10,
#     temperature=1.0
# ):

#     # Convert prompt → token IDs
#     generated = vectorizer(
#         [prompt]
#     )[0]

#     generated = tf.cast(
#         generated,
#         tf.int32
#     )

#     # Generate one token at a time
#     for _ in range(max_new_tokens):

#         current_tokens = generated[
#             -sequence_length:
#         ]

#         current_tokens = tf.expand_dims(
#             current_tokens,
#             axis=0
#         )

#         # Get predictions
#         logits = model(
#             current_tokens
#         )

#         # Take only the last position
#         next_token_logits = logits[
#             :, -1, :
#         ]

#         # Apply temperature
#         next_token_logits = (
#             next_token_logits
#             / temperature
#         )

#         # Sample next token
#         next_token = tf.random.categorical(
#             next_token_logits,
#             num_samples=1
#         )

#         next_token = tf.squeeze(
#             next_token,
#             axis=0
#         )

#         # FIX:
#         # Convert int64 → int32
#         next_token = tf.cast(
#             next_token,
#             tf.int32
#         )

#         # Add new token
#         generated = tf.concat(
#             [
#                 generated,
#                 next_token
#             ],
#             axis=0
#         )

#     # Token IDs → words
#     words = [
#         vocab[token]
#         for token in generated.numpy()
#     ]

#     return " ".join(words)


# # =========================================================
# # 15. Generate Text
# # =========================================================

# result = generate_text(
#     "I love",
#     max_new_tokens=8,
#     temperature=0.8
# )

# print("\nGenerated text:")

# print(result)