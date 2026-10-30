import tensorflow as tf
from tensorflow.keras import layers

# Input sentences
encoder_text = [
    "i love ai",
    "i love coding",
    "i like deep learning"
]

# Tokenization
encoder_vectorizer = layers.TextVectorization(
    max_tokens=1000,
    output_mode="int",
    output_sequence_length=5
)

encoder_vectorizer.adapt(encoder_text)

encoder_input = encoder_vectorizer(
    tf.constant(encoder_text)
)

# Embedding
embedding = layers.Embedding(
    input_dim=1000,
    output_dim=32
)

x = embedding(encoder_input)

# Self-Attention
self_attention = layers.MultiHeadAttention(
    num_heads=1,
    key_dim=32
)

attention_output = self_attention(
    query=x,
    key=x,
    value=x
)

# Add & Normalize
x = layers.Add()([x, attention_output])
x = layers.LayerNormalization()(x)

# Feed Forward Network
ffn = layers.Dense(64, activation="relu")(x)
ffn = layers.Dense(32)(ffn)

# Add & Normalize
encoder_output = layers.Add()([x, ffn])
encoder_output = layers.LayerNormalization()(encoder_output)

print("Input shape:", encoder_input.shape)
print("Embedding shape:", x.shape)
print("Encoder output shape:", encoder_output.shape)