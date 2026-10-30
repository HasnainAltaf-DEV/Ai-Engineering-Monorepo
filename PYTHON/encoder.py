import tensorflow as tf
from tensorflow.keras import layers

# Input sentences
encoder_text = [
    "i love ai",
    "i love coding",
    "i like deep learning"
]

# Decoder input
decoder_input_text = [
    "<start> j aime ai",
    "<start> j aime coder",
    "<start> j aime apprentissage profond"
]

# Decoder target
decoder_target_text = [
    "j aime ai <end>",
    "j aime coder <end>",
    "j aime apprentissage profond <end>"
]

# ENCODER
encoder_vectorizer = layers.TextVectorization(
    max_tokens=1000,
    output_mode="int",
    output_sequence_length=5
)

encoder_vectorizer.adapt(encoder_text)

encoder_input = encoder_vectorizer(
    tf.constant(encoder_text)
)

encoder_embedding = layers.Embedding(
    input_dim=1000,
    output_dim=32
)

encoder_x = encoder_embedding(encoder_input)

encoder_lstm = layers.LSTM(
    64,
    return_state=True
)

encoder_output, h, c = encoder_lstm(
    encoder_x
)

print("Encoder Output Shape:", encoder_output.shape)
print("Hidden State Shape:", h.shape)
print("Cell State Shape:", c.shape)

# DECODER
decoder_vectorizer = layers.TextVectorization(
    max_tokens=1000,
    output_mode="int",
    output_sequence_length=6
)

decoder_vectorizer.adapt(
    decoder_input_text + decoder_target_text
)

decoder_input = decoder_vectorizer(
    tf.constant(decoder_input_text)
)

decoder_target = decoder_vectorizer(
    tf.constant(decoder_target_text)
)

decoder_embedding = layers.Embedding(
    input_dim=1000,
    output_dim=32
)

decoder_x = decoder_embedding(
    decoder_input
)

decoder_lstm = layers.LSTM(
    64,
    return_sequences=True
)

decoder_output = decoder_lstm(
    decoder_x,
    initial_state=[h, c]
)

output_layer = layers.Dense(
    1000,
    activation="softmax"
)

output = output_layer(
    decoder_output
)

print("Decoder Input Shape:", decoder_input.shape)
print("Decoder Target Shape:", decoder_target.shape)
print("Decoder Output Shape:", output.shape)