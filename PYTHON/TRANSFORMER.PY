import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Dataset
encoder_text = [
    "i love ai",
    "i love coding",
    "i like deep learning"
]
decoder_input_text = [
    "<start> j aime ai",
    "<start> j aime coder",
    "<start> j aime apprentissage profond"
]
decoder_target_text = [
    "j aime ai <end>",
    "j aime coder <end>",
    "j aime apprentissage profond <end>"
]

# Tokenization
enc_vec = layers.TextVectorization(output_mode="int", output_sequence_length=6)
dec_vec = layers.TextVectorization(output_mode="int", output_sequence_length=6)
enc_vec.adapt(encoder_text)
dec_vec.adapt(decoder_input_text + decoder_target_text)

encoder_input = enc_vec(tf.constant(encoder_text))
decoder_input = dec_vec(tf.constant(decoder_input_text))
decoder_target = dec_vec(tf.constant(decoder_target_text))

enc_vocab = len(enc_vec.get_vocabulary())
dec_vocab = len(dec_vec.get_vocabulary())

embed_dim = 32
num_heads = 2
ff_dim = 64

# Embedding + Positional Encoding
class PositionalEmbedding(layers.Layer):
    def __init__(self, vocab_size, max_len, dim):
        super().__init__()
        self.token = layers.Embedding(vocab_size, dim)
        self.position = layers.Embedding(max_len, dim)
    
    def call(self, x):
        positions = keras.ops.arange(0, keras.ops.shape(x)[1])
        return self.token(x) + self.position(positions)

enc_embedding = PositionalEmbedding(enc_vocab, 6, embed_dim)
dec_embedding = PositionalEmbedding(dec_vocab, 6, embed_dim)

# Encoder and 
encoder_inputs = keras.Input((6,), dtype="int32")
x = enc_embedding(encoder_inputs)
attn = layers.MultiHeadAttention(num_heads, key_dim=16)(x, x)
x = layers.LayerNormalization()(x + attn)
ffn = layers.Dense(ff_dim, activation="relu")(x)
ffn = layers.Dense(embed_dim)(ffn)
encoder_output = layers.LayerNormalization()(x + ffn)

# Decoder
decoder_inputs = keras.Input((6,), dtype="int32")
y = dec_embedding(decoder_inputs)

masked_attn = layers.MultiHeadAttention(num_heads, key_dim=16)(
    y, y, use_causal_mask=True
)
y = layers.LayerNormalization()(y + masked_attn)

cross_attn = layers.MultiHeadAttention(num_heads, key_dim=16)(
    y, encoder_output, encoder_output
)
y = layers.LayerNormalization()(y + cross_attn)

ffn = layers.Dense(ff_dim, activation="relu")(y)
ffn = layers.Dense(embed_dim)(ffn)
y = layers.LayerNormalization()(y + ffn)
                               
# Output
output = layers.Dense(dec_vocab, activation="softmax")(y)

# Transformer Model
model = keras.Model(
    [encoder_inputs, decoder_inputs],
    output
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    [encoder_input, decoder_input],
    decoder_target,
    epochs=20
)
print(enc_vec.get_vocabulary())
print(dec_vec.get_vocabulary())