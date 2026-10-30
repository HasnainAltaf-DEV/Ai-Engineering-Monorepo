import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# Token + Position Embedding
class PositionalEmbedding(layers.Layer):
    def __init__(self, vocab_size, embd_dim, max_length):
        super().__init__()

        self.token_embedding = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embd_dim
        )

        self.position_embedding = layers.Embedding(
            input_dim=max_length,
            output_dim=embd_dim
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


# Encoder Block
class EncoderBlock(layers.Layer):
    def __init__(self, embd_dim, num_heads, ff_dim):
        super().__init__()

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embd_dim // num_heads
        )

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embd_dim)
        ])

        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()

    def call(self, x):
        # Self-Attention
        attention_output = self.attention(
            query=x,
            key=x,
            value=x
        )

        # Residual + Normalization
        x = self.norm1(x + attention_output)

        # Feed Forward Network
        ffn_output = self.ffn(x)

        # Residual + Normalization
        x = self.norm2(x + ffn_output)

        return x


# Encoder-Only Transformer
class EncoderOnlyTransformer(keras.Model):
    def __init__(
        self,
        vocab_size,
        embd_dim,
        max_length,
        num_heads,
        ff_dim,
        num_blocks
    ):
        super().__init__()

        self.embedding = PositionalEmbedding(
            vocab_size,
            embd_dim,
            max_length
        )

        self.encoder_blocks = [
            EncoderBlock(
                embd_dim,
                num_heads,
                ff_dim
            )
            for _ in range(num_blocks)
        ]

        # Classification output
        self.output_layer = layers.Dense(2)

    def call(self, x):
        x = self.embedding(x)

        for block in self.encoder_blocks:
            x = block(x)

        # Average all token representations
        x = tf.reduce_mean(x, axis=1)

        return self.output_layer(x)


# Small Dataset
TEXT = [
    "i love this",
    "this is good",
    "i hate this",
    "this is bad"
]

LABELS = [1, 1, 0, 0]


# Tokenization
vectorization = layers.TextVectorization(
    max_tokens=100,
    output_mode="int",
    output_sequence_length=4
)

vectorization.adapt(TEXT)

vocab = vectorization.get_vocabulary()
vocab_size = len(vocab)

tokens = vectorization(
    tf.constant(TEXT)
)

print(tokens)


# Model Settings
max_length = 4
embd_dim = 32
num_heads = 2
num_blocks = 2
ff_dim = 64


# Create Model
model = EncoderOnlyTransformer(
    vocab_size=vocab_size,
    embd_dim=embd_dim,
    max_length=max_length,
    num_heads=num_heads,
    ff_dim=ff_dim,
    num_blocks=num_blocks
)
# Compile
model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),
    metrics=["accuracy"]
)


# Training
model.fit(
    tokens,
    tf.constant(LABELS),
    epochs=100,
    verbose=0
)


# Test
test_text = ["i love this"]

test_tokens = vectorization(
    tf.constant(test_text)
)

logits = model(test_tokens)

predicted_class = tf.argmax(
    logits[0]
).numpy()

print("Input:", test_text[0])
print("Predicted class:", predicted_class)


