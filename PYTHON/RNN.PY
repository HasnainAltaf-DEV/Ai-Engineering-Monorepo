
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import TextVectorization, Embedding, LSTM, Dense
# 1. Dataset
reviews = tf.constant([
    "this movie is very good",
    "this film is amazing",
    "i really like this movie",
    "this movie is excellent",
    "this movie is very bad",
    "this film is terrible",
    "i hate this movie",
    "this movie is boring"
])
labels = tf.constant([1, 1, 1, 1, 0, 0, 0, 0])

# 2. Text Vectorization
vectorizer = TextVectorization(
    max_tokens=1000,
    output_mode="int",
    output_sequence_length=6
)
vectorizer.adapt(reviews)

# 3. Check text → numbers
sample = tf.constant(["this movie is very good"])
print("Text:", sample.numpy())
print("Tokens:", vectorizer(sample).numpy())
print("Token shape:", vectorizer(sample).shape)

# 4. Build LSTM model
model = Sequential([
    vectorizer,
    Embedding(input_dim=1000, output_dim=32),
    LSTM(32, return_sequences=False),
    Dense(1, activation="sigmoid")
])

# 5. Compile
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# 6. Model architecture
model.summary()

# 7. Train
history = model.fit(
    reviews,
    labels,
    epochs=50,
    batch_size=4,
    verbose=1
)

# 8. Test
test_reviews = tf.constant([
    "this movie is really good",
    "this movie is terrible",
    "i love this film",
    "this movie is boring"
])

# 9. Prediction
predictions = model.predict(test_reviews)

for review, prediction in zip(test_reviews.numpy(), predictions):
    probability = prediction[0]
    print("\nReview:", review.decode())
    print("Probability:", probability)
    if probability >= 0.5:
        print("Result: POSITIVE")
    else:
        print("Result: NEGATIVE")

# 10. Save model
model.save("movie_review_lstm.keras")
print("\nModel saved as movie_review_lstm.keras")

