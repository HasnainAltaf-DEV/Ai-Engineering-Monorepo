# ============================================================
# LSTM (Long Short-Term Memory) - Complete TensorFlow Program
# Sequence-to-One Time Series Prediction
# ============================================================

# 1. IMPORT LIBRARIES
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout


# ============================================================
# 2. CREATE SEQUENCE DATA
# ============================================================

# Simple sequence:
# 1, 2, 3, 4, 5, 6, ... 100

sequence = np.arange(1, 101, dtype=np.float32)

print("Original sequence:")
print(sequence)


# ============================================================
# 3. CREATE INPUT (X) AND TARGET (y)
# ============================================================

# We will use 5 previous values to predict the next value.
#
# Example:
#
# Input:  [1, 2, 3, 4, 5]
# Output: 6
#
# Input:  [2, 3, 4, 5, 6]
# Output: 7

TIMESTEPS = 5

X = []
y = []

for i in range(len(sequence) - TIMESTEPS):

    X.append(sequence[i:i + TIMESTEPS])

    y.append(sequence[i + TIMESTEPS])


X = np.array(X)
y = np.array(y)


print("\nX shape before reshape:")
print(X.shape)

print("\ny shape:")
print(y.shape)


# ============================================================
# 4. RESHAPE X FOR LSTM
# ============================================================

# LSTM requires 3D input:
#
# (samples, timesteps, features)

X = X.reshape((X.shape[0], X.shape[1], 1))


print("\nX shape after reshape:")
print(X.shape)


# Example:
#
# X shape = (95, 5, 1)
#
# 95  = samples
# 5   = timesteps
# 1   = feature


# ============================================================
# 5. TRAIN / TEST SPLIT
# ============================================================

split = int(len(X) * 0.8)

X_train = X[:split]
y_train = y[:split]

X_test = X[split:]
y_test = y[split:]


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 6. BUILD LSTM MODEL
# ============================================================

model = Sequential([

    # Input shape:
    # timesteps = 5
    # features = 1
    Input(shape=(TIMESTEPS, 1)),

    # LSTM layer
    #
    # 64 = number of LSTM units
    #
    # return_sequences=False means:
    # LSTM gives only the final hidden output.
    LSTM(64, return_sequences=False),

    # Dropout helps reduce overfitting
    Dropout(0.2),

    # Final prediction
    Dense(1)
])


# ============================================================
# 7. DISPLAY MODEL ARCHITECTURE
# ============================================================

model.summary()


# ============================================================
# 8. COMPILE MODEL
# ============================================================

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)


# ============================================================
# 9. TRAIN THE MODEL
# ============================================================

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_test, y_test),

    epochs=50,

    batch_size=8,

    verbose=1
)


# ============================================================
# 10. EVALUATE MODEL
# ============================================================

test_loss, test_mae = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nTest Loss:", test_loss)
print("Test MAE:", test_mae)


# ============================================================
# 11. MAKE PREDICTIONS
# ============================================================

predictions = model.predict(X_test)


print("\nActual values:")
print(y_test[:10])

print("\nPredicted values:")
print(predictions[:10].flatten())


# ============================================================
# 12. PREDICT A NEW VALUE
# ============================================================

# Suppose we have:
#
# [96, 97, 98, 99, 100]
#
# We want the LSTM to predict:
#
# 101

new_sequence = np.array(
    [[96, 97, 98, 99, 100]],
    dtype=np.float32
)

# Convert to:
#
# (samples, timesteps, features)
#
new_sequence = new_sequence.reshape(
    (1, TIMESTEPS, 1)
)

prediction = model.predict(new_sequence)

print("\nPrediction for [96, 97, 98, 99, 100]:")
print(prediction[0][0])


# ============================================================
# 13. PLOT TRAINING AND VALIDATION LOSS
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("LSTM Training vs Validation Loss")

plt.legend()
plt.show()


# ============================================================
# 14. PLOT ACTUAL VS PREDICTED VALUES
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    y_test,
    label="Actual"
)

plt.plot(
    predictions.flatten(),
    label="Predicted"
)

plt.xlabel("Sample")
plt.ylabel("Value")
plt.title("Actual vs Predicted")

plt.legend()
plt.show()


# ============================================================
# 15. SAVE THE MODEL
# ============================================================

model.save("lstm_model.keras")

print("\nModel saved as: lstm_model.keras")