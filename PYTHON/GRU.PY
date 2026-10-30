import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
# ==========================================
# 1. Temperature Data
# ==========================================
temperatures = np.array([
    25, 26, 27, 28, 29,
    30, 31, 32, 33, 34,
    35, 34, 33, 32, 31,
    30, 29, 28, 27, 26
], dtype=np.float32)
# ==========================================
# 2. Create Input Sequences and Targets
# ==========================================
sequence_length = 5
X = []
y = []
for i in range(len(temperatures) - sequence_length):
    # Previous 5 temperatures
    X.append(temperatures[i:i + sequence_length])
    # Next temperature = target
    y.append(temperatures[i + sequence_length])
X = np.array(X)
y = np.array(y)
# =========================================
# 3. Reshape Data for GRU
# ==========================================
X = X.reshape((X.shape[0], X.shape[1], 1))
print("X shape:", X.shape)
print("y shape:", y.shape)
# ==========================================
# 4. Build GRU Model
# ==========================================
model = tf.keras.Sequential([
    layers.GRU(32, input_shape=(sequence_length, 1)),
    layers.Dense(1)
])
# ==========================================
# 5. Compile Model
# ==========================================
model.compile(
    optimizer="adam",
    loss="mse"
)
# ==========================================
# 6. Train Model
# ==========================================
model.fit(
    X,
    y,
    epochs=100,
    verbose=1
)
# ==========================================
# 7. New Sequence for Prediction
# ==========================================
new_sequence = np.array([
    [30],
    [29],
    [28],
    [27],
    [26]
], dtype=np.float32)
# Shape:
# (1 sample, 5 timesteps, 1 feature)
new_sequence = new_sequence.reshape(1, 5, 1)
# ==========================================
# 8. Make Prediction
# ==========================================
prediction = model.predict(new_sequence)
print(
    "Predicted next temperature:",
    prediction[0][0]
)
