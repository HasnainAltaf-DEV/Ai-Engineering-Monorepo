import tensorflow as tf
import matplotlib.pyplot as plt


# ==========================================
# 1. SETTINGS
# ==========================================

DATASET_DIR = r"C:\Users\Hp\Downloads\PetImages"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 3
SEED = 123


# ==========================================
# 2. LOAD LOCAL CAT/DOG DATASET
# ==========================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.20,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

print("\nClasses:", train_ds.class_names)


# ==========================================
# 3. NORMALIZE + IGNORE BAD FILES
# ==========================================

train_ds = train_ds.map(
    lambda x, y: (x / 255.0, y)
).apply(
    tf.data.experimental.ignore_errors()
)

val_ds = val_ds.map(
    lambda x, y: (x / 255.0, y)
).apply(
    tf.data.experimental.ignore_errors()
)


# ==========================================
# 4. CNN MODEL
# ==========================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(128, 128, 3)),

    # Feature extraction
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    # Classification
    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(128,activation='relu'),
    tf.keras.layers.Dropout(0.5),

    # Cat = 0, Dog = 1
    tf.keras.layers.Dense(1, activation="sigmoid")
])


# ==========================================
# 5. COMPILE
# ==========================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ==========================================
# 6. TRAIN
# ==========================================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)


# ==========================================
# 7. SAVE MODEL
# ==========================================

model.save("cat_dog_cnn.keras")


# ==========================================
# 8. TRAINING GRAPH
# ==========================================

plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Accuracy")

plt.legend()
plt.show()