import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications.resnet50 import preprocess_input


# ============================================
# 1. BASIC SETTINGS
# ============================================

DATASET_DIR = r"C:\Users\Hp\Downloads\PetImages"

BATCH_SIZE = 32
SEED = 128
EPOCH = 3
IMAGE_SIZE = (128, 128)


# ============================================
# 2. TRAINING DATASET
# ============================================

TRAIN_DS = tf.keras.utils.image_dataset_from_directory(

    DATASET_DIR,

    subset="training",

    validation_split=0.20,

    image_size=IMAGE_SIZE,

    seed=SEED,

    batch_size=BATCH_SIZE,

    label_mode="binary"
)


# ============================================
# 3. VALIDATION DATASET
# ============================================

VALDI_DS = tf.keras.utils.image_dataset_from_directory(

    DATASET_DIR,

    subset="validation",

    validation_split=0.20,

    image_size=IMAGE_SIZE,

    seed=SEED,

    batch_size=BATCH_SIZE,

    label_mode="binary"
)


print("CLASS NAME:", TRAIN_DS.class_names)


# ============================================
# 4. RESNET PREPROCESSING
# ============================================

TRAIN_DS = TRAIN_DS.map(
    lambda x, y: (preprocess_input(x), y)
)

VALDI_DS = VALDI_DS.map(
    lambda x, y: (preprocess_input(x), y)
)


# ============================================
# 5. RESNET50
# ============================================

RESNET50 = tf.keras.applications.ResNet50(

    weights="imagenet",

    include_top=False,

    input_shape=(128, 128, 3)
)


# Freeze ResNet weights
RESNET50.trainable = False


# ============================================
# 6. OUR MODEL
# ============================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(128, 128, 3)),

    RESNET50,

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )
])


# ============================================
# 7. COMPILE
# ============================================

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]
)


# ============================================
# 8. MODEL SUMMARY
# ============================================

model.summary()


# ============================================
# 9. TRAINING
# ============================================

RESULT = model.fit(

    TRAIN_DS,

    validation_data=VALDI_DS,

    epochs=EPOCH
)


# ============================================
# 10. ACCURACY GRAPH
# ============================================

plt.plot(
    RESULT.history["accuracy"],
    label="Training"
)

plt.plot(
    RESULT.history["val_accuracy"],
    label="Validation"
)

plt.xlabel("Epochs")

plt.ylabel("Accuracy")

plt.title("ResNet Model Accuracy")

plt.legend()

plt.show()