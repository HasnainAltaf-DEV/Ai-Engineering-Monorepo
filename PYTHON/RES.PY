import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.applications.inception_v3 import preprocess_input
# ============================================
# 1. BASIC SETTINGS
# ============================================
DIRECTORY_DIR = r"C:\Users\Hp\Downloads\PetImages"
IMAGE_SIZE = (128, 128)
BATCH = 30
SEED = 128
EPOCH = 3
# ============================================
# 2. TRAINING DATASET
# ============================================
TRAIN_DATASET = tf.keras.utils.image_dataset_from_directory(
    DIRECTORY_DIR,
    validation_split=0.20,
    subset="training",
    batch_size=BATCH,
    image_size=IMAGE_SIZE,
    seed=SEED,
    label_mode="binary",
    color_mode="rgb"
)


# ============================================
# 3. VALIDATION DATASET
# ============================================

VALI_DATASET = tf.keras.utils.image_dataset_from_directory(

    DIRECTORY_DIR,

    validation_split=0.20,

    subset="validation",

    batch_size=BATCH,

    image_size=IMAGE_SIZE,

    seed=SEED,

    label_mode="binary",

    color_mode="rgb"
)


print("\nClasses:", TRAIN_DATASET.class_names)


# ============================================
# 4. INCEPTIONV3 PREPROCESSING
# ============================================

TRAIN_DATASET = TRAIN_DATASET.map(

    lambda x, y: (preprocess_input(x), y)

).apply(
    tf.data.experimental.ignore_errors()
)


VALI_DATASET = VALI_DATASET.map(

    lambda x, y: (preprocess_input(x), y)

).apply(
    tf.data.experimental.ignore_errors()
)


# ============================================
# 5. INCEPTIONV3
# ============================================

INCEPTION = tf.keras.applications.InceptionV3(

    weights="imagenet",

    include_top=False,

    input_shape=(128, 128, 3)
)


# Freeze pretrained weights

INCEPTION.trainable = False


# ============================================
# 6. OUR MODEL
# ============================================

MODEL = tf.keras.Sequential([

    # Input
    tf.keras.layers.Input(
        shape=(128, 128, 3)
    ),

    # InceptionV3 = Feature Extractor
    INCEPTION,

    # Feature Maps → Single Vector
    tf.keras.layers.GlobalAveragePooling2D(),

    # Our Classifier
    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    # Reduce Overfitting
    tf.keras.layers.Dropout(0.5),

    # Final Cat/Dog prediction
    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )
])


# ============================================
# 7. COMPILE
# ============================================

MODEL.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]
)


# ============================================
# 8. MODEL SUMMARY
# ============================================

MODEL.summary()


# ============================================
# 9. TRAINING
# ============================================

RESULT = MODEL.fit(

    TRAIN_DATASET,

    validation_data=VALI_DATASET,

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

plt.title("InceptionV3 Model Accuracy")

plt.legend()

plt.show()
# import tensorflow as tf
# import matplotlib.pyplot as plt

# from tensorflow.keras.applications.resnet50 import preprocess_input


# # ============================================
# # 1. BASIC SETTINGS
# # ============================================

# DIRECTORY_DIR = r"C:\Users\Hp\Downloads\PetImages"

# IMAGE_SIZE = (128, 128)
# BATCH = 30
# SEED = 128
# EPOCH = 3


# # ============================================
# # 2. TRAINING DATASET
# # ============================================

# TRAIN_DATASET = tf.keras.utils.image_dataset_from_directory(
#     DIRECTORY_DIR,
#     validation_split=0.20,
#     subset="training",
#     batch_size=BATCH,
#     image_size=IMAGE_SIZE,
#     seed=SEED,
#     label_mode="binary"
# )


# # ============================================
# # 3. VALIDATION DATASET
# # ============================================

# VALI_DATASET = tf.keras.utils.image_dataset_from_directory(
#     DIRECTORY_DIR,
#     validation_split=0.20,
#     subset="validation",
#     batch_size=BATCH,
#     image_size=IMAGE_SIZE,
#     seed=SEED,
#     label_mode="binary"
# )


# print("\nClasses:", TRAIN_DATASET.class_names)


# # ============================================
# # 4. RESNET50 PREPROCESSING
# # ============================================

# TRAIN_DATASET = TRAIN_DATASET.map(
#     lambda x, y: (preprocess_input(x), y)
# ).apply(tf.data.experimental.ignore_errors())

# VALI_DATASET = VALI_DATASET.map(
#     lambda x, y: (preprocess_input(x), y)
# ).apply(tf.data.experimental.ignore_errors())


# # ============================================
# # 5. RESNET50
# # ============================================

# RESNET = tf.keras.applications.ResNet50(
#     weights="imagenet",
#     include_top=False,
#     input_shape=(128, 128, 3)
# )


# # ResNet ke pretrained weights ko freeze karna
# RESNET.trainable = False


# # ============================================
# # 6. OUR MODsdEL
# # ============================================

# MODEL = tf.keras.Sequential([

#     # Input
#     tf.keras.layers.Input(shape=(128, 128, 3)),

#     # ResNet50 = Feature Extractor
#     RESNET,

#     # Feature Maps → Single Vector
#     tf.keras.layers.GlobalAveragePooling2D(),

#     # Classifier
#     tf.keras.layers.Dense(
#         128,
#         activation="relu"
#     ),

#     # Overfitting reduce
#     tf.keras.layers.Dropout(0.5),

#     # Final Cat/Dog prediction
#     tf.keras.layers.Dense(
#         1,
#         activation="sigmoid"
#     )
# ])


# # ============================================
# # 7. COMPILE
# # ============================================

# MODEL.compile(
#     optimizer="adam",
#     loss="binary_crossentropy",
#     metrics=["accuracy"]
# )


# # ============================================
# # 8. MODEL SUMMARY
# # ============================================

# MODEL.summary()


# # ============================================
# # 9. TRAINING
# # ============================================

# RESULT = MODEL.fit(
#     TRAIN_DATASET,
#     validation_data=VALI_DATASET,
#     epochs=EPOCH
# )


# # ============================================
# # 10. ACCURACY GRAPH
# # ============================================

# plt.plot(
#     RESULT.history["accuracy"],
#     label="Training"
# )

# plt.plot(
#     RESULT.history["val_accuracy"],
#     label="Validation"
# )

# plt.xlabel("Epochs")
# plt.ylabel("Accuracy")
# plt.title("ResNet50 Model Accuracy")
# plt.legend()

# plt.show()