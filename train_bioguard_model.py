import os
import sys

# Suppress TensorFlow C++ verbose startup log messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

# ==========================================
# TRAINING CONFIGURATION
# ==========================================
DATASET_DIR = "dataset"
LABELS = ["Glass", "Metal", "PPE", "Plastic", "Sharps", "Unknown"]
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 8
OUTPUT_TFLITE_PATH = "bioguard_mobilenetv2.tflite"
OUTPUT_KERAS_PATH = "bioguard_model.h5"


def create_synthetic_dataset_if_empty():
    """
    Creates sample placeholder images in dataset/ if no user dataset is present.
    Allows testing the complete training pipeline immediately.
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    images_created = 0

    for label in LABELS:
        class_dir = os.path.join(DATASET_DIR, label)
        os.makedirs(class_dir, exist_ok=True)
        existing = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

        if len(existing) < 10:
            print(f"[DATASET] Creating sample synthetic training images for class: '{label}'...")
            for i in range(15):
                # Generate synthetic image tensor with color bias per class
                if label == "PPE":
                    img_data = np.random.randint(150, 255, (224, 224, 3), dtype=np.uint8)  # White/Light blue
                elif label == "Plastic":
                    img_data = np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8)
                elif label == "Glass":
                    img_data = np.random.randint(180, 240, (224, 224, 3), dtype=np.uint8)
                elif label == "Sharps":
                    img_data = np.random.randint(50, 150, (224, 224, 3), dtype=np.uint8)
                elif label == "Metal":
                    img_data = np.random.randint(120, 180, (224, 224, 3), dtype=np.uint8)  # Metallic gray
                else:
                    img_data = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

                tf.keras.utils.save_img(os.path.join(class_dir, f"sample_{i+1}.jpg"), img_data)
                images_created += 1

    if images_created > 0:
        print(f"[DATASET] Note: Created synthetic images in '{DATASET_DIR}/'. Replace with real photos for production!")


def build_and_train_model():
    print("\n=======================================================")
    print(" BioGuard: MobileNetV2 Transfer Learning Trainer       ")
    print("=======================================================\n")

    create_synthetic_dataset_if_empty()

    # Load dataset using Keras image dataset generator
    print(f"[1/4] Loading image dataset from '{DATASET_DIR}'...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print(f"[DATASET] Detected classes ({len(class_names)}): {class_names}")

    # Optimize data pipeline for performance and low memory footprint
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    # Data Augmentation pipeline to prevent overfitting
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.1),
    ])

    # Load MobileNetV2 with pre-trained ImageNet weights (exclude top classification layer)
    print("[2/4] Initializing MobileNetV2 base backbone (ImageNet pre-trained)...")
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False  # Freeze base backbone layers during initial training

    # Build full transfer learning architecture
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(class_names), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # Train model
    print(f"\n[3/4] Training model for {EPOCHS} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )

    # Save full Keras H5 model
    model.save(OUTPUT_KERAS_PATH)
    print(f"[SAVE] Full Keras model saved to: '{OUTPUT_KERAS_PATH}'")

    # Convert to TFLite format for Raspberry Pi Edge AI
    print("\n[4/4] Converting model to TFLite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # Enable post-training float16 quantization for small model size & fast Pi inference
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    
    tflite_model = converter.convert()

    with open(OUTPUT_TFLITE_PATH, "wb") as f:
        f.write(tflite_model)

    print(f"[SUCCESS] TFLite Model saved successfully to: '{OUTPUT_TFLITE_PATH}'")
    print("You can now run 'python bioguard_segregation.py' to perform live visual classification!")


if __name__ == "__main__":
    build_and_train_model()
