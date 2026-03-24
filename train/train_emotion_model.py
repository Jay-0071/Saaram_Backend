"""
Enhanced Emotion Model Trainer for SAARAM
Uses a deeper CNN architecture with aggressive augmentation and class weights.
Trained on FER2013 dataset (7 emotions, 48x48 grayscale).

Usage:
    python train/train_emotion_model.py

Expected output: ~65-70% test accuracy (state-of-art for FER2013 is ~73%)
"""
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten, Dense,
                                     Dropout, BatchNormalization, GlobalAveragePooling2D)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import numpy as np
import os

# ================= CONFIG =================
IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 50  # More epochs with early stopping
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Fer2013")
MODEL_SAVE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "emotion_model.h5")
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
# =========================================

if not os.path.exists(DATASET_DIR):
    print(f"Error: Dataset directory '{DATASET_DIR}' not found.")
    print("Download FER2013 from: https://www.kaggle.com/datasets/msambare/fer2013")
    exit()

print(f"Loading dataset from {DATASET_DIR}...")

# ─── Aggressive Data Augmentation ───
# These transforms simulate real-world webcam conditions
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    zoom_range=0.15,
    shear_range=0.1,
    brightness_range=[0.8, 1.2],  # Simulate varying lighting
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(rescale=1.0/255)

train_data = train_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    shuffle=True
)

test_data = test_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "test"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    shuffle=False
)

print(f"Classes: {list(train_data.class_indices.keys())}")
print(f"Training samples: {train_data.samples}")
print(f"Test samples: {test_data.samples}")

# ─── Compute Class Weights (FER2013 is very imbalanced) ───
# 'disgust' has very few samples compared to 'happy'
from collections import Counter
counter = Counter(train_data.classes)
total = sum(counter.values())
n_classes = len(counter)
class_weights = {cls: total / (n_classes * count) for cls, count in counter.items()}
print(f"Class weights: {class_weights}")

# ─── Deep CNN Architecture ───
# 4 conv blocks + GlobalAveragePooling (much better than Flatten for small images)
print("\nBuilding enhanced emotion CNN model...")

model = Sequential([
    # Block 1: 32 filters
    Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    BatchNormalization(),
    Conv2D(32, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Block 2: 64 filters
    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Block 3: 128 filters
    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.3),

    # Block 4: 256 filters (deeper extraction)
    Conv2D(256, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(256, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.3),

    # Global Average Pooling instead of Flatten (reduces overfitting)
    GlobalAveragePooling2D(),

    # Dense layers
    Dense(512, activation="relu"),
    BatchNormalization(),
    Dropout(0.5),
    Dense(256, activation="relu"),
    BatchNormalization(),
    Dropout(0.5),
    Dense(len(EMOTION_LABELS), activation="softmax")
])

# Use Adam with a slightly lower learning rate for stability
model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ─── Callbacks ───
# Save the best model based on validation accuracy
checkpoint = ModelCheckpoint(
    MODEL_SAVE_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# Stop early if no improvement for 8 epochs
early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=8,
    restore_best_weights=True,
    verbose=1
)

# Reduce LR on plateau
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=1e-7,
    verbose=1
)

print("\n🚀 Training started...")
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop, reduce_lr],
    class_weight=class_weights  # Handle class imbalance
)

# ─── Final Evaluation ───
print("\n📊 Evaluating on test set...")
loss, accuracy = model.evaluate(test_data)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")

# Save final model
model.save(MODEL_SAVE_PATH)
print(f"\n✅ Training complete. Model saved as {MODEL_SAVE_PATH}")
print(f"Best validation accuracy achieved during training.")
