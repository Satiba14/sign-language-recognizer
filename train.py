"""
Sign Language CNN Training Script
------------------------------------
Trains a small CNN from scratch on the hand-crop dataset produced by
data_collection/collect_data.py.

Expected data layout:
    data/raw/A/*.jpg
    data/raw/B/*.jpg
    ...
    data/raw/Y/*.jpg   (J and Z excluded - they require motion)

Usage:
    python train.py --data_dir ../data/raw --epochs 30 --batch_size 32
"""

import argparse
import os
import json

import tensorflow as tf
from tensorflow.keras import layers, models


IMG_SIZE = 128
NUM_CHANNELS = 3


def build_model(num_classes: int) -> tf.keras.Model:
    """
    Small CNN, deliberately kept simple:
    - 3 conv blocks (conv -> batchnorm -> relu -> maxpool) to progressively
      extract spatial features and downsample
    - GlobalAveragePooling instead of Flatten+Dense to cut parameter count
      and reduce overfitting on a modest-sized dataset
    - Dropout before the final classification layer for regularization
    """
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, NUM_CHANNELS))

    x = layers.Rescaling(1.0 / 255)(inputs)

    # Block 1
    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    # Block 2
    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    # Block 3
    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs, name="sign_cnn")


def build_datasets(data_dir: str, batch_size: int, val_split: float = 0.2, seed: int = 42):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode="categorical",
    )

    class_names = train_ds.class_names  # alphabetical order, matches folder names

    # Light augmentation: helps a lot since webcam data has limited lighting/angle variety
    augmentation = tf.keras.Sequential([
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
        layers.RandomBrightness(0.15),
        layers.RandomContrast(0.15),
    ])

    train_ds = train_ds.map(lambda x, y: (augmentation(x, training=True), y))

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)

    return train_ds, val_ds, class_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="../data/raw")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="../models")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    train_ds, val_ds, class_names = build_datasets(args.data_dir, args.batch_size)
    print(f"Classes found ({len(class_names)}): {class_names}")

    model = build_model(num_classes=len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=6, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(args.output_dir, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # Save final model + label mapping together so inference doesn't need to guess order
    model.save(os.path.join(args.output_dir, "sign_cnn_final.keras"))
    with open(os.path.join(args.output_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f)

    val_acc = max(history.history["val_accuracy"])
    print(f"\nBest validation accuracy: {val_acc:.4f}")
    print(f"Model + class_names.json saved to {args.output_dir}")


if __name__ == "__main__":
    main()
