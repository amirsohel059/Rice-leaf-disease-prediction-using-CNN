from __future__ import annotations

from typing import Optional

import tensorflow as tf

from data_utils import DEFAULT_IMAGE_SIZE, DEFAULT_NUM_CLASSES

resize_and_rescale = tf.keras.Sequential([
    tf.keras.layers.Resizing(DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
    tf.keras.layers.Rescaling(1.0 / 255.0),
])

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
])


def build_model(
    image_size: int = DEFAULT_IMAGE_SIZE,
    channels: int = 3,
    num_classes: int = DEFAULT_NUM_CLASSES,
    include_augmentation: bool = True,
):
    """Build a compact CNN for rice leaf disease classification."""
    input_shape = (image_size, image_size, channels)
    layers = [
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Rescaling(1.0 / 255.0),
    ]

    if include_augmentation:
        layers.extend([
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.2),
        ])

    layers.extend([
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    return tf.keras.Sequential(layers)


def train_model(
    model,
    train_ds,
    val_ds=None,
    epochs: int = 100,
    batch_size: int = 8,
    verbose: int = 1,
):
    """Compile and train a rice disease model."""
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )

    history = model.fit(
        train_ds,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=val_ds,
        verbose=verbose,
    )
    return history


__all__ = ["build_model", "train_model"]


if __name__ == "__main__":
    import argparse

    from data_utils import cache_prefetch, get_dataset_partitions, load_dataset

    parser = argparse.ArgumentParser(description="Train the rice leaf disease CNN model.")
    parser.add_argument("--data-dir", default="Data", help="Directory that contains class folders.")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE, help="Input image size.")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--model-path", default="rice_leaf_model.keras", help="Output path for the trained model.")
    args = parser.parse_args()

    dataset = load_dataset(args.data_dir, image_size=args.image_size, batch_size=args.batch_size)
    train_ds, val_ds, test_ds = get_dataset_partitions(dataset)
    train_ds = cache_prefetch(train_ds)
    val_ds = cache_prefetch(val_ds)

    model = build_model(image_size=args.image_size, channels=3, num_classes=len(dataset.class_names))
    history = train_model(model, train_ds, val_ds=val_ds, epochs=args.epochs, batch_size=args.batch_size, verbose=1)
    model.save(args.model_path)
    print(f"Saved trained model to {args.model_path}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1] if 'val_accuracy' in history.history else 'n/a'}")
