from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import tensorflow as tf

DEFAULT_IMAGE_SIZE = 256
DEFAULT_BATCH_SIZE = 8
DEFAULT_NUM_CLASSES = 3
DEFAULT_CLASS_NAMES = ["Bacterial Leaf Blight", "Brown Spot", "Leaf Smut"]


def load_dataset(data_dir, image_size: int = DEFAULT_IMAGE_SIZE, batch_size: int = DEFAULT_BATCH_SIZE, shuffle: bool = True, seed: int = 12):
    """Load the rice disease dataset from a directory of class folders."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_path}")

    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        str(data_path),
        shuffle=shuffle,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        seed=seed,
    )
    return dataset


def get_dataset_partitions(
    ds,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    shuffle: bool = True,
    shuffle_size: int = 1000,
    seed: int = 12,
):
    """Split a tf.data.Dataset into train/validation/test partitions."""
    if not 0.0 < train_split < 1.0:
        raise ValueError("train_split must be between 0 and 1.")
    if not 0.0 <= val_split < 1.0 or not 0.0 <= test_split < 1.0:
        raise ValueError("validation and test splits must be between 0 and 1.")

    total = len(ds)
    if total == 0:
        raise ValueError("Dataset is empty; cannot partition it.")

    train_size = int(train_split * total)
    val_size = int(val_split * total)
    test_size = total - train_size - val_size

    if shuffle:
        ds = ds.shuffle(shuffle_size, seed=seed)

    train_ds = ds.take(train_size)
    val_ds = ds.skip(train_size).take(val_size)
    test_ds = ds.skip(train_size + val_size).take(test_size)

    return train_ds, val_ds, test_ds


def cache_prefetch(ds, shuffle_buffer: int = 500):
    """Apply a standard tf.data caching and prefetch configuration."""
    return ds.cache().shuffle(shuffle_buffer).prefetch(buffer_size=tf.data.AUTOTUNE)


__all__ = [
    "DEFAULT_IMAGE_SIZE",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_NUM_CLASSES",
    "DEFAULT_CLASS_NAMES",
    "load_dataset",
    "get_dataset_partitions",
    "cache_prefetch",
]
