from __future__ import annotations

import numpy as np
import tensorflow as tf


def predict(model, image, class_names=None):
    """Predict a class for a single image and return its class name/confidence."""
    if isinstance(image, tf.Tensor):
        img_array = image.numpy()
    else:
        img_array = np.asarray(image)

    if img_array.ndim == 3:
        img_array = np.expand_dims(img_array, axis=0)

    if img_array.dtype != np.float32:
        img_array = img_array.astype(np.float32) / 255.0

    predictions = model.predict(img_array, verbose=0)
    predicted_index = int(np.argmax(predictions[0]))
    confidence = round(float(np.max(predictions[0])) * 100.0, 2)

    if class_names is not None:
        predicted_class = class_names[predicted_index]
        return predicted_class, confidence

    return predicted_index, confidence


def evaluate_model(model, ds):
    """Return the same list structure as Keras model.evaluate."""
    loss, accuracy = model.evaluate(ds, verbose=0)
    return [float(loss), float(accuracy)]


__all__ = ["predict", "evaluate_model"]


if __name__ == "__main__":
    import argparse

    from data_utils import load_dataset

    parser = argparse.ArgumentParser(description="Evaluate the rice leaf disease CNN model.")
    parser.add_argument("--model-path", required=True, help="Path to a trained .keras model file.")
    parser.add_argument("--data-dir", default="Data", help="Directory that contains class folders.")
    parser.add_argument("--image-size", type=int, default=256, help="Input image size.")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model_path)
    dataset = load_dataset(args.data_dir, image_size=args.image_size, batch_size=args.batch_size)
    results = evaluate_model(model, dataset)
    print(results)
