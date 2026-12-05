
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "finetuning_grouped_20261101_103802"
)

MODEL_PATH = MODEL_DIR / "ecocycle_mobilenetv2_finetuned_best.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

IMAGE_SIZE = (224, 224)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not CLASS_NAMES_PATH.is_file():
    raise FileNotFoundError(f"Class names not found: {CLASS_NAMES_PATH}")

CLASS_NAMES = json.loads(
    CLASS_NAMES_PATH.read_text(encoding="utf-8")
)

MODEL = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

if MODEL.output_shape[-1] != len(CLASS_NAMES):
    raise ValueError("Model output and class names do not match")


def predict_image(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        raw = tf.io.read_file(str(image_path))

        image = tf.io.decode_image(
            raw,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32)

        image = tf.keras.applications.mobilenet_v2.preprocess_input(
            image
        )

        image_array = image.numpy()

    except (tf.errors.InvalidArgumentError, OSError) as exc:
        raise ValueError(
            "Invalid or unreadable image file"
        ) from exc

    image_array = np.expand_dims(image_array, axis=0)

    predictions = MODEL.predict(
        image_array,
        verbose=0
    )[0]

    top_indices = np.argsort(predictions)[::-1][:3]
    predicted_index = int(top_indices[0])

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(predictions[predicted_index]),
        "top_predictions": [
            {
                "class_name": CLASS_NAMES[int(index)],
                "confidence": float(predictions[index])
            }
            for index in top_indices
        ]
    }
