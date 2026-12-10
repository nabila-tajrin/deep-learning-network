"""
Cats vs Dogs CNN classification
Clean local version of cats_dogs.ipynb (no Google Drive dependency).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

IMG_HEIGHT = 180
IMG_WIDTH = 180
BATCH_SIZE = 32


def load_datasets(data_dir: str, batch_size: int = BATCH_SIZE):
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset not found: {data_dir}\n"
            "Expected subfolders for each class, e.g. data/cat and data/dog"
        )

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        str(data_dir),
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=batch_size,
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        str(data_dir),
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=batch_size,
    )

    class_names = train_ds.class_names
    print("Classes:", class_names)

    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

    def preprocess(ds):
        return ds.map(lambda x, y: (normalization_layer(x), y))

    train_ds = preprocess(train_ds).prefetch(tf.data.AUTOTUNE)
    val_ds = preprocess(val_ds).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, class_names, normalization_layer


def build_model() -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Conv2D(
                32, (3, 3), activation="relu", input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
            ),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.Dense(2),  # logits for 2 classes
        ]
    )
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def predict_image(
    model: tf.keras.Model,
    image_path: str,
    class_names: list,
    normalization_layer,
) -> None:
    img = tf.keras.preprocessing.image.load_img(
        image_path, target_size=(IMG_HEIGHT, IMG_WIDTH)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    img_array = normalization_layer(img_array)
    predictions = model.predict(img_array)
    predicted_class = int(tf.argmax(predictions[0]).numpy())
    label = class_names[predicted_class] if predicted_class < len(class_names) else predicted_class
    print(f"Predicted class index: {predicted_class} ({label})")


def main():
    parser = argparse.ArgumentParser(description="Cats vs Dogs CNN")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Folder with class subdirs (cat/, dog/)",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="Optional path to a single image to classify after training",
    )
    parser.add_argument(
        "--save_model",
        type=str,
        default="cats_dogs_model.keras",
        help="Where to save the trained model",
    )
    args = parser.parse_args()

    train_ds, val_ds, class_names, normalization_layer = load_datasets(
        args.data_dir, batch_size=args.batch_size
    )

    model = build_model()
    model.summary()

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)
    val_loss, val_acc = model.evaluate(val_ds, verbose=2)
    print(f"\nValidation accuracy: {val_acc:.4f}  loss: {val_loss:.4f}")

    model.save(args.save_model)
    print(f"Model saved to {args.save_model}")

    if args.predict:
        predict_image(model, args.predict, class_names, normalization_layer)


if __name__ == "__main__":
    main()
