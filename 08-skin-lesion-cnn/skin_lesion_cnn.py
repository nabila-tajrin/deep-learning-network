"""
DLNLCA2 — Skin lesion CNN (benign vs malignant)
Clean local version of DLNLCA2.ipynb.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def read_image_folder(folder: Path, img_size: int | None) -> np.ndarray:
    images = []
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")

    for filename in sorted(os.listdir(folder)):
        path = folder / filename
        if not path.is_file():
            continue
        try:
            img = Image.open(path).convert("RGB")
            if img_size is not None:
                img = img.resize((img_size, img_size))
            images.append(np.asarray(img))
        except Exception as exc:
            print(f"Skip {path}: {exc}")

    if not images:
        raise RuntimeError(f"No images loaded from {folder}")
    return np.asarray(images, dtype="uint8")


def load_data(data_dir: Path, img_size: int | None):
    train_benign = read_image_folder(data_dir / "train" / "benign", img_size)
    train_malignant = read_image_folder(data_dir / "train" / "malignant", img_size)
    test_benign = read_image_folder(data_dir / "test" / "benign", img_size)
    test_malignant = read_image_folder(data_dir / "test" / "malignant", img_size)

    y_benign_train = np.zeros(train_benign.shape[0])
    y_malignant_train = np.ones(train_malignant.shape[0])
    y_benign_test = np.zeros(test_benign.shape[0])
    y_malignant_test = np.ones(test_malignant.shape[0])

    X_train = np.concatenate((train_benign, train_malignant), axis=0)
    y_train = np.concatenate((y_benign_train, y_malignant_train), axis=0)
    X_test = np.concatenate((test_benign, test_malignant), axis=0)
    y_test = np.concatenate((y_benign_test, y_malignant_test), axis=0)

    train_idx = np.arange(X_train.shape[0])
    test_idx = np.arange(X_test.shape[0])
    np.random.shuffle(train_idx)
    np.random.shuffle(test_idx)
    X_train, y_train = X_train[train_idx], y_train[train_idx]
    X_test, y_test = X_test[test_idx], y_test[test_idx]

    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0
    return X_train, y_train, X_test, y_test


def plot_sample_images(X, y, out_path: Path, n_samples: int = 15) -> None:
    columns, rows = 5, 3
    fig = plt.figure(figsize=(12, 8))
    n = min(n_samples, len(X) - 1, columns * rows)
    for i in range(1, n + 1):
        ax = fig.add_subplot(rows, columns, i)
        ax.set_title("Benign" if y[i] == 0 else "Malignant")
        ax.imshow(X[i])
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_data_distribution(y_train, y_test, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar([0, 1], [np.sum(y_train == 0), np.sum(y_train == 1)], color=["steelblue", "salmon"])
    axes[0].set_xticks([0, 1], ["Benign", "Malignant"])
    axes[0].set_title("Training distribution")
    axes[1].bar([0, 1], [np.sum(y_test == 0), np.sum(y_test == 1)], color=["steelblue", "salmon"])
    axes[1].set_xticks([0, 1], ["Benign", "Malignant"])
    axes[1].set_title("Test distribution")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved {out_path}")


def build_model(input_shape) -> Sequential:
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def plot_history(history, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Skin lesion CNN (benign vs malignant)")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--img_size",
        type=int,
        default=224,
        help="Resize all images to this square size (set 0 to keep original sizes — requires uniform images)",
    )
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    img_size = None if args.img_size == 0 else args.img_size
    X_train, y_train, X_test, y_test = load_data(data_dir, img_size)
    print(
        f"Train: {X_train.shape}  Test: {X_test.shape}  "
        f"benign/malignant train counts: {(y_train == 0).sum()}/{(y_train == 1).sum()}"
    )

    plot_sample_images(X_train, y_train, out / "samples.png")
    plot_data_distribution(y_train, y_test, out / "class_distribution.png")

    data_gen = ImageDataGenerator(
        rotation_range=20, zoom_range=0.2, horizontal_flip=True
    )

    model = build_model(input_shape=X_train.shape[1:])
    model.summary()

    history = model.fit(
        data_gen.flow(X_train, y_train, batch_size=args.batch_size),
        validation_data=(X_test, y_test),
        epochs=args.epochs,
    )

    y_pred = (model.predict(X_test) > 0.5).astype("int32").ravel()
    scores = model.evaluate(X_test, y_test, verbose=0)
    print("Test loss / accuracy:", scores)
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=["Benign", "Malignant"]))

    plot_history(history, out / "training_history.png")
    model.save(out / "skin_lesion_model.keras")
    print("Model saved to", out / "skin_lesion_model.keras")


if __name__ == "__main__":
    main()
