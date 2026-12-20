"""
MNIST dense neural network (from 1mnistusingNN.ipynb).

Flattened 28x28 images → Dense(512)-ReLU → Dense(512)-ReLU → Dense(10)-softmax
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential


def build_model(input_dim: int = 784, num_classes: int = 10) -> Sequential:
    model = Sequential(
        [
            Dense(512, activation="relu", input_shape=(input_dim,)),
            Dense(512, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST dense NN")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_valid, y_valid) = mnist.load_data()
    print(f"train shape: {x_train.shape}, valid shape: {x_valid.shape}")
    print(f"dtype={x_train.dtype}, min={x_train.min()}, max={x_train.max()}")

    # show one sample
    fig, ax = plt.subplots()
    ax.imshow(x_train[0], cmap="gray")
    ax.set_title(f"label={y_train[0]}")
    ax.axis("off")
    fig.savefig(out / "sample_digit.png", dpi=120)
    plt.close(fig)

    # normalize + flatten
    x_train = (x_train.astype("float32") / 255.0).reshape(-1, 784)
    x_valid = (x_valid.astype("float32") / 255.0).reshape(-1, 784)

    num_categories = 10
    y_train_oh = keras.utils.to_categorical(y_train, num_categories)
    y_valid_oh = keras.utils.to_categorical(y_valid, num_categories)

    model = build_model()
    model.summary()

    history = model.fit(
        x_train,
        y_train_oh,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1,
        validation_data=(x_valid, y_valid_oh),
    )

    # plot accuracy / loss
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=120)
    plt.close(fig)

    final_acc = history.history["val_accuracy"][-1]
    print(f"Final val accuracy: {final_acc:.4f}")
    print(f"Plots saved under {out}/")


if __name__ == "__main__":
    main()
