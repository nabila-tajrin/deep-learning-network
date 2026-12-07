"""
Lab 3 — Art generator using GAN (DCGAN-style portraits)

Clean, runnable version of the DLN Colab lab:
load portrait images → build generator & discriminator → train GAN → save samples.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    LeakyReLU,
    Reshape,
    UpSampling2D,
    ZeroPadding2D,
)
from tensorflow.keras.optimizers import Adam

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
np.random.seed(42)
tf.random.set_seed(42)

LATENT_DIM = 100
IMG_SIZE = 64


def load_dataset(data_dir: str, batch_size: int = 64) -> tf.data.Dataset:
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Data folder not found: {data_dir}\n"
            "Create it and put portrait images inside, e.g. data/portraits/*.jpg"
        )

    ds = tf.keras.preprocessing.image_dataset_from_directory(
        str(data_dir),
        label_mode=None,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    # Normalize to [0, 1] for display; generator uses tanh so we map to [-1, 1] in train
    ds = ds.map(lambda x: (x / 127.5) - 1.0, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_generator(latent_dim: int = LATENT_DIM) -> Sequential:
    model = Sequential(name="generator")
    model.add(Dense(4 * 4 * 256, activation="relu", input_dim=latent_dim))
    model.add(Reshape((4, 4, 256)))

    model.add(UpSampling2D())
    model.add(Conv2D(256, kernel_size=3, padding="same"))
    model.add(BatchNormalization(momentum=0.8))
    model.add(Activation("relu"))

    model.add(UpSampling2D())
    model.add(Conv2D(256, kernel_size=3, padding="same"))
    model.add(BatchNormalization(momentum=0.8))
    model.add(Activation("relu"))

    model.add(UpSampling2D())
    model.add(Conv2D(256, kernel_size=3, padding="same"))
    model.add(BatchNormalization(momentum=0.8))
    model.add(Activation("relu"))

    model.add(UpSampling2D())
    model.add(Conv2D(128, kernel_size=3, padding="same"))
    model.add(BatchNormalization(momentum=0.8))
    model.add(Activation("relu"))

    model.add(Conv2D(3, kernel_size=3, padding="same"))
    model.add(Activation("tanh"))
    return model


def build_discriminator(img_shape=(IMG_SIZE, IMG_SIZE, 3)) -> Sequential:
    model = Sequential(name="discriminator")
    model.add(Conv2D(32, kernel_size=3, strides=2, input_shape=img_shape, padding="same"))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dropout(0.25))

    model.add(Conv2D(64, kernel_size=3, strides=2, padding="same"))
    model.add(ZeroPadding2D(padding=((0, 1), (0, 1))))
    model.add(BatchNormalization(momentum=0.8))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dropout(0.25))

    model.add(Conv2D(128, kernel_size=3, strides=2, padding="same"))
    model.add(BatchNormalization(momentum=0.8))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dropout(0.25))

    model.add(Conv2D(256, kernel_size=3, strides=1, padding="same"))
    model.add(BatchNormalization(momentum=0.8))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dropout(0.25))

    model.add(Conv2D(512, kernel_size=3, strides=1, padding="same"))
    model.add(BatchNormalization(momentum=0.8))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dropout(0.25))

    model.add(Flatten())
    model.add(Dense(1, activation="sigmoid"))
    return model


class GAN(tf.keras.Model):
    """Custom GAN with alternating D / G updates (Keras sample style from lab)."""

    def __init__(self, discriminator, generator, latent_dim: int):
        super().__init__()
        self.discriminator = discriminator
        self.generator = generator
        self.latent_dim = latent_dim

    def compile(self, d_optimizer, g_optimizer, loss_fn):
        super().compile()
        self.d_optimizer = d_optimizer
        self.g_optimizer = g_optimizer
        self.loss_fn = loss_fn
        self.d_loss_metric = tf.keras.metrics.Mean(name="d_loss")
        self.g_loss_metric = tf.keras.metrics.Mean(name="g_loss")

    @property
    def metrics(self):
        return [self.d_loss_metric, self.g_loss_metric]

    def train_step(self, real_images):
        batch_size = tf.shape(real_images)[0]
        seed = tf.random.normal(shape=(batch_size, self.latent_dim))
        generated_images = self.generator(seed)

        combined = tf.concat([generated_images, real_images], axis=0)
        labels = tf.concat(
            [tf.zeros((batch_size, 1)), tf.ones((batch_size, 1))], axis=0
        )
        # Label noise (lab trick)
        labels += 0.05 * tf.random.uniform(tf.shape(labels))

        with tf.GradientTape() as tape:
            predictions = self.discriminator(combined)
            d_loss = self.loss_fn(labels, predictions)
        grads = tape.gradient(d_loss, self.discriminator.trainable_weights)
        self.d_optimizer.apply_gradients(
            zip(grads, self.discriminator.trainable_weights)
        )

        seed = tf.random.normal(shape=(batch_size, self.latent_dim))
        misleading_labels = tf.ones((batch_size, 1))

        with tf.GradientTape() as tape:
            predictions = self.discriminator(self.generator(seed))
            g_loss = self.loss_fn(misleading_labels, predictions)
        grads = tape.gradient(g_loss, self.generator.trainable_weights)
        self.g_optimizer.apply_gradients(zip(grads, self.generator.trainable_weights))

        self.d_loss_metric.update_state(d_loss)
        self.g_loss_metric.update_state(g_loss)
        return {"d_loss": self.d_loss_metric.result(), "g_loss": self.g_loss_metric.result()}


def save_samples(generator, out_dir: Path, epoch: int, n: int = 16) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = tf.random.normal([n, LATENT_DIM])
    images = generator(seed, training=False)
    images = (images + 1.0) / 2.0  # back to [0, 1]

    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8, 8))
    axes = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(np.clip(images[i].numpy(), 0, 1))
        ax.axis("off")
    path = out_dir / f"epoch_{epoch:03d}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Lab 3 — Art generator GAN")
    parser.add_argument("--data_dir", type=str, default="data/portraits")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    dataset = load_dataset(args.data_dir, batch_size=args.batch_size)

    generator = build_generator(LATENT_DIM)
    discriminator = build_discriminator()
    generator.summary()
    discriminator.summary()

    gan = GAN(discriminator=discriminator, generator=generator, latent_dim=LATENT_DIM)
    gan.compile(
        d_optimizer=Adam(1.5e-4, 0.5),
        g_optimizer=Adam(1.5e-4, 0.5),
        loss_fn=tf.keras.losses.BinaryCrossentropy(),
    )

    out = Path(args.output_dir)
    for epoch in range(1, args.epochs + 1):
        history = gan.fit(dataset, epochs=1, verbose=1)
        d_loss = float(history.history["d_loss"][0])
        g_loss = float(history.history["g_loss"][0])
        print(f"Epoch {epoch}/{args.epochs}  d_loss={d_loss:.4f}  g_loss={g_loss:.4f}")
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            save_samples(generator, out, epoch)

    generator.save(out / "generator.keras")
    print("Done. Generator saved to", out / "generator.keras")


if __name__ == "__main__":
    main()
