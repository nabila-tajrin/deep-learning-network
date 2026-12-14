"""
Forward pass and backpropagation from scratch (NumPy).

Lab data from forwardpass_and_backpropagation.ipynb:
  4 patterns, 2 inputs → 2 hidden (sigmoid) → 1 output (sigmoid), MSE.

The notebook computed forward pass only (weights fixed → constant MSE).
This script also updates V and W via backprop so training is meaningful.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative_from_output(o: np.ndarray) -> np.ndarray:
    """d(sigmoid)/dz = o * (1 - o) when o = sigmoid(z)."""
    return o * (1.0 - o)


def main():
    parser = argparse.ArgumentParser(description="Forward pass + backprop demo")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.5, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    np.random.seed(args.seed)

    # Lab sample data
    X = np.array(
        [
            [0.4, -0.7],
            [0.3, -0.5],
            [0.6, 0.1],
            [0.2, 0.4],
        ],
        dtype=float,
    )
    y = np.array([0.1, 0.05, 0.3, 0.25], dtype=float)

    # Initial weights (same structure as notebook)
    # V: input(2) → hidden(2) ; notebook used V as 2x2 and I_h = V.T @ x
    V = np.array([[0.1, 0.4], [-0.2, 0.2]], dtype=float)  # shape (2, 2)
    W = np.array([0.2, -0.5], dtype=float)  # shape (2,)

    n_patterns = X.shape[0]
    mse_history = []

    for epoch in range(args.epochs):
        errors = []
        # Accumulate gradients over the epoch (batch style)
        dV = np.zeros_like(V)
        dW = np.zeros_like(W)

        for j in range(n_patterns):
            x = X[j]
            target = y[j]

            # ----- Forward pass (matches notebook) -----
            I_h = V.T @ x  # (2,)
            O_h = sigmoid(I_h)
            I_o = float(W @ O_h)
            O_o = float(sigmoid(I_o))

            err = target - O_o
            errors.append(err)

            if epoch == 0:
                print(f"pattern {j}: I_h={I_h}, O_h={O_h}, I_o={I_o:.6f}, O_o={O_o:.6f}, target={target}, err={err:.6f}")

            # ----- Backpropagation -----
            # Output delta
            delta_o = err * sigmoid_derivative_from_output(np.array(O_o))
            # Hidden deltas
            delta_h = (W * delta_o) * sigmoid_derivative_from_output(O_h)

            dW += delta_o * O_h
            # V columns correspond to hidden units; dV[:, k] += delta_h[k] * x
            dV += np.outer(x, delta_h)

        mse = float(np.mean(np.square(errors)))
        mse_history.append(mse)

        # Weight update (gradient ascent on -error^2 / 2  ≡ descent on MSE)
        W += args.lr * (dW / n_patterns)
        V += args.lr * (dV / n_patterns)

        print(f"epoch {epoch}: MSE={mse:.6f}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(range(args.epochs), mse_history, marker="o", markersize=3)
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("MSE vs Epoch (forward pass + backprop)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = out / "mse.png"
    plt.savefig(plot_path, dpi=120)
    plt.close()
    print(f"Saved {plot_path}")
    print("Final W:", W)
    print("Final V:\n", V)


if __name__ == "__main__":
    main()
