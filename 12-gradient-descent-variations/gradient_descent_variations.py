"""
Gradient descent variants for 1-D linear regression (MSE).
From DLN_gradientDescentVariations.ipynb — cleaned, runnable implementations.

Methods: batch GD, SGD, mini-batch GD, momentum, RMSProp, Adam.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def make_data(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.arange(n, dtype=float).reshape(-1, 1)
    noise = rng.random(n)
    y = (2.0 * np.arange(n) + noise).reshape(-1, 1)
    return X, y


def predict(W: np.ndarray, b: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ W + b


def mse(W: np.ndarray, b: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    err = predict(W, b, X) - y
    return float(np.mean(err**2))


def gradients(W: np.ndarray, b: np.ndarray, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """d(MSE)/dW, d(MSE)/db for y_hat = XW + b."""
    m = X.shape[0]
    err = predict(W, b, X) - y
    dW = (2.0 / m) * (X.T @ err)
    db = (2.0 / m) * np.sum(err, axis=0, keepdims=True)
    return dW, db


def run_batch(X, y, alpha, iterations):
    W = np.zeros((1, 1))
    b = np.zeros((1, 1))
    costs = []
    for _ in range(iterations):
        dW, db = gradients(W, b, X, y)
        W = W - alpha * dW
        b = b - alpha * db
        costs.append(mse(W, b, X, y))
    return costs, W, b


def run_sgd(X, y, alpha, iterations, seed=0):
    rng = np.random.default_rng(seed)
    W = np.zeros((1, 1))
    b = np.zeros((1, 1))
    costs = []
    n = X.shape[0]
    for _ in range(iterations):
        i = int(rng.integers(0, n))
        Xi, yi = X[i : i + 1], y[i : i + 1]
        dW, db = gradients(W, b, Xi, yi)
        W = W - alpha * dW
        b = b - alpha * db
        costs.append(mse(W, b, X, y))
    return costs, W, b


def run_minibatch(X, y, alpha, iterations, batch_size=8, seed=0):
    rng = np.random.default_rng(seed)
    W = np.zeros((1, 1))
    b = np.zeros((1, 1))
    costs = []
    n = X.shape[0]
    for _ in range(iterations):
        idx = rng.choice(n, size=min(batch_size, n), replace=False)
        dW, db = gradients(W, b, X[idx], y[idx])
        W = W - alpha * dW
        b = b - alpha * db
        costs.append(mse(W, b, X, y))
    return costs, W, b


def run_momentum(X, y, alpha, iterations, beta=0.9):
    W = np.zeros((1, 1))
    b = np.zeros((1, 1))
    VdW = np.zeros_like(W)
    Vdb = np.zeros_like(b)
    costs = []
    for _ in range(iterations):
        dW, db = gradients(W, b, X, y)
        VdW = beta * VdW + (1 - beta) * dW
        Vdb = beta * Vdb + (1 - beta) * db
        W = W - alpha * VdW
        b = b - alpha * Vdb
        costs.append(mse(W, b, X, y))
    return costs, W, b


def run_rmsprop(X, y, alpha, iterations, beta=0.9, eps=1e-8):
    W = np.zeros((1, 1))
    b = np.zeros((1, 1))
    SdW = np.zeros_like(W)
    Sdb = np.zeros_like(b)
    costs = []
    for _ in range(iterations):
        dW, db = gradients(W, b, X, y)
        SdW = beta * SdW + (1 - beta) * (dW**2)
        Sdb = beta * Sdb + (1 - beta) * (db**2)
        W = W - alpha * dW / (np.sqrt(SdW) + eps)
        b = b - alpha * db / (np.sqrt(Sdb) + eps)
        costs.append(mse(W, b, X, y))
    return costs, W, b


def run_adam(X, y, alpha, iterations, beta1=0.9, beta2=0.999, eps=1e-8):
    W = np.zeros((1, 1))
    b = np.zeros((1, 1))
    VdW = np.zeros_like(W)
    Vdb = np.zeros_like(b)
    SdW = np.zeros_like(W)
    Sdb = np.zeros_like(b)
    costs = []
    for t in range(1, iterations + 1):
        dW, db = gradients(W, b, X, y)
        VdW = beta1 * VdW + (1 - beta1) * dW
        Vdb = beta1 * Vdb + (1 - beta1) * db
        SdW = beta2 * SdW + (1 - beta2) * (dW**2)
        Sdb = beta2 * Sdb + (1 - beta2) * (db**2)
        VdW_c = VdW / (1 - beta1**t)
        Vdb_c = Vdb / (1 - beta1**t)
        SdW_c = SdW / (1 - beta2**t)
        Sdb_c = Sdb / (1 - beta2**t)
        W = W - alpha * VdW_c / (np.sqrt(SdW_c) + eps)
        b = b - alpha * Vdb_c / (np.sqrt(Sdb_c) + eps)
        costs.append(mse(W, b, X, y))
    return costs, W, b


def main() -> None:
    parser = argparse.ArgumentParser(description="GD optimizer comparison")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    X, y = make_data()
    print(f"X shape={X.shape}, y shape={y.shape}")

    methods = {
        "Batch GD": run_batch(X, y, args.alpha, args.iterations),
        "SGD": run_sgd(X, y, args.alpha, args.iterations),
        "Mini-batch": run_minibatch(X, y, args.alpha, args.iterations),
        "Momentum": run_momentum(X, y, args.alpha, args.iterations),
        "RMSProp": run_rmsprop(X, y, args.alpha * 0.1, args.iterations),  # smaller lr typical
        "Adam": run_adam(X, y, args.alpha * 0.1, args.iterations),
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (costs, W, b) in methods.items():
        ax.plot(range(len(costs)), costs, label=f"{name} (final MSE={costs[-1]:.4f})")
        print(f"{name:12s}  W={float(W):.4f}  b={float(b):.4f}  final MSE={costs[-1]:.6f}")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE (full dataset)")
    ax.set_title("Gradient descent variants")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    path = out / "optimizer_comparison.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
