# Gradient Descent Variations

From notebook `DLN_gradientDescentVariations.ipynb`.

Implements common first-order optimizers for **linear regression** (MSE) on a small synthetic 1-D dataset, and plots MSE vs iteration for each method.

## Methods

| Method | Idea |
|--------|------|
| **Batch GD** | Gradients over the full dataset each step |
| **SGD** | One random sample per step |
| **Mini-batch GD** | Gradients over small batches |
| **Momentum** | Velocity = β·v + (1−β)·grad |
| **RMSProp** | Adaptive step using running average of grad² |
| **Adam** | Momentum + RMSProp with bias correction |

## Run

```bash
cd 12-gradient-descent-variations
pip install -r requirements.txt
python gradient_descent_variations.py --iterations 50
```

Saves comparison plot under `outputs/`.

> Note: The original notebook had incomplete stubs for Momentum/RMSProp/Adam (`derivative` undefined). This script uses correct MSE gradients for linear regression so all methods run end-to-end.
