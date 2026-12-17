# Exp-1 — Logic Gates with Threshold Activation (Perceptron-style)

Implement **AND, OR, NOT, NAND, NOR** using weighted sum + threshold activation (same idea as a simple perceptron unit).

From notebook `exp_1.ipynb`.

## Activation

```text
n = sum(x_i * w_i)
output = 1 if n >= theta else 0     # or n <= theta for NOT / NAND / NOR
```

| Gate | Inputs | Weights | θ | Rule |
|------|--------|---------|---|------|
| AND | 2 | [1,1] | 2 | n ≥ θ |
| OR | 2 | [1,1] | 1 | n ≥ θ |
| NOT | 1 | [1] | 0 | n ≤ θ |
| NAND | 2 | [1,1] | 1 | n ≤ θ |
| NOR | 2 | [1,1] | 0 | n ≤ θ |

## Run

```bash
cd 10-logic-gates-perceptron
pip install -r requirements.txt
# interactive:
python logic_gates.py
# demo all truth tables:
python logic_gates.py --demo
```
