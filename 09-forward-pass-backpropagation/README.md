# Forward Pass & Backpropagation (from scratch)

Manual **2-layer neural net** in NumPy: sigmoid activations, forward pass, MSE, and **backpropagation** weight updates.

Based on `forwardpass_and_backpropagation.ipynb` (lab demo data).

## Network

- Input: 2 features  
- Hidden: 2 neurons (weights `V`)  
- Output: 1 neuron (weights `W`)  
- Activation: sigmoid  
- Loss: mean squared error  

## Run

```bash
cd 09-forward-pass-backpropagation
pip install -r requirements.txt
python forward_pass_backprop.py --epochs 50 --lr 0.5
```

Plots MSE vs epoch to `outputs/mse.png`.

The original notebook mainly showed the **forward pass** (weights were not updated, so MSE stayed flat). This script also applies backprop so the curve can decrease.
