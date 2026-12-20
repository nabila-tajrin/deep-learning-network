# MNIST Digit Classification — Dense Neural Network

From notebook `1mnistusingNN.ipynb`.

Fully connected network on Keras MNIST (28×28 grayscale digits → 10 classes).

## Pipeline

1. Load `mnist` train/validation splits
2. Flatten images to 784 features and normalize to \([0, 1]\)
3. One-hot encode labels (`to_categorical`)
4. Model:
   - Dense(512, ReLU) → Dense(512, ReLU) → Dense(10, softmax)
5. Loss: `categorical_crossentropy` · metric: accuracy
6. Train for a few epochs; report validation accuracy

## Run

```bash
cd 11-mnist-dense-nn
pip install -r requirements.txt
python mnist_dense_nn.py --epochs 5
```

First run downloads MNIST via Keras (~11 MB).
