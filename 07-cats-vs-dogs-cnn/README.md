# Cats vs Dogs — CNN Image Classification

Train a small **CNN** to classify images as **cat** or **dog** (TensorFlow / Keras).

From the Colab notebook `cats_dogs.ipynb` (Drive path cleaned for local use).

## Data layout

```text
data/
  cat/
    *.jpg
  dog/
    *.jpg
```

Point `--data_dir` at the folder that contains the two class subfolders.

## Run

```bash
cd 07-cats-vs-dogs-cnn
pip install -r requirements.txt
python cats_dogs_cnn.py --data_dir data --epochs 10
# optional single-image prediction:
python cats_dogs_cnn.py --data_dir data --predict path/to/image.jpg
```

## Model (from lab)

- Input: 180×180 RGB  
- Conv 32 → Pool → Conv 64 → Pool → Conv 128 → Pool → Conv 128 → Flatten → Dense 512 → Dense 2  
- Loss: sparse categorical cross-entropy (from logits)  
- Optimizer: Adam  
