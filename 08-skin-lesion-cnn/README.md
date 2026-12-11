# Skin Lesion Classification — Benign vs Malignant (CNN)

Binary CNN classifier for skin lesion images (**benign** vs **malignant**).

From the Colab notebook `DLNLCA2.ipynb` (Google Drive paths removed).

## Data layout

```text
data/
  train/
    benign/
    malignant/
  test/
    benign/
    malignant/
```

Images should be the same size within the set (or they will be resized to `--img_size`).

## Run

```bash
cd 08-skin-lesion-cnn
pip install -r requirements.txt
python skin_lesion_cnn.py --data_dir data --epochs 10
```

## Model (from lab)

- Conv 32 → MaxPool → Conv 64 → MaxPool → Flatten → Dense 128 → Dropout 0.5 → Dense 1 (sigmoid)  
- Augmentation: rotation, zoom, horizontal flip  
- Loss: binary cross-entropy · Optimizer: Adam  
