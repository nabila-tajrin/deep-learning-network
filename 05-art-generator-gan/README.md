# Lab 3 — Art Generator using GAN

**Problem:** Train a DCGAN-style model to generate portrait-style artwork from random noise.

**Author:** Nabila Tajrin Bristy (PRN 1262243611), PGD AI&ML, MIT WPU

## Files

| File | Role |
|------|------|
| `art_generator_gan.py` | Data load, generator, discriminator, custom GAN train step |
| `requirements.txt` | Dependencies |

## Data

Put portrait images in a folder (lab used ~305 images, 64×64 after resize):

```text
data/portraits/
  *.jpg / *.png
```

Or pass `--data_dir /path/to/images`.

## Run

```bash
cd 05-art-generator-gan
pip install -r requirements.txt
python art_generator_gan.py --data_dir data/portraits --epochs 20 --batch_size 64
```

Generated samples are written under `outputs/`.

## Model (from lab)

- **Generator:** Dense → reshape 4×4×256 → upsample + Conv2D blocks → 64×64×3 (`tanh`)
- **Discriminator:** strided Conv2D + LeakyReLU + Dropout → sigmoid real/fake
- **Loss:** binary cross-entropy; Adam for G and D
