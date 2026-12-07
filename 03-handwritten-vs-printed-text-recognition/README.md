# Lab 1 — Handwritten vs Printed Text Recognition

**Problem:** Classify text in images as **handwritten** or **printed**.

**Approach:** Load image folders → optional HOG features → scale → linear SVM → metrics.

**Author:** Nabila Tajrin Bristy (PRN 1262243611), PGD AI&ML, MIT WPU

## Files

| File | Role |
|------|------|
| `handwritten_vs_printed_words_classification.py` | Runnable lab script |
| `requirements.txt` | Dependencies |

The original Colab notebook (Drive paths) is also available at the **repo root** as  
`handwritten_vs_printed_words_classification.ipynb` — not duplicated inside this folder.

## Data layout

Place images under:

```text
data/
  train/handwritten/
  train/printed/
  test/handwritten/
  test/printed/
```

(The bulk dataset was omitted from the lab PDF due to Drive space limits.)

## Run

```bash
cd 03-handwritten-vs-printed-text-recognition
pip install -r requirements.txt
python handwritten_vs_printed_words_classification.py
```
