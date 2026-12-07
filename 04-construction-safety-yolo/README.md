# Lab 2 — Construction Safety Gear Detection (YOLO)

**Problem:** Detect PPE on construction sites (hardhat, mask, gloves, safety vest, boots, person, and “NO-*” classes) using **YOLOv8**.

**Author:** Nabila Tajrin Bristy (PRN 1262243611), PGD AI&ML, MIT WPU

## Files in this folder

| File | Role |
|------|------|
| `train_yolo.py` | Clean training script (from Lab 2 Colab flow) |
| `data.yaml` | Dataset config template |
| `requirements.txt` | Dependencies |

## Full Colab notebook (not repeated here)

The complete Lab 2 notebook export is kept in a **separate repo** to avoid a second large copy:

→ https://github.com/nabila-tajrin/construction-safety-gears-detection-yolo

A sample result image may also appear at the **deep-learning-network** repo root as  
`construction safety gear detection.png`.

## Dataset

Roboflow-style layout (example from lab):

```text
dataset/
  train/images + labels
  valid/images + labels
  test/images + labels
data.yaml
```

Classes (11): Gloves, Hardhat, Mask, NO-Gloves, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Boot, Safety Vest, …

Update paths in `data.yaml` before training.

## Run

```bash
cd 04-construction-safety-yolo
pip install -r requirements.txt
# edit data.yaml paths, then:
python train_yolo.py
```

Default: YOLOv8n, 5 epochs, imgsz=640, batch=16, Adam (matches lab settings; increase epochs for better mAP).
