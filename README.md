# UltrasoundAI — Clinical Ultrasound Classification, Localization & DICOM Pipeline

End-to-end PyTorch medical imaging project tailored for point-of-care ultrasound workflows:

- **DICOM Preprocessing (`dicom_pipeline.py`):** `pydicom` ingestion, `RescaleSlope`/`RescaleIntercept`, `MONOCHROME1` inversion, percentile windowing for ultrasound speckle normalization, and SHA-256 patient anonymization for leak-free patient-level splits.
- **CNN Classification & Benchmarking (`models.py`, `train_classifier.py`):** Benchmarks `UltrasoundCNN` vs `ResNet-18` vs `MobileNetV3-Small` on the official **MedMNIST `BreastMNIST`** ultrasound dataset.
- **Anatomical Structure Localization (`models.py`, `train_detector.py`):** `Faster R-CNN` (`fasterrcnn_mobilenet_v3_large_320_fpn`) with IoU & AP@0.5 evaluation.
- **Clinical Evaluation Pipeline (`evaluation.py`, `gradcam.py`):** Sensitivity, specificity, ROC-AUC, PR-AUC, 95% bootstrap confidence intervals, contrast-based subgroup analysis, ROC curves, and Grad-CAM visual explainability.
- **GPU Training (`notebooks/train_gpu.ipynb`):** 1-click Google Colab / Kaggle notebook for full-resolution (`224x224`) GPU training.

## Local Quickstart (CPU)

```powershell
.\.venv\Scripts\python.exe -m pytest -v
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m ultrasound_ai.train_classifier --arch ultrasound_cnn --epochs 5 --image-size 64
```

## Interactive Clinical Web UI

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m uvicorn ultrasound_ai.web_app:app --reload
```

Open `http://127.0.0.1:8000` to upload `.dcm` / `.png` / `.jpg` ultrasound scans (or click **Try Sample DICOM Phantom**), inspect Grad-CAM saliency heatmaps, view anonymized DICOM metadata, and run Faster R-CNN localization.

## BreastMNIST Benchmark (`224x224`, Colab T4 GPU, 15 Epochs, Val Youden Threshold)

| Architecture | Threshold | ROC-AUC (95% CI) | PR-AUC | Sensitivity | Specificity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `resnet18` (pretrained) | `0.6432` | **0.9288** (`0.8820–0.9686`) | **0.9722** | **0.8772** | **0.8095** |
| `mobilenet_v3_small` (pretrained) | `0.9195` | 0.8561 (`0.7893–0.9077`) | 0.9450 | 0.9123 | 0.5000 |
| `ultrasound_cnn` (from scratch) | `0.3689` | 0.7809 (`0.6985–0.8587`) | 0.8853 | 0.7193 | 0.7619 |

*Subgroup breakdown (`resnet18`): `high_contrast` ROC-AUC `0.9282` (Sens `0.8519`, Spec `0.8750`) vs. `low_contrast` ROC-AUC `0.9250` (Sens `0.9000`, Spec `0.7222`).*

