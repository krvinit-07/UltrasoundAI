# UltrasoundAI — Clinical Ultrasound Classification, Localization & DICOM Studio

End-to-end PyTorch medical imaging system for point-of-care ultrasound workflows featuring DICOM preprocessing, multi-architecture CNN benchmarking (`ResNet-18`, `MobileNetV3-Small`, `UltrasoundCNN`), Faster R-CNN anatomical localization, calibrated operating thresholds, Grad-CAM visual explainability, and an interactive clinical web studio.

## Interface & Output Demo

### 1. Single-Scan DICOM Triage, Grad-CAM, Localization & Structured Clinical Report
![UltrasoundAI Clinical Studio — Single Scan](docs/screenshots/studio_single.png)

*Shown above: Synthetic DICOM phantom (`224x224`, `0.2 x 0.2 mm` pixel spacing, SHA-256 anonymized patient hash) displaying calibrated triage tier (`High Suspicion`, `91.5%` vs. threshold `0.0786`), primary lesion measurement (`12.56 x 6.44 mm`), raw windowed scan, interactive Grad-CAM overlay, Faster R-CNN bounding boxes, copyable structured clinical summary, and Colab T4 GPU benchmark table.*

### 2. Multi-Panel Ultrasound Printout Auto-Split (`2x2` Printout Mode)
![UltrasoundAI Clinical Studio — Multi-Panel Auto-Split](docs/screenshots/studio_multipanel.png)

*Shown above: Automatic 4-panel sheet detection and crop splitting (`4 Panels Detected`) with per-panel probability scores, triage badges, localization bounding boxes, pixel measurements, and per-panel clinical findings summary.*

## Key Engineering Highlights

- **DICOM Preprocessing (`dicom_pipeline.py`):** `pydicom` ingestion, `RescaleSlope`/`RescaleIntercept`, `MONOCHROME1` inversion, percentile windowing for ultrasound speckle normalization, pixel spacing extraction (`mm` measurements), and SHA-256 patient anonymization.
- **CNN Classification & Benchmarking (`models.py`, `train_classifier.py`):** Benchmarks `UltrasoundCNN`, `ResNet-18`, and `MobileNetV3-Small` on the official **MedMNIST `BreastMNIST`** dataset with class-balanced training and validation Youden-threshold calibration.
- **Anatomical Structure Localization (`models.py`, `train_detector.py`):** `Faster R-CNN` (`fasterrcnn_mobilenet_v3_large_320_fpn`) with IoU & AP@0.5 evaluation and per-box score filtering.
- **Clinical Evaluation & Explainability (`evaluation.py`, `gradcam.py`):** Sensitivity, specificity, ROC-AUC, PR-AUC, 95% bootstrap confidence intervals, contrast-based subgroup analysis, and real-time Grad-CAM saliency maps.
- **Colab GPU Training (`notebooks/train_gpu.ipynb`):** Full-resolution (`224x224`) T4 GPU training and evaluation workflow.

## BreastMNIST Benchmark (`224x224`, Colab T4 GPU, 15 Epochs, Val Youden Threshold)

| Architecture | Threshold | ROC-AUC (95% CI) | PR-AUC | Sensitivity | Specificity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `resnet18` (pretrained) | `0.6432` | **0.9288** (`0.8820–0.9686`) | **0.9722** | **0.8772** | **0.8095** |
| `mobilenet_v3_small` (pretrained) | `0.9195` | 0.8561 (`0.7893–0.9077`) | 0.9450 | 0.9123 | 0.5000 |
| `ultrasound_cnn` (from scratch) | `0.3689` | 0.7809 (`0.6985–0.8587`) | 0.8853 | 0.7193 | 0.7619 |

*Subgroup breakdown (`resnet18`): `high_contrast` ROC-AUC `0.9282` (Sens `0.8519`, Spec `0.8750`) vs. `low_contrast` ROC-AUC `0.9250` (Sens `0.9000`, Spec `0.7222`).*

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

Open `http://127.0.0.1:8000` to upload `.dcm` / `.png` / `.jpg` ultrasound scans (or click **Try Sample DICOM Phantom**), inspect Grad-CAM saliency heatmaps, split multi-panel sheets, view anonymized DICOM metadata, and run Faster R-CNN localization.

## Web & Health API Endpoints

- `GET /health` — Service health & checkpoint readiness status
- `GET /` — UltrasoundAI Clinical Studio HTML dashboard
- `GET /api/benchmarks` — Served `BreastMNIST` T4 GPU benchmark table JSON
- `POST /api/sample-predict` — Run inference + Grad-CAM + optional localization on a synthetic DICOM phantom
- `POST /api/predict` — Upload `.dcm` / `.png` / `.jpg` scan for single-image or auto-split multi-panel inference
