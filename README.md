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
