import base64
import io
import json
from pathlib import Path
import tempfile
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image, ImageDraw
import torch

from ultrasound_ai.dicom_pipeline import (
    create_synthetic_ultrasound_dicom,
    load_dicom_tensor,
    preprocess_ultrasound_array,
)
from ultrasound_ai.gradcam import GradCAM
from ultrasound_ai.models import build_classifier, build_detector

STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_DIR = Path("./results")

DEFAULT_GPU_BENCHMARKS = [
    {
        "architecture": "resnet18",
        "device": "T4 GPU (Colab)",
        "selected_threshold": 0.5575,
        "roc_auc": 0.8889,
        "pr_auc": 0.9590,
        "sensitivity": 0.8860,
        "specificity": 0.7143,
        "f1": 0.8899,
    },
    {
        "architecture": "mobilenet_v3_small",
        "device": "T4 GPU (Colab)",
        "selected_threshold": 0.0500,
        "roc_auc": 0.8832,
        "pr_auc": 0.9536,
        "sensitivity": 0.7807,
        "specificity": 0.7857,
        "f1": 0.8396,
    },
    {
        "architecture": "ultrasound_cnn",
        "device": "T4 GPU (Colab)",
        "selected_threshold": 0.0910,
        "roc_auc": 0.7625,
        "pr_auc": 0.8922,
        "sensitivity": 0.5263,
        "specificity": 0.7619,
        "f1": 0.6522,
    },
]

app = FastAPI(
    title="UltrasoundAI Clinical Studio",
    version="0.1.0",
    description="Interactive UI for DICOM preprocessing, CNN classification, Grad-CAM explainability, and localization.",
)


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = (tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _blend_gradcam(scan_img: Image.Image, heatmap: torch.Tensor) -> Image.Image:
    heat_np = heatmap.clamp(0, 1).numpy()
    rgba = cm.get_cmap("inferno")(heat_np)
    heat_rgb = Image.fromarray((rgba[:, :, :3] * 255.0).astype(np.uint8)).resize(scan_img.size)
    return Image.blend(scan_img.convert("RGB"), heat_rgb, alpha=0.45)


def _target_layer_for(arch: str, model: torch.nn.Module) -> torch.nn.Module:
    if arch == "ultrasound_cnn":
        return model.features[-2]  # type: ignore[index]
    if arch == "resnet18":
        return model.layer4[-1]  # type: ignore[index]
    if arch == "mobilenet_v3_small":
        return model.features[-1]  # type: ignore[index]
    raise ValueError(f"Unsupported architecture: {arch}")


def _load_classifier_with_checkpoint(arch: str) -> tuple[torch.nn.Module, bool, float]:
    ckpt_path = RESULTS_DIR / f"{arch}_best.pt"
    report_path = RESULTS_DIR / f"{arch}_report.json"

    model = build_classifier(arch, num_classes=2, pretrained=False)
    has_checkpoint = ckpt_path.exists()
    if has_checkpoint:
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))

    threshold = 0.5
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            threshold = float(report.get("selected_threshold", 0.5))
        except Exception:
            threshold = 0.5
    else:
        for item in DEFAULT_GPU_BENCHMARKS:
            if item["architecture"] == arch:
                threshold = float(item["selected_threshold"])
                break

    model.eval()
    return model, has_checkpoint, threshold


def _run_inference(
    *,
    tensor: torch.Tensor,
    metadata: dict,
    arch: str,
    run_localization: bool,
) -> dict:
    model, has_checkpoint, threshold = _load_classifier_with_checkpoint(arch)
    batch = tensor.unsqueeze(0)

    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)[0]
        positive_prob = float(probs[1].item())

    cam = GradCAM(model, _target_layer_for(arch, model))
    try:
        heatmap = cam.generate(batch, target_class=1)
    finally:
        cam.close()

    scan_img = _tensor_to_pil(tensor)
    gradcam_img = _blend_gradcam(scan_img, heatmap)

    detections: list[dict] = []
    localized_data_url: str | None = None
    if run_localization:
        detector = build_detector(num_classes=2, pretrained_backbone=False)
        detector.eval()
        with torch.no_grad():
            det_out = detector([tensor])[0]
        loc_img = scan_img.copy()
        draw = ImageDraw.Draw(loc_img)
        for box, score in zip(det_out["boxes"].tolist(), det_out["scores"].tolist()):
            if score < 0.25:
                continue
            x1, y1, x2, y2 = [round(v, 1) for v in box]
            detections.append({"box": [x1, y1, x2, y2], "score": round(score, 4)})
            draw.rectangle([x1, y1, x2, y2], outline="#14b8a6", width=2)
            draw.text((x1 + 3, max(0, y1 - 12)), f"{score:.2f}", fill="#14b8a6")
            if len(detections) >= 3:
                break
        localized_data_url = _pil_to_data_url(loc_img)

    prediction_label = "Positive / Finding Detected" if positive_prob >= threshold else "Normal / Negative"
    return {
        "architecture": arch,
        "checkpoint_loaded": has_checkpoint,
        "threshold": threshold,
        "positive_probability": round(positive_prob, 4),
        "prediction": prediction_label,
        "metadata": metadata,
        "images": {
            "preprocessed_scan": _pil_to_data_url(scan_img),
            "gradcam_overlay": _pil_to_data_url(gradcam_img),
            "localized_scan": localized_data_url,
        },
        "detections": detections,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/benchmarks")
def get_benchmarks() -> dict:
    local_reports: list[dict] = []
    if RESULTS_DIR.exists():
        for rfile in sorted(RESULTS_DIR.glob("*_report.json")):
            try:
                local_reports.append(json.loads(rfile.read_text(encoding="utf-8")))
            except Exception:
                continue
    return {
        "colab_t4_benchmarks": DEFAULT_GPU_BENCHMARKS,
        "local_reports": local_reports,
    }


@app.post("/api/sample-predict")
def sample_predict(
    arch: Literal["ultrasound_cnn", "resnet18", "mobilenet_v3_small"] = Form("ultrasound_cnn"),
    run_localization: bool = Form(False),
) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        dcm_path = create_synthetic_ultrasound_dicom(
            Path(tmpdir) / "sample_ultrasound.dcm",
            patient_id="DEMO-PATIENT-01",
            size=224,
            seed=42,
        )
        tensor, meta = load_dicom_tensor(dcm_path, image_size=224)

    return _run_inference(
        tensor=tensor,
        metadata={
            "source": "Synthetic Ultrasound DICOM Phantom",
            "patient_hash": meta.patient_hash,
            "modality": meta.modality,
            "photometric_interpretation": meta.photometric_interpretation,
            "resolution": f"{meta.rows}x{meta.cols}",
            "pixel_spacing_mm": list(meta.pixel_spacing_mm) if meta.pixel_spacing_mm else None,
        },
        arch=arch,
        run_localization=run_localization,
    )


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    arch: Literal["ultrasound_cnn", "resnet18", "mobilenet_v3_small"] = Form("ultrasound_cnn"),
    run_localization: bool = Form(False),
) -> dict:
    filename = file.filename or "scan.png"
    lower = filename.lower()
    if not lower.endswith((".dcm", ".png", ".jpg", ".jpeg", ".bmp")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a .dcm (DICOM), .png, or .jpg ultrasound image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if lower.endswith(".dcm"):
        with tempfile.TemporaryDirectory() as tmpdir:
            dcm_path = Path(tmpdir) / "upload.dcm"
            dcm_path.write_bytes(raw_bytes)
            try:
                tensor, meta = load_dicom_tensor(dcm_path, image_size=224)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid DICOM file: {exc}") from exc
        metadata = {
            "source": filename,
            "patient_hash": meta.patient_hash,
            "modality": meta.modality,
            "photometric_interpretation": meta.photometric_interpretation,
            "resolution": f"{meta.rows}x{meta.cols}",
            "pixel_spacing_mm": list(meta.pixel_spacing_mm) if meta.pixel_spacing_mm else None,
        }
    else:
        try:
            pil = Image.open(io.BytesIO(raw_bytes)).convert("L")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
        arr = np.asarray(pil, dtype=np.float32)
        tensor = preprocess_ultrasound_array(arr, image_size=224)
        metadata = {
            "source": filename,
            "patient_hash": "N/A (non-DICOM)",
            "modality": "Image Upload",
            "photometric_interpretation": "MONOCHROME2",
            "resolution": f"{pil.height}x{pil.width}",
            "pixel_spacing_mm": None,
        }

    return _run_inference(
        tensor=tensor,
        metadata=metadata,
        arch=arch,
        run_localization=run_localization,
    )
