import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tempfile
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch

from ultrasound_ai.dicom_pipeline import (
    create_synthetic_ultrasound_dicom,
    load_dicom_tensor,
    preprocess_ultrasound_array,
    split_ultrasound_panels,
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
    version="0.2.0",
    description="Clinical decision-support UI for DICOM preprocessing, CNN classification, Grad-CAM explainability, and physical measurements.",
)


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = (tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _heatmap_rgba_image(heatmap: torch.Tensor, size: tuple[int, int]) -> Image.Image:
    heat_np = heatmap.clamp(0, 1).numpy()
    rgba = plt.get_cmap("inferno")(heat_np)
    # Use intensity-scaled alpha so low-activation background stays transparent when layered over scan
    rgba_u8 = (rgba * 255.0).astype(np.uint8)
    rgba_u8[:, :, 3] = np.clip(heat_np * 230.0, 0, 230).astype(np.uint8)
    return Image.fromarray(rgba_u8, mode="RGBA").resize(size)


def _blend_gradcam(scan_img: Image.Image, heatmap: torch.Tensor) -> Image.Image:
    heat_np = heatmap.clamp(0, 1).numpy()
    rgba = plt.get_cmap("inferno")(heat_np)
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


def _assess_clinical_triage(positive_prob: float, threshold: float) -> dict:
    low_cut = max(0.01, round(threshold * 0.75, 4))
    high_cut = min(0.95, round(threshold + 0.12, 4))
    if positive_prob < low_cut:
        tier = "Low Risk"
        level = "low"
        action = "Routine review; low model suspicion relative to calibrated operating point."
    elif positive_prob < high_cut:
        tier = "Indeterminate / Borderline"
        level = "borderline"
        action = "Near decision boundary — manual clinician review recommended."
    else:
        tier = "High Suspicion"
        level = "high"
        action = "Priority specialist review recommended."
    return {
        "risk_tier": tier,
        "risk_level": level,
        "recommended_action": action,
        "threshold_margin": round(abs(positive_prob - threshold), 4),
    }


def _assess_image_quality(tensor: torch.Tensor) -> dict:
    gray = tensor[0].cpu().numpy()
    contrast_std = float(gray.std())
    if contrast_std < 0.14:
        return {
            "status": "Suboptimal / Low Contrast",
            "is_adequate": False,
            "contrast_std": round(contrast_std, 4),
            "guidance": "Low acoustic contrast detected; consider adjusting probe gain/TGC or re-acquiring view.",
        }
    return {
        "status": "Adequate Contrast",
        "is_adequate": True,
        "contrast_std": round(contrast_std, 4),
        "guidance": "Image contrast within expected dynamic range for inference.",
    }


def _compute_box_measurements(
    box: list[float],
    *,
    orig_rows: int,
    orig_cols: int,
    pixel_spacing_mm: tuple[float, float] | None,
    canvas_size: int = 224,
) -> dict:
    x1, y1, x2, y2 = box
    width_px = max(0.0, (x2 - x1) * (orig_cols / canvas_size))
    height_px = max(0.0, (y2 - y1) * (orig_rows / canvas_size))
    if pixel_spacing_mm is not None:
        row_mm, col_mm = pixel_spacing_mm
        width_mm = round(width_px * col_mm, 2)
        height_mm = round(height_px * row_mm, 2)
        return {
            "width_mm": width_mm,
            "height_mm": height_mm,
            "major_axis_mm": round(max(width_mm, height_mm), 2),
            "area_mm2": round(width_mm * height_mm, 2),
        }
    return {
        "width_px": round(width_px, 1),
        "height_px": round(height_px, 1),
        "width_mm": None,
        "height_mm": None,
        "major_axis_mm": None,
        "area_mm2": None,
    }


def _run_inference(
    *,
    tensor: torch.Tensor,
    metadata: dict,
    orig_rows: int,
    orig_cols: int,
    pixel_spacing_mm: tuple[float, float] | None,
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
    heatmap_rgba = _heatmap_rgba_image(heatmap, scan_img.size)

    triage = _assess_clinical_triage(positive_prob, threshold)
    quality = _assess_image_quality(tensor)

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
            meas = _compute_box_measurements(
                [x1, y1, x2, y2],
                orig_rows=orig_rows,
                orig_cols=orig_cols,
                pixel_spacing_mm=pixel_spacing_mm,
            )
            detections.append({"box": [x1, y1, x2, y2], "score": round(score, 4), "measurements": meas})
            label = (
                f"{meas['major_axis_mm']}mm ({score:.2f})"
                if meas.get("major_axis_mm") is not None
                else f"{score:.2f}"
            )
            draw.rectangle([x1, y1, x2, y2], outline="#14b8a6", width=2)
            draw.text((x1 + 3, max(0, y1 - 12)), label, fill="#14b8a6")
            if len(detections) >= 3:
                break
        localized_data_url = _pil_to_data_url(loc_img)

    prediction_label = "Positive / Finding Detected" if positive_prob >= threshold else "Normal / Negative"
    analyzed_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    meas_line = "Not requested"
    if run_localization:
        if detections and detections[0]["measurements"].get("major_axis_mm") is not None:
            m0 = detections[0]["measurements"]
            meas_line = f"{m0['width_mm']} x {m0['height_mm']} mm (Area {m0['area_mm2']} mm^2)"
        elif detections:
            m0 = detections[0]["measurements"]
            meas_line = f"{m0.get('width_px')} x {m0.get('height_px')} px (PixelSpacing unavailable)"
        else:
            meas_line = "No focal detections >= 0.25 confidence"

    clinical_summary = (
        f"ULTRASOUND AI DECISION SUPPORT REPORT ({analyzed_at})\n"
        f"Source: {metadata['source']} | Modality: {metadata['modality']} | Resolution: {metadata['resolution']}\n"
        f"Patient Hash: {metadata['patient_hash']}\n"
        f"Model: {arch} ({'Trained Checkpoint' if has_checkpoint else 'Base/Untrained Weights'})\n"
        f"Domain Scope: Trained on BreastMNIST (breast ultrasound)\n"
        f"Finding: {prediction_label} | Risk Tier: {triage['risk_tier']}\n"
        f"Positive Probability: {positive_prob * 100:.1f}% (Calibrated Threshold: {threshold:.4f})\n"
        f"Scan Quality: {quality['status']} (Contrast STD: {quality['contrast_std']})\n"
        f"Measurements: {meas_line}\n"
        f"Guidance: {triage['recommended_action']} {quality['guidance']}\n"
        f"Disclaimer: Decision support only — verify clinically before diagnosis."
    )

    return {
        "analyzed_at": analyzed_at,
        "architecture": arch,
        "checkpoint_loaded": has_checkpoint,
        "domain_scope": "Trained on BreastMNIST (cropped breast ultrasound scans)",
        "threshold": threshold,
        "positive_probability": round(positive_prob, 4),
        "prediction": prediction_label,
        "clinical_triage": triage,
        "image_quality": quality,
        "metadata": metadata,
        "clinical_summary": clinical_summary,
        "panel_count": 1,
        "panels": [
            {
                "panel_index": 1,
                "panel_resolution": f"{orig_rows}x{orig_cols}",
                "prediction": prediction_label,
                "positive_probability": round(positive_prob, 4),
                "clinical_triage": triage,
                "image_quality": quality,
                "images": {
                    "preprocessed_scan": _pil_to_data_url(scan_img),
                    "gradcam_overlay": _pil_to_data_url(gradcam_img),
                    "heatmap_rgba": _pil_to_data_url(heatmap_rgba),
                    "localized_scan": localized_data_url,
                },
                "detections": detections,
            }
        ],
        "images": {
            "preprocessed_scan": _pil_to_data_url(scan_img),
            "gradcam_overlay": _pil_to_data_url(gradcam_img),
            "heatmap_rgba": _pil_to_data_url(heatmap_rgba),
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
        orig_rows=meta.rows,
        orig_cols=meta.cols,
        pixel_spacing_mm=meta.pixel_spacing_mm,
        arch=arch,
        run_localization=run_localization,
    )


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    arch: Literal["ultrasound_cnn", "resnet18", "mobilenet_v3_small"] = Form("ultrasound_cnn"),
    run_localization: bool = Form(False),
    auto_split_panels: bool = Form(True),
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
        return _run_inference(
            tensor=tensor,
            metadata=metadata,
            orig_rows=meta.rows,
            orig_cols=meta.cols,
            pixel_spacing_mm=meta.pixel_spacing_mm,
            arch=arch,
            run_localization=run_localization,
        )

    try:
        pil = Image.open(io.BytesIO(raw_bytes)).convert("L")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    arr = np.asarray(pil, dtype=np.float32)
    panel_arrays = split_ultrasound_panels(arr) if auto_split_panels else [arr]
    metadata = {
        "source": filename,
        "patient_hash": "N/A (non-DICOM)",
        "modality": "Image Upload",
        "photometric_interpretation": "MONOCHROME2",
        "resolution": f"{pil.height}x{pil.width}",
        "pixel_spacing_mm": None,
    }

    if len(panel_arrays) <= 1:
        single_arr = panel_arrays[0]
        tensor = preprocess_ultrasound_array(single_arr, image_size=224)
        return _run_inference(
            tensor=tensor,
            metadata=metadata,
            orig_rows=int(single_arr.shape[0]),
            orig_cols=int(single_arr.shape[1]),
            pixel_spacing_mm=None,
            arch=arch,
            run_localization=run_localization,
        )

    panel_results: list[dict] = []
    for idx, p_arr in enumerate(panel_arrays, start=1):
        p_tensor = preprocess_ultrasound_array(p_arr, image_size=224)
        res = _run_inference(
            tensor=p_tensor,
            metadata=metadata,
            orig_rows=int(p_arr.shape[0]),
            orig_cols=int(p_arr.shape[1]),
            pixel_spacing_mm=None,
            arch=arch,
            run_localization=run_localization,
        )
        panel_results.append({
            "panel_index": idx,
            "panel_resolution": f"{p_arr.shape[0]}x{p_arr.shape[1]}",
            "prediction": res["prediction"],
            "positive_probability": res["positive_probability"],
            "clinical_triage": res["clinical_triage"],
            "image_quality": res["image_quality"],
            "images": res["images"],
            "detections": res["detections"],
        })

    # Choose highest-risk panel as the study summary head
    primary = max(panel_results, key=lambda p: p["positive_probability"])
    analyzed_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    frame_lines = "\n".join(
        f"  - Panel {p['panel_index']} ({p['panel_resolution']}): {p['clinical_triage']['risk_tier']} "
        f"({p['positive_probability'] * 100:.1f}%, {p['image_quality']['status']})"
        for p in panel_results
    )
    multi_summary = (
        f"ULTRASOUND AI MULTI-PANEL REPORT ({analyzed_at})\n"
        f"Source: {metadata['source']} | Sheet Resolution: {metadata['resolution']} | Panels Detected: {len(panel_results)}\n"
        f"Model: {arch} | Highest-Risk Panel: Panel {primary['panel_index']} ({primary['clinical_triage']['risk_tier']})\n"
        f"Per-Panel Findings:\n{frame_lines}\n"
        f"Disclaimer: Decision support only — verify clinically before diagnosis."
    )

    return {
        "analyzed_at": analyzed_at,
        "architecture": arch,
        "checkpoint_loaded": _load_classifier_with_checkpoint(arch)[1],
        "domain_scope": "Trained on BreastMNIST (cropped breast ultrasound scans)",
        "threshold": _load_classifier_with_checkpoint(arch)[2],
        "positive_probability": primary["positive_probability"],
        "prediction": primary["prediction"],
        "clinical_triage": primary["clinical_triage"],
        "image_quality": primary["image_quality"],
        "metadata": metadata,
        "clinical_summary": multi_summary,
        "panel_count": len(panel_results),
        "panels": panel_results,
        "images": primary["images"],
        "detections": primary["detections"],
    }
