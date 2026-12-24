from io import BytesIO
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from ultrasound_ai.dicom_pipeline import create_synthetic_ultrasound_dicom
from ultrasound_ai.web_app import _compute_box_measurements, app

client = TestClient(app)


def test_ui_index_health_and_benchmarks() -> None:
    assert client.get("/health").json() == {"status": "ok"}

    html = client.get("/")
    assert html.status_code == 200
    assert "Clinical Decision Support" in html.text

    bench = client.get("/api/benchmarks")
    assert bench.status_code == 200
    assert len(bench.json()["colab_t4_benchmarks"]) == 3


def test_sample_dicom_and_file_upload_predict(tmp_path: Path) -> None:
    sample = client.post("/api/sample-predict", data={"arch": "ultrasound_cnn", "run_localization": "false"})
    assert sample.status_code == 200, sample.text
    sdata = sample.json()
    assert sdata["metadata"]["modality"] == "US"
    assert sdata["clinical_triage"]["risk_tier"] in {
        "Low Risk",
        "Indeterminate / Borderline",
        "High Suspicion",
    }
    assert "contrast_std" in sdata["image_quality"]
    assert "Decision support only" in sdata["clinical_summary"]
    assert sdata["images"]["preprocessed_scan"].startswith("data:image/png;base64,")
    assert sdata["images"]["heatmap_rgba"].startswith("data:image/png;base64,")

    # Upload a real .dcm file
    dcm_path = create_synthetic_ultrasound_dicom(tmp_path / "scan.dcm", patient_id="UI-TEST", size=96)
    with dcm_path.open("rb") as f:
        res_dcm = client.post(
            "/api/predict",
            data={"arch": "resnet18", "run_localization": "true"},
            files={"file": ("scan.dcm", f, "application/dicom")},
        )
    assert res_dcm.status_code == 200, res_dcm.text
    assert res_dcm.json()["images"]["localized_scan"].startswith("data:image/png;base64,")

    # Upload a low-contrast PNG image -> triggers quality warning
    buf = BytesIO()
    Image.new("L", (64, 64), color=128).save(buf, format="PNG")
    buf.seek(0)
    res_png = client.post(
        "/api/predict",
        data={"arch": "mobilenet_v3_small", "run_localization": "false"},
        files={"file": ("scan.png", buf, "image/png")},
    )
    assert res_png.status_code == 200
    assert res_png.json()["image_quality"]["is_adequate"] is False

    # Unsupported extension rejected cleanly
    bad = client.post(
        "/api/predict",
        data={"arch": "ultrasound_cnn"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 400


def test_physical_mm_measurements_from_dicom_spacing() -> None:
    # 50x40 box on 224x224 canvas scaled from 448x448 scan with 0.25mm spacing => 100x80 px => 25x20 mm
    meas = _compute_box_measurements(
        [10.0, 20.0, 60.0, 60.0],
        orig_rows=448,
        orig_cols=448,
        pixel_spacing_mm=(0.25, 0.25),
        canvas_size=224,
    )
    assert meas["width_mm"] == 25.0
    assert meas["height_mm"] == 20.0
    assert meas["major_axis_mm"] == 25.0
    assert meas["area_mm2"] == 500.0


def test_multipanel_2x2_sheet_upload_splits_4_panels() -> None:
    rng = np.random.default_rng(11)
    sheet = np.full((240, 300), 250, dtype=np.uint8)
    for y0, y1 in [(12, 110), (130, 228)]:
        for x0, x1 in [(12, 140), (160, 288)]:
            sheet[y0:y1, x0:x1] = rng.integers(0, 130, size=(y1 - y0, x1 - x0), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(sheet, mode="L").save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/predict",
        data={"arch": "ultrasound_cnn", "run_localization": "false", "auto_split_panels": "true"},
        files={"file": ("quad_sheet.png", buf, "image/png")},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["panel_count"] == 4
    assert len(data["panels"]) == 4
    assert "Panels Detected: 4" in data["clinical_summary"]
