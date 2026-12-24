from io import BytesIO
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image

from ultrasound_ai.dicom_pipeline import create_synthetic_ultrasound_dicom
from ultrasound_ai.web_app import app

client = TestClient(app)


def test_ui_index_health_and_benchmarks() -> None:
    assert client.get("/health").json() == {"status": "ok"}

    html = client.get("/")
    assert html.status_code == 200
    assert "Ultrasound" in html.text

    bench = client.get("/api/benchmarks")
    assert bench.status_code == 200
    assert len(bench.json()["colab_t4_benchmarks"]) == 3


def test_sample_dicom_and_file_upload_predict(tmp_path: Path) -> None:
    sample = client.post("/api/sample-predict", data={"arch": "ultrasound_cnn", "run_localization": "false"})
    assert sample.status_code == 200, sample.text
    sdata = sample.json()
    assert sdata["metadata"]["modality"] == "US"
    assert sdata["images"]["preprocessed_scan"].startswith("data:image/png;base64,")
    assert sdata["images"]["gradcam_overlay"].startswith("data:image/png;base64,")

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

    # Upload a PNG image
    buf = BytesIO()
    Image.new("L", (64, 64), color=128).save(buf, format="PNG")
    buf.seek(0)
    res_png = client.post(
        "/api/predict",
        data={"arch": "mobilenet_v3_small", "run_localization": "false"},
        files={"file": ("scan.png", buf, "image/png")},
    )
    assert res_png.status_code == 200

    # Unsupported extension rejected cleanly
    bad = client.post(
        "/api/predict",
        data={"arch": "ultrasound_cnn"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 400
