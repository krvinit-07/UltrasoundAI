from pathlib import Path
import numpy as np
import torch

from ultrasound_ai.dicom_pipeline import (
    create_synthetic_ultrasound_dicom,
    hash_patient_id,
    load_dicom_tensor,
    split_ultrasound_panels,
)


def test_dicom_write_read_and_monochrome1_inversion(tmp_path: Path) -> None:
    dcm_path = create_synthetic_ultrasound_dicom(
        tmp_path / "scan_01.dcm",
        patient_id="PATIENT-XYZ",
        size=96,
        photometric="MONOCHROME2",
    )
    tensor, meta = load_dicom_tensor(dcm_path, image_size=64)
    assert tensor.shape == (3, 64, 64)
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert meta.modality == "US"
    assert meta.patient_hash == hash_patient_id("PATIENT-XYZ")
    assert meta.pixel_spacing_mm == (0.2, 0.2)

    inv_path = create_synthetic_ultrasound_dicom(
        tmp_path / "scan_inv.dcm",
        patient_id="PATIENT-XYZ",
        size=96,
        photometric="MONOCHROME1",
    )
    inv_tensor, _ = load_dicom_tensor(inv_path, image_size=64)
    assert torch.allclose(tensor + inv_tensor, torch.ones_like(tensor), atol=0.05)


def test_split_ultrasound_panels_detects_2x2_sheet() -> None:
    rng = np.random.default_rng(7)
    sheet = np.full((240, 300), 250.0, dtype=np.float32)
    for y0, y1 in [(12, 110), (130, 228)]:
        for x0, x1 in [(12, 140), (160, 288)]:
            sheet[y0:y1, x0:x1] = rng.uniform(0.0, 120.0, size=(y1 - y0, x1 - x0))
    panels = split_ultrasound_panels(sheet)
    assert len(panels) == 4
    for p in panels:
        assert p.shape[0] >= 90 and p.shape[1] >= 120
