from pathlib import Path
import torch

from ultrasound_ai.dicom_pipeline import create_synthetic_ultrasound_dicom, hash_patient_id, load_dicom_tensor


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
