from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
import torch


@dataclass(frozen=True)
class DicomMetadata:
    patient_hash: str
    modality: str
    photometric_interpretation: str
    rows: int
    cols: int
    pixel_spacing_mm: tuple[float, float] | None


def hash_patient_id(patient_id: str) -> str:
    """Anonymize PatientID via SHA-256 prefix for leak-free patient-level splits."""
    return hashlib.sha256(patient_id.encode("utf-8")).hexdigest()[:16]


def preprocess_ultrasound_array(
    pixels: np.ndarray,
    *,
    photometric: str = "MONOCHROME2",
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
    image_size: int = 224,
) -> torch.Tensor:
    """
    Normalize raw ultrasound pixel arrays into a 3-channel float tensor in [0, 1].

    Handles rescale slope/intercept, MONOCHROME1 inversion, percentile clipping
    for speckle outlier suppression, and bilinear resizing.
    """
    arr = pixels.astype(np.float32) * float(rescale_slope) + float(rescale_intercept)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)

    if photometric.upper() == "MONOCHROME1":
        arr = arr.max() - arr

    lo, hi = np.percentile(arr, [low_pct, high_pct])
    if hi <= lo:
        hi = float(arr.max())
        lo = float(arr.min())
    if hi > lo:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)

    img = Image.fromarray((arr * 255.0).astype(np.uint8), mode="L").resize(
        (image_size, image_size),
        resample=Image.Resampling.BILINEAR,
    )
    tensor = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    return tensor.unsqueeze(0).repeat(3, 1, 1)


def _contiguous_content_spans(is_content: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(is_content):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if idx - start >= min_len:
                spans.append((start, idx))
            start = None
    if start is not None and len(is_content) - start >= min_len:
        spans.append((start, len(is_content)))
    return spans


def split_ultrasound_panels(pixels: np.ndarray) -> list[np.ndarray]:
    """
    Detect and crop individual ultrasound panels from multi-panel printouts (e.g. 2x2 sheets)
    separated by bright white margins/gutters. Returns [pixels] for single-panel scans.
    """
    arr = pixels.astype(np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)

    h, w = arr.shape
    if h < 64 or w < 64:
        return [arr]

    # A gutter row/column has almost all pixels bright (>= 200); content has dark ultrasound regions (< 180)
    row_dark_frac = (arr < 180.0).mean(axis=1)
    col_dark_frac = (arr < 180.0).mean(axis=0)

    row_spans = _contiguous_content_spans(row_dark_frac >= 0.15, min_len=max(24, int(h * 0.15)))
    col_spans = _contiguous_content_spans(col_dark_frac >= 0.15, min_len=max(24, int(w * 0.15)))

    if not row_spans or not col_spans:
        return [arr]

    panels: list[np.ndarray] = []
    for y0, y1 in row_spans:
        for x0, x1 in col_spans:
            crop = arr[y0:y1, x0:x1]
            if crop.std() > 10.0 and (crop < 180.0).mean() >= 0.15:
                panels.append(crop)

    if len(panels) >= 2:
        return panels
    if len(panels) == 1:
        return panels
    return [arr]


def load_dicom_tensor(
    dicom_path: str | Path,
    *,
    image_size: int = 224,
) -> tuple[torch.Tensor, DicomMetadata]:
    """Load a DICOM file, anonymize metadata, and return a normalized (3, H, W) tensor."""
    ds = pydicom.dcmread(str(dicom_path))
    pixels = ds.pixel_array

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    patient_id = str(getattr(ds, "PatientID", Path(dicom_path).stem))
    modality = str(getattr(ds, "Modality", "US"))
    spacing_raw = getattr(ds, "PixelSpacing", None)
    spacing = (float(spacing_raw[0]), float(spacing_raw[1])) if spacing_raw and len(spacing_raw) >= 2 else None

    tensor = preprocess_ultrasound_array(
        pixels,
        photometric=photometric,
        rescale_slope=slope,
        rescale_intercept=intercept,
        image_size=image_size,
    )
    meta = DicomMetadata(
        patient_hash=hash_patient_id(patient_id),
        modality=modality,
        photometric_interpretation=photometric,
        rows=int(getattr(ds, "Rows", pixels.shape[0])),
        cols=int(getattr(ds, "Columns", pixels.shape[1])),
        pixel_spacing_mm=spacing,
    )
    return tensor, meta


def create_synthetic_ultrasound_dicom(
    output_path: str | Path,
    *,
    patient_id: str = "PAT-001",
    size: int = 128,
    photometric: str = "MONOCHROME2",
    seed: int = 42,
) -> Path:
    """Generate a synthetic ultrasound-like DICOM phantom for offline testing."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    speckle = rng.gamma(shape=3.0, scale=18.0, size=(size, size)).astype(np.float32)
    lesion = np.exp(-(((xx - size * 0.55) ** 2 + (yy - size * 0.45) ** 2) / (2 * (size * 0.1) ** 2)))
    img = np.clip(speckle * (1.0 - 0.65 * lesion), 0, 255).astype(np.uint16)

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(output_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientID = patient_id
    ds.Modality = "US"
    ds.PhotometricInterpretation = photometric
    ds.SamplesPerPixel = 1
    ds.Rows = size
    ds.Columns = size
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelSpacing = [0.2, 0.2]
    ds.PixelData = img.tobytes()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(out), enforce_file_format=True)
    return out
