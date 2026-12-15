"""Image preprocessing used for training and for every evaluation in the paper.

Pipeline (identical for DICOM and for 16-bit PNG exports of the raw pixel data):
  1. raw stored pixel values, clipped to 0..4095 (12-bit)
  2. linear scaling to 0..255 (uint8)
  3. polarity normalisation by the mean pixel value: if mean >= 127 the image is inverted,
     so that air/background is dark and bone is bright
  4. resize to 512 x 512 with LANCZOS resampling
The network then receives the 512 x 512 grayscale image replicated to 3 channels and
normalised with ImageNet statistics (see abdxr.model.build_transforms).

Feed original-resolution pixel data: an intermediate downsampling step (e.g. to 1024 px) before this
pipeline changes predictions noticeably (see README, "Use the original-resolution pixel data").
"""
from pathlib import Path
import numpy as np
from PIL import Image

TARGET_SIZE = (512, 512)


def array_to_png512(a: np.ndarray) -> Image.Image:
    """Raw pixel array (any integer dtype, 12-bit range expected) -> 512x512 8-bit PIL image."""
    a = np.asarray(a).astype(np.float32)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] in (3, 4) else a[a.shape[0] // 2]
    a = np.clip(a, 0, 4095)
    u8 = (a / 4095.0 * 255.0).round().astype(np.uint8)
    if u8.mean() >= 127:
        u8 = 255 - u8
    return Image.fromarray(u8, mode="L").resize(TARGET_SIZE, Image.LANCZOS)


def dicom_to_png512(path) -> Image.Image:
    """Read a DICOM file with pydicom and apply the standard preprocessing to its stored pixels."""
    import pydicom
    ds = pydicom.dcmread(str(path))
    return array_to_png512(ds.pixel_array)


def load_image(path) -> Image.Image:
    """Dispatch on file type: DICOM (.dcm or no extension) or a PNG/TIFF export of the raw pixels."""
    p = Path(path)
    if p.suffix.lower() in (".dcm", ".dicom", ""):
        return dicom_to_png512(p)
    return array_to_png512(np.asarray(Image.open(p)))
