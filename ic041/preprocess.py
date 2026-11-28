"""Image preprocessing identical to the released front-only path (Drive-JEPA ``DriveJEPAFeatureDIBuilder`` with
front_only=True), applied to F0 and, unchanged, to the new side views L0 / R0."""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CROP_ROWS = 28
OUT_W, OUT_H = 512, 256


def decode_rgb(jpeg_bytes: bytes) -> np.ndarray:
    """Full-size RGB uint8 decode (same as ``np.array(Image.open(path))`` used by NAVSIM)."""
    return np.array(Image.open(io.BytesIO(jpeg_bytes)))


def crop_resize(image_rgb: np.ndarray) -> np.ndarray:
    """``image[28:-28]`` then ``cv2.resize(.., (512, 256))`` with the default interpolation (bilinear); uint8 HxWx3."""
    return cv2.resize(image_rgb[CROP_ROWS:-CROP_ROWS], (OUT_W, OUT_H))


def to_model_input(prev_u8: np.ndarray, cur_u8: np.ndarray) -> np.ndarray:
    """Stack (previous, current) 256x512x3 uint8 frames as float32 [3, 2, 256, 512] in [0, 1] (the encoder-side
    ImageNet normalisation is applied by the model code)."""
    t = np.stack([prev_u8, cur_u8], axis=0).astype(np.float32) / 255.0  # 2 H W C
    return np.ascontiguousarray(t.transpose(3, 0, 1, 2))
