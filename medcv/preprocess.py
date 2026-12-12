"""Image preprocessing for optical (dermoscopy) and radiologic (chest X-ray) images.

Dermoscopy
  * shades_of_gray: colour constancy (Finlayson & Trezzi, 2004). Each channel is divided
    by its Minkowski p-norm mean, which removes the colour cast of the camera and light
    source. Different clinics use different dermatoscopes, so this is a candidate fix for
    acquisition shift between sites.
  * remove_hair: DullRazor-style hair removal (black-hat morphology + inpainting).

Chest X-ray
  * clahe: contrast-limited adaptive histogram equalisation.

All functions take and return uint8 RGB arrays (H, W, 3) unless stated.
"""
from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def shades_of_gray(img: np.ndarray, p: int = 6) -> np.ndarray:
    x = img.astype(np.float32)
    norm = np.power(np.mean(np.power(x, p), axis=(0, 1)), 1.0 / p)   # per-channel p-norm
    gain = np.sqrt((norm ** 2).sum()) / (norm * np.sqrt(3.0) + 1e-6)
    return np.clip(x * gain, 0, 255).astype(np.uint8)


def remove_hair(img: np.ndarray, kernel: int = 17, thresh: int = 10) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel, kernel))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    _, mask = cv2.threshold(blackhat, thresh, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(img, mask, 1, cv2.INPAINT_TELEA)


def center_resize(img: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = img[y0:y0 + s, x0:x0 + s]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def clahe(gray: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    """gray: uint8 (H, W). Returns uint8 (H, W)."""
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    return c.apply(gray)


DERM_VARIANTS = {
    "raw": lambda im: im,
    "colour_constancy": shades_of_gray,
    "hair_removal+colour_constancy": lambda im: shades_of_gray(remove_hair(im)),
}


def to_tensor_batch(imgs: list[np.ndarray]) -> np.ndarray:
    """uint8 RGB list -> float32 NCHW normalised with ImageNet statistics."""
    x = np.stack(imgs).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(0, 3, 1, 2).copy()
