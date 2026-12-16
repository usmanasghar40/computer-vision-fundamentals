"""
Segmentation basics: thresholding, contours, watershed, GrabCut.
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import List, Tuple


def threshold_binary(
    image: np.ndarray,
    thresh: float = 127,
    max_val: float = 255,
) -> np.ndarray:
    """Binary threshold. Returns uint8 mask."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(image, thresh, max_val, cv2.THRESH_BINARY)
    return mask


def threshold_otsu(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """Otsu's method (automatic threshold). Returns (mask, optimal_threshold)."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask, float(thresh)


def adaptive_threshold(
    image: np.ndarray,
    block_size: int = 11,
    C: float = 2,
) -> np.ndarray:
    """Adaptive (local) threshold. Good for uneven lighting."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, C
    )


def find_contours(
    binary_image: np.ndarray,
    mode: int = cv2.RETR_EXTERNAL,
    method: int = cv2.CHAIN_APPROX_SIMPLE,
) -> List[np.ndarray]:
    """Find contours from binary image. Returns list of contours (each Nx1x2)."""
    contours, _ = cv2.findContours(
        binary_image.astype(np.uint8), mode, method
    )
    return contours


def watershed_segment(
    image: np.ndarray,
    markers: np.ndarray | None = None,
    num_markers: int = 3,
) -> np.ndarray:
    """
    Watershed segmentation. If markers is None, uses distance transform peaks
    on a simple foreground mask (for practice). Otherwise pass integer marker image
    (0 = unknown, 1..N = region ids).
    Returns label image (int32).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    if markers is None:
        # Simple practice: threshold, then distance transform + peaks as seeds
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(binary, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
    markers = np.int32(markers)
    labels = cv2.watershed(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image, markers.copy())
    return labels


def grabcut_segment(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int] | None = None,
    mask: np.ndarray | None = None,
    iter_count: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    GrabCut segmentation. Pass either bbox (x,y,w,h) or init mask (cv2.GC_* values).
    Returns (binary_fg_mask_uint8, gc_mask). gc_mask values: 0=bg, 1=fg, 2=prob_bg, 3=prob_fg.
    """
    h, w = image.shape[:2]
    if mask is None:
        if bbox is None:
            bbox = (int(w * 0.1), int(h * 0.1), int(w * 0.8), int(h * 0.8))
        mask = np.zeros((h, w), np.uint8)
        mask[:] = cv2.GC_PR_BGD
        x, y, bw, bh = bbox
        mask[y : y + bh, x : x + bw] = cv2.GC_PR_FGD
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    if bbox is not None:
        cv2.grabCut(image, mask, bbox, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_RECT)
    else:
        cv2.grabCut(image, mask, None, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_MASK)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8), mask
