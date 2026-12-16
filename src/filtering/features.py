"""
Feature detection: corners (Harris, Shi-Tomasi), keypoints (ORB).
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import List, Tuple


def detect_harris(
    image: np.ndarray,
    block_size: int = 2,
    ksize: int = 3,
    k: float = 0.04,
    threshold: float = 0.01,
) -> np.ndarray:
    """
    Harris corner detection.
    Returns Nx2 array of (x, y) corner positions.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    gray = np.float32(gray)
    dst = cv2.cornerHarris(gray, block_size, ksize, k)
    dst = cv2.dilate(dst, None)
    ys, xs = np.where(dst > threshold * dst.max())
    return np.column_stack([xs, ys])


def detect_shi_tomasi(
    image: np.ndarray,
    max_corners: int = 100,
    quality_level: float = 0.01,
    min_distance: float = 10,
    block_size: int = 3,
) -> np.ndarray:
    """
    Shi-Tomasi (good features to track) corners.
    Returns Nx2 array of (x, y).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    corners = cv2.goodFeaturesToTrack(
        gray, maxCorners=max_corners, qualityLevel=quality_level,
        minDistance=min_distance, blockSize=block_size,
    )
    if corners is None:
        return np.empty((0, 2))
    return corners.reshape(-1, 2)


def detect_orb_keypoints(
    image: np.ndarray,
    n_features: int = 500,
    scale_factor: float = 1.2,
    n_levels: int = 8,
) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
    """
    ORB keypoints and descriptors.
    Returns (keypoints, descriptors).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    orb = cv2.ORB_create(nfeatures=n_features, scaleFactor=scale_factor, nlevels=n_levels)
    kp, desc = orb.detectAndCompute(gray, None)
    if desc is None:
        desc = np.empty((0, orb.getDescriptorSize()), dtype=np.uint8)
    return kp, desc
