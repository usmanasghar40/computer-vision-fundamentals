"""
Filtering: smoothing, edge detection.
"""
from __future__ import annotations

import numpy as np
import cv2
from typing import Tuple


def gaussian_blur(image: np.ndarray, kernel_size: Tuple[int, int] = (5, 5), sigma_x: float = 0) -> np.ndarray:
    """Gaussian smoothing. sigma_x=0 auto-computes from kernel size."""
    return cv2.GaussianBlur(image, kernel_size, sigma_x)


def bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75,
    sigma_space: float = 75,
) -> np.ndarray:
    """Edge-preserving smoothing (reduces noise but keeps edges)."""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def sobel_edges(
    image: np.ndarray,
    ksize: int = 3,
    dx: int = 1,
    dy: int = 0,
) -> np.ndarray:
    """Sobel derivative (dx=1,dy=0 for horizontal edges; dx=0,dy=1 for vertical)."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Sobel(image, cv2.CV_64F, dx, dy, ksize=ksize)


def canny_edges(
    image: np.ndarray,
    low_threshold: float = 50,
    high_threshold: float = 150,
    aperture_size: int = 3,
) -> np.ndarray:
    """Canny edge detection. Returns binary edge map."""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(image, low_threshold, high_threshold, apertureSize=aperture_size)
