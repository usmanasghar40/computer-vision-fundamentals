"""
Camera basics: intrinsics, extrinsics, distortion.

- Intrinsics: K matrix (fx, fy, cx, cy), distortion coefficients.
- Extrinsics: [R | t] world → camera.
- Distortion: radial + tangential (Brown-Conrady model).
"""
from __future__ import annotations

import numpy as np
import cv2
from dataclasses import dataclass
from typing import Tuple


@dataclass
class CameraIntrinsics:
    """Camera intrinsic matrix K and distortion coefficients."""

    fx: float  # focal length x
    fy: float  # focal length y
    cx: float  # principal point x
    cy: float  # principal point y
    # OpenCV order: k1, k2, p1, p2, k3 (radial then tangential)
    dist_coeffs: np.ndarray  # shape (5,) or (4,) or (8,)

    @property
    def K(self) -> np.ndarray:
        """3x3 intrinsic matrix."""
        return np.array(
            [
                [self.fx, 0, self.cx],
                [0, self.fy, self.cy],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )

    def project(self, point_3d: np.ndarray, R: np.ndarray, t: np.ndarray) -> Tuple[float, float]:
        """Project a 3D point (world) to 2D using extrinsics [R|t] and intrinsics K."""
        R = np.asarray(R, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64).reshape(3, 1)
        point_3d = np.asarray(point_3d, dtype=np.float64).reshape(3, 1)
        cam = R @ point_3d + t
        if cam[2, 0] <= 0:
            return np.nan, np.nan
        x = cam[0, 0] / cam[2, 0]
        y = cam[1, 0] / cam[2, 0]
        # Distort
        r2 = x * x + y * y
        k1, k2, p1, p2, k3 = (
            self.dist_coeffs[0],
            self.dist_coeffs[1] if len(self.dist_coeffs) > 1 else 0,
            self.dist_coeffs[2] if len(self.dist_coeffs) > 2 else 0,
            self.dist_coeffs[3] if len(self.dist_coeffs) > 3 else 0,
            self.dist_coeffs[4] if len(self.dist_coeffs) > 4 else 0,
        )
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        u = self.fx * xd + self.cx
        v = self.fy * yd + self.cy
        return float(u), float(v)


def distort_point(
    u: float, v: float, K: np.ndarray, dist_coeffs: np.ndarray
) -> Tuple[float, float]:
    """Convert undistorted pixel (u,v) to distorted pixel (normalized then distort)."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (u - cx) / fx
    y = (v - cy) / fy
    r2 = x * x + y * y
    k1, k2, p1, p2, k3 = (
        dist_coeffs[0],
        dist_coeffs[1] if len(dist_coeffs) > 1 else 0,
        dist_coeffs[2] if len(dist_coeffs) > 2 else 0,
        dist_coeffs[3] if len(dist_coeffs) > 3 else 0,
        dist_coeffs[4] if len(dist_coeffs) > 4 else 0,
    )
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    ud = fx * xd + cx
    vd = fy * yd + cy
    return ud, vd


def undistort_image(
    image: np.ndarray, K: np.ndarray, dist_coeffs: np.ndarray, new_K: np.ndarray | None = None
) -> np.ndarray:
    """Undistort an image. Optionally pass new_K for different crop/scale."""
    h, w = image.shape[:2]
    if new_K is None:
        new_K = K
    map1, map2 = cv2.initUndistortRectifyMap(
        K, dist_coeffs, None, new_K, (w, h), cv2.CV_32FC1
    )
    return cv2.remap(image, map1, map2, cv2.INTER_LINEAR)


def project_point(
    point_3d: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray
) -> Tuple[float, float]:
    """Project 3D point to 2D (undistorted). For distorted coords use CameraIntrinsics.project."""
    R, t = np.asarray(R), np.asarray(t).reshape(3, 1)
    point_3d = np.asarray(point_3d).reshape(3, 1)
    cam = R @ point_3d + t
    if cam[2, 0] <= 0:
        return np.nan, np.nan
    x = (cam[0, 0] / cam[2, 0], cam[1, 0] / cam[2, 0])
    pt = K @ np.array([x[0], x[1], 1.0])
    return float(pt[0] / pt[2]), float(pt[1] / pt[2])


def compose_extrinsics(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Compose [R|t] 3x4 extrinsics matrix."""
    R = np.asarray(R).reshape(3, 3)
    t = np.asarray(t).reshape(3, 1)
    return np.hstack([R, t])
