#!/usr/bin/env python3
"""
Camera calibration: estimate intrinsics and distortion from checkerboard images.

WHAT IS CAMERA CALIBRATION?
---------------------------
A real lens maps 3D world points to 2D image pixels. That mapping depends on:

  1. INTRINSICS (camera-specific, fixed for a given lens/sensor):
     - Focal lengths fx, fy (scale from 3D to pixels; often fx ≈ fy).
     - Principal point (cx, cy): where the optical axis hits the image (often near center).
     - Distortion coefficients (k1, k2, p1, p2, k3): model radial and tangential lens distortion.

  2. EXTRINSICS (per image):
     - Rotation R and translation t that describe the camera pose (or the checkerboard pose)
       relative to the camera. Not saved by this script but returned as rvecs/tvecs per image.

We use a flat checkerboard because we know the exact 3D positions of its "inner corners"
(in the board's coordinate system). By detecting those same corners in the image,
we get 2D–3D correspondences. Calibration solves for intrinsics (and per-image extrinsics)
that best explain all those correspondences across multiple views.

Outputs:
  - K: 3x3 intrinsic matrix. (fx, fy) on diagonal, (cx, cy) in last column.
  - dist_coeffs: typically (k1, k2, p1, p2, k3). Used to undistort images.

Usage:
  - Print a checkerboard (inner corners count must match --pattern, e.g. 9x6):
    https://markhedleyjones.com/projects/calibration-checkerboard-collection
  - Put calibration images in data/calibration/ (or pass --input dir).
  - Run: python scripts/01_camera_calibration.py --pattern 9x6
"""
import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Add project root so we can import src.camera
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.camera import CameraIntrinsics, undistort_image


def find_checkerboard(im: np.ndarray, pattern_size: tuple) -> Tuple[Optional[Tuple[int, ...]], Optional[np.ndarray]]:
    """
    Detect the checkerboard in one image and return subpixel corner positions.

    We need the number of *inner* corners: where four squares meet. For a grid
    with 10x7 squares, inner corners = (9, 6). pattern_size is (cols, rows) of
    those inner corners.

    Returns:
      - (image_size, corners) if found: image_size is (width, height); corners
        is an Nx1x2 array of (x, y) in pixel coordinates.
      - (None, None) if the pattern is not found (e.g. blurry, bad angle, wrong size).
    """
    # OpenCV's findChessboardCorners expects grayscale
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if len(im.shape) == 3 else im

    # Find the grid of inner corners. Returns False if detection fails.
    ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    if not ret:
        return None, None

    # Refine corners to subpixel accuracy using the local gradient (improves
    # calibration accuracy). (5,5) is the half-width of the search window.
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)

    # shape is (height, width); we return (width, height) for OpenCV's calibrateCamera
    return gray.shape[::-1], corners


def calibrate_from_images(
    image_paths: List[Path],
    pattern_size: tuple = (9, 6),
    square_size: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, list, list]:
    """
    Run OpenCV's calibration over all images that contain a visible checkerboard.

    For each image we have:
      - obj_points: 3D coordinates of each inner corner in the board frame.
        We put the board in the plane Z=0, so Z is always 0. Units are arbitrary
        (square_size). (0,0), (1,0), ... in grid units, then scaled by square_size.
      - img_points: 2D pixel coordinates of those same corners in the image.

    calibrateCamera minimizes reprojection error: it finds K, dist_coeffs, and
    per-image [R|t] such that projecting obj_points with those parameters
    matches img_points as closely as possible.

    Returns:
      K: 3x3 intrinsic matrix.
      dist_coeffs: 1D array (k1, k2, p1, p2, k3).
      rvecs, tvecs: per-image rotation (rodrigues) and translation (camera extrinsics).
    """
    # Build the 3D coordinates of inner corners in the board frame (Z=0).
    # pattern_size[0] * pattern_size[1] = total inner corners, e.g. 9*6 = 54.
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    # mgrid gives a 2D grid of indices; we flatten to (N, 2) and assign to X,Y.
    objp[:, :2] = np.mgrid[0 : pattern_size[0], 0 : pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size  # scale so 1 square = square_size units (e.g. 1.0 or 25.4 mm)

    obj_points = []   # list of 3D point sets (one per image)
    img_points = []   # list of 2D point sets (one per image)
    image_size = None  # (width, height) — must be same for all images

    for p in image_paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        sz, corners = find_checkerboard(im, pattern_size)
        if sz is None:
            continue
        image_size = sz
        # Same 3D board for every view; each view has its own 2D corners.
        obj_points.append(objp)
        img_points.append(corners)

    if not obj_points or image_size is None:
        raise RuntimeError("No valid checkerboard detections. Add images to data/calibration/.")

    # flags: 0 = estimate all parameters. You can use e.g. CALIB_FIX_ASPECT_RATIO
    # to force fx=fy, or CALIB_FIX_K1 to fix the first distortion coefficient.
    flags = 0
    ret, K, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None, flags=flags
    )
    return K, dist_coeffs, rvecs, tvecs


def main():
    ap = argparse.ArgumentParser(description="Camera calibration from checkerboard images")
    ap.add_argument("--input", type=Path, default=ROOT / "data" / "calibration", help="Folder of calibration images")
    ap.add_argument("--pattern", type=str, default="9x6", help="Inner corners e.g. 9x6 (cols x rows)")
    ap.add_argument("--square", type=float, default=1.0, help="Square size in your chosen units (affects scale of tvecs only)")
    ap.add_argument("--image", type=Path, help="Optional: undistort this image and save result")
    args = ap.parse_args()

    in_dir = args.input
    if not in_dir.is_dir():
        print(f"Creating {in_dir}. Add checkerboard images and re-run.")
        in_dir.mkdir(parents=True, exist_ok=True)
        return

    # Parse e.g. "9x6" -> (9, 6)
    pat = tuple(int(x) for x in args.pattern.lower().split("x"))
    images = sorted(in_dir.glob("*.jpg")) + sorted(in_dir.glob("*.png"))
    if not images:
        print("No jpg/png images in", in_dir)
        return

    print("Calibrating from", len(images), "images...")
    K, dist_coeffs, rvecs, tvecs = calibrate_from_images(images, pattern_size=pat, square_size=args.square)
    print("K:\n", K)
    print("dist_coeffs:", dist_coeffs.ravel())

    # Wrap in our helper class for use elsewhere (e.g. project_point, undistort_image)
    intrinsics = CameraIntrinsics(
        fx=float(K[0, 0]), fy=float(K[1, 1]),
        cx=float(K[0, 2]), cy=float(K[1, 2]),
        dist_coeffs=dist_coeffs.ravel(),
    )

    # Option A: user passed a specific image to undistort
    if args.image and args.image.is_file():
        im = cv2.imread(str(args.image))
        und = undistort_image(im, K, dist_coeffs)
        out = Path(args.image).with_name(args.image.stem + "_undistorted.png")
        cv2.imwrite(str(out), und)
        print("Saved", out)
    # Option B: save undistorted version of first calibration image as a sample
    else:
        im = cv2.imread(str(images[0]))
        und = undistort_image(im, K, dist_coeffs)
        out = in_dir / "sample_undistorted.png"
        cv2.imwrite(str(out), und)
        print("Saved sample_undistorted.png to", out)


if __name__ == "__main__":
    main()
