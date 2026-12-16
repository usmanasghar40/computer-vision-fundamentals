#!/usr/bin/env python3
"""
Practice: Filtering and feature detection on an image.

Usage:
  python scripts/02_filter_and_features.py [--image path]
  If no image given, uses data/sample.jpg or creates a synthetic one.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.filtering import (
    gaussian_blur,
    bilateral_filter,
    sobel_edges,
    canny_edges,
    detect_harris,
    detect_shi_tomasi,
    detect_orb_keypoints,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, default=ROOT / "data" / "sample.jpg")
    ap.add_argument("--out", type=Path, help="save the grid to this file instead of opening a window")
    args = ap.parse_args()

    if args.image.is_file():
        im = cv2.imread(str(args.image))
    else:
        # Synthetic: gradient + circles for corners/edges
        noise = np.random.default_rng(0).random((400, 400, 3)) * 30
        im = np.uint8(noise + np.linspace(0, 200, 400).reshape(1, -1, 1))
        cv2.circle(im, (100, 100), 40, (200, 200, 200), 2)
        cv2.circle(im, (300, 300), 60, (180, 180, 180), 2)
        cv2.rectangle(im, (150, 250), (250, 350), (100, 100, 100), 2)

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    # Filters
    gauss = gaussian_blur(im, (11, 11))
    bilateral = bilateral_filter(im, d=9, sigma_color=75, sigma_space=75)
    sobel_x = np.uint8(np.absolute(sobel_edges(gray, dx=1, dy=0)))
    sobel_y = np.uint8(np.absolute(sobel_edges(gray, dx=0, dy=1)))
    canny = canny_edges(im, 50, 150)

    # Features
    harris_pts = detect_harris(gray, threshold=0.02)
    shi_pts = detect_shi_tomasi(gray, max_corners=80, min_distance=15)
    orb_kp, orb_desc = detect_orb_keypoints(im, n_features=200)

    # Draw
    im_harris = im.copy()
    for (x, y) in harris_pts:
        cv2.circle(im_harris, (int(x), int(y)), 3, (0, 0, 255), -1)
    im_shi = im.copy()
    for (x, y) in shi_pts:
        cv2.circle(im_shi, (int(x), int(y)), 4, (0, 255, 0), -1)
    im_orb = cv2.drawKeypoints(im, orb_kp, None, color=(255, 0, 0))

    # Show grid
    row1 = np.hstack([im, gauss, bilateral])
    row2 = np.hstack([cv2.cvtColor(sobel_x, cv2.COLOR_GRAY2BGR),
                      cv2.cvtColor(sobel_y, cv2.COLOR_GRAY2BGR),
                      cv2.cvtColor(canny, cv2.COLOR_GRAY2BGR)])
    row3 = np.hstack([im_harris, im_shi, im_orb])
    grid = np.vstack([row1, row2, row3])
    scale = min(900 / grid.shape[1], 500 / grid.shape[0])
    if scale < 1:
        grid = cv2.resize(grid, None, fx=scale, fy=scale)
    if args.out:
        cv2.imwrite(str(args.out), grid)
        return
    cv2.imshow("Filters (row1) | Edges (row2) | Harris | Shi-Tomasi | ORB (row3)", grid)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
