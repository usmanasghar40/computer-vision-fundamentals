#!/usr/bin/env python3
"""
Practice: Segmentation basics (threshold, contours, watershed, GrabCut).

Usage:
  python scripts/03_segmentation.py [--image path]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.segmentation import (
    threshold_binary,
    threshold_otsu,
    adaptive_threshold,
    find_contours,
    watershed_segment,
    grabcut_segment,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, default=ROOT / "data" / "sample.jpg")
    ap.add_argument("--out", type=Path, help="save the grid to this file instead of opening a window")
    args = ap.parse_args()

    if args.image.is_file():
        im = cv2.imread(str(args.image))
    else:
        im = np.uint8(np.random.rand(300, 300, 3) * 100)
        im[50:120, 50:120] = 200
        im[180:260, 100:180] = 220

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    # Thresholds
    bin_127 = threshold_binary(gray, 127)
    otsu_mask, otsu_th = threshold_otsu(gray)
    adapt = adaptive_threshold(gray, block_size=11, C=2)

    # Contours on Otsu
    contours = find_contours(otsu_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    im_contours = im.copy()
    cv2.drawContours(im_contours, contours, -1, (0, 255, 0), 2)

    # Watershed (auto markers)
    labels = watershed_segment(im)
    ws_vis = np.zeros_like(im)
    ws_vis[labels > 1] = [np.random.randint(50, 255) for _ in range(3)]
    ws_vis[labels == -1] = [0, 0, 255]

    # GrabCut with center bbox
    h, w = im.shape[:2]
    bbox = (int(w * 0.2), int(h * 0.2), int(w * 0.6), int(h * 0.6))
    grab_mask, _ = grabcut_segment(im, bbox=bbox, iter_count=5)
    im_grab = im.copy()
    im_grab[grab_mask == 255] = im_grab[grab_mask == 255] // 2 + np.array([0, 80, 0], dtype=np.uint8)

    # Display
    row1 = np.hstack([cv2.cvtColor(bin_127, cv2.COLOR_GRAY2BGR),
                      cv2.cvtColor(otsu_mask, cv2.COLOR_GRAY2BGR),
                      cv2.cvtColor(adapt, cv2.COLOR_GRAY2BGR)])
    row2 = np.hstack([im_contours, ws_vis, im_grab])
    grid = np.vstack([row1, row2])
    scale = min(800 / grid.shape[1], 500 / grid.shape[0])
    if scale < 1:
        grid = cv2.resize(grid, None, fx=scale, fy=scale)
    if args.out:
        cv2.imwrite(str(args.out), grid)
        return
    cv2.imshow("Binary | Otsu | Adaptive | Contours | Watershed | GrabCut", grid)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
