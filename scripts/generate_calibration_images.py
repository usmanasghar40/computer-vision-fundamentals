#!/usr/bin/env python3
"""
Generate synthetic checkerboard images for calibration practice.
Saves images to data/calibration/ so 01_camera_calibration.py can run.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "calibration"


def draw_checkerboard(
    width: int, height: int,
    inner_cols: int, inner_rows: int,
    square_px: int,
    margin: int = 50,
) -> np.ndarray:
    """Draw a checkerboard (inner_cols x inner_rows inner corners)."""
    # Total squares = inner + 1 in each dimension
    cols = inner_cols + 1
    rows = inner_rows + 1
    img = np.ones((height, width), dtype=np.uint8) * 128
    ox, oy = margin, margin
    for r in range(rows):
        for c in range(cols):
            x = ox + c * square_px
            y = oy + r * square_px
            color = 255 if (r + c) % 2 == 0 else 0
            cv2.rectangle(img, (x, y), (x + square_px, y + square_px), int(color), -1)
    return img


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Pattern 9x6 = 9 inner corners in x, 6 in y
    inner_cols, inner_rows = 9, 6
    square_px = 40
    w = (inner_cols + 1) * square_px + 100
    h = (inner_rows + 1) * square_px + 100

    for i in range(8):
        board = draw_checkerboard(w, h, inner_cols, inner_rows, square_px, margin=50)
        # Slight scale and position variation to simulate different views
        scale = 0.7 + 0.15 * (i % 3)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), (i - 4) * 3, scale)
        board = cv2.warpAffine(board, M, (w, h), borderValue=128)
        path = OUT_DIR / f"calib_{i:02d}.png"
        cv2.imwrite(str(path), board)
        print("Wrote", path)
    print(f"Done. {OUT_DIR} now has {len(list(OUT_DIR.glob('*.png')))} images.")
    print("Run: python scripts/01_camera_calibration.py --pattern 9x6")


if __name__ == "__main__":
    main()
