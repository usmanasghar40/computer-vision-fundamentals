#!/usr/bin/env python3
"""
Practice: Video stream, frame-by-frame processing, and confidence scores.

Runs a simple pipeline (motion + feature count) and displays confidence on each frame.
Usage:
  python scripts/04_video_pipeline.py              # camera 0
  python scripts/04_video_pipeline.py --video path
  python scripts/04_video_pipeline.py --video path --out output.mp4 --max-frames 100
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.video import VideoProcessor, FrameResult, process_video_stream
from src.filtering import detect_shi_tomasi, canny_edges


class MotionAndFeaturesProcessor(VideoProcessor):
    """Example: per-frame confidence from motion magnitude and corner count."""

    def __init__(self):
        self.prev_gray = None

    def process_frame(self, frame: np.ndarray, frame_index: int) -> FrameResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        overlay = None
        motion_conf = 0.0
        corner_conf = 0.0

        # Motion: absolute diff with previous frame
        if self.prev_gray is not None:
            diff = cv2.absdiff(gray, self.prev_gray)
            motion_mean = float(np.mean(diff))
            motion_conf = min(1.0, motion_mean / 30.0)
            overlay = cv2.cvtColor(diff, cv2.COLOR_GRAY2BGR)
        self.prev_gray = gray.copy()

        # Feature count as simple "activity" confidence (normalize by 500)
        corners = detect_shi_tomasi(gray, max_corners=500, min_distance=12)
        corner_conf = min(1.0, len(corners) / 500.0)

        # Combined confidence (e.g. average)
        confidence = (motion_conf + corner_conf) / 2.0

        return FrameResult(
            frame=frame,
            overlay=overlay,
            confidence=confidence,
            scores={"motion": motion_conf, "corners": corner_conf},
            metadata={"overlay_alpha": 0.6},
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=None, help="Video file; default=camera 0")
    ap.add_argument("--out", type=Path, default=None, help="Output video path")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-display", action="store_true", help="No GUI (e.g. when writing only)")
    args = ap.parse_args()

    source = 0 if args.video is None else str(args.video)
    out_path = str(args.out) if args.out else None
    processor = MotionAndFeaturesProcessor()

    for result in process_video_stream(
        source,
        processor,
        display=not args.no_display,
        out_path=out_path,
        max_frames=args.max_frames,
    ):
        pass  # already displayed/printed in pipeline


if __name__ == "__main__":
    main()
