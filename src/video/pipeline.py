"""
Video streams: frame-by-frame processing and confidence scores.

- VideoProcessor: base class to subclass for your pipeline (detection, segmentation, etc.).
- process_video_stream: runs processor on camera or file and optionally displays/saves.
- FrameResult: holds frame, optional overlay, and confidence scores for practice.
"""
from __future__ import annotations

import cv2
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Generator


@dataclass
class FrameResult:
    """Result for one frame: image, optional overlay, and confidence scores."""

    frame: np.ndarray
    overlay: np.ndarray | None = None
    confidence: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def blended(self) -> np.ndarray:
        """Frame with overlay alpha-blended if present."""
        if self.overlay is None:
            return self.frame
        alpha = self.metadata.get("overlay_alpha", 0.5)
        if self.overlay.shape[:2] != self.frame.shape[:2]:
            overlay = cv2.resize(self.overlay, (self.frame.shape[1], self.frame.shape[0]))
        else:
            overlay = self.overlay
        if len(overlay.shape) == 2:
            overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(self.frame, 1 - alpha, overlay, alpha, 0)


class VideoProcessor(ABC):
    """Override process_frame() to implement your pipeline. Use confidence scores as you like."""

    @abstractmethod
    def process_frame(self, frame: np.ndarray, frame_index: int) -> FrameResult:
        """Process one frame; return FrameResult with optional overlay and confidence."""
        pass

    def on_start(self, width: int, height: int, fps: float) -> None:
        """Called when stream starts. Override to init models, etc."""
        pass

    def on_stop(self) -> None:
        """Called when stream ends. Override to cleanup."""
        pass


def process_video_stream(
    source: int | str,
    processor: VideoProcessor,
    display: bool = True,
    out_path: str | None = None,
    max_frames: int | None = None,
) -> Generator[FrameResult, None, None]:
    """
    Process video from camera (source=0) or file (source=path).
    Yields FrameResult for each frame. If display=True, shows blended view; if out_path set, writes video.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    processor.on_start(w, h, fps)

    writer = None
    if out_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    frame_index = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = processor.process_frame(frame, frame_index)
            yield result

            if display:
                disp = result.blended()
                # Draw confidence on frame
                cv2.putText(
                    disp, f"conf={result.confidence:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
                )
                for i, (k, v) in enumerate(result.scores.items()):
                    cv2.putText(
                        disp, f"{k}={v:.2f}",
                        (10, 60 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                    )
                cv2.imshow("frame", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if writer is not None:
                writer.write(result.blended())

            frame_index += 1
            if max_frames is not None and frame_index >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        processor.on_stop()
