# Computer vision fundamentals

Small, readable implementations of the classic building blocks, written with OpenCV and NumPy while
studying: camera calibration, filtering and feature detection, segmentation and a frame-by-frame
video pipeline.

## Filtering and features

Gaussian and bilateral blur, Sobel and Canny edges, then Harris, Shi-Tomasi and ORB keypoints.

![Filters, edges and keypoints on a synthetic image](docs/figures/filters-and-features.png)

## Segmentation

Binary, Otsu and adaptive thresholding, then contours, watershed and GrabCut.

![Thresholding, contours, watershed and GrabCut](docs/figures/segmentation.png)

## Run it

```bash
pip install -r requirements.txt
python scripts/generate_calibration_images.py
python scripts/01_camera_calibration.py --pattern 9x6
python scripts/02_filter_and_features.py --image photo.jpg
python scripts/03_segmentation.py --image photo.jpg
python scripts/04_video_pipeline.py
```

Scripts 02 and 03 fall back to a synthetic image when none is given, and `--out file.png` saves the
result instead of opening a window.

The calibration maths is explained step by step in
[docs/CAMERA_CALIBRATION_EXPLAINED.md](docs/CAMERA_CALIBRATION_EXPLAINED.md).

```
src/camera/         intrinsics, distortion, extrinsics
src/filtering/      filters and keypoint detectors
src/segmentation/   thresholding, contours, watershed, GrabCut
src/video/          frame-by-frame processing with per-frame scores
```
