# Camera calibration — explained like you're new to this

## 1. What does a camera actually do?

Your phone or webcam takes **light from the 3D world** and turns it into a **flat 2D image**. So:

- **Input:** real world (3D: things have width, height, *and* depth).
- **Output:** a picture (2D: just width and height on a screen).

The math that does “3D → 2D” depends on the **lens and sensor**. Those are different for every camera. **Calibration** means: *figure out that math for your specific camera* so we can:

- Remove **distortion** (straight lines in the world look curved in the image).
- Know exactly where a 3D point would appear in the image (and sometimes the reverse).

So in one sentence: **calibration = learning your camera’s “rules” so we can correct distortion and do accurate measurements.**

---

## 2. Two types of numbers we care about

### Intrinsics (inside the camera)

These describe the **camera itself**, and don’t change when you move the camera:


| Thing                               | What it means in plain English                                                     |
| ----------------------------------- | ---------------------------------------------------------------------------------- |
| **Focal length (fx, fy)**           | How much the camera “zooms”: bigger = more zoom, things look closer.               |
| **Principal point (cx, cy)**        | The point on the image that is right in front of the lens (often near the center). |
| **Distortion (k1, k2, p1, p2, k3)** | Numbers that describe how the lens bends straight lines (barrel/pincushion, etc.). |


We usually pack the first two into a 3×3 matrix called **K** (the “intrinsic matrix”).

### Extrinsics (where the camera is in the world)

These describe **where and how the camera is placed** in the scene for *one* photo:

- **Rotation (R)** — which way the camera is pointing.
- **Translation (t)** — where the camera is (x, y, z).

Each **image** can have different extrinsics; each **camera** has one set of intrinsics (until you change lens/zoom).

---

## 3. Why use a checkerboard?

We need **known 3D points** that we can **see in the image**:

- We **know** where the corners are on the board (we printed it, we measure squares).
- We **detect** where those same corners appear in the photo (in pixel coordinates).

So we get pairs: “this 3D point (x,y,z on the board) shows up at this 2D pixel (u,v) in the image.”  
With many such pairs from **several photos** (different angles and distances), the computer can solve for:

- The **intrinsics** (same for all photos).
- The **extrinsics** for each photo (where the board was for that shot).

A **checkerboard** is used because:

- Corners are easy to detect automatically.
- The pattern is rigid and flat, so 3D positions are simple (e.g. square 0,0; 1,0; 2,0; …).

We always use **inner corners**: the points where **four squares meet** (not the border). For a grid that has 10 squares in one direction, there are **9 inner corners** in that direction.

---

## 4. What the script does, step by step

### Step 1: Load images

The script looks in a folder (e.g. `data/calibration/`) for `.jpg` and `.png` files. Those should be photos of the **same** checkerboard, from different angles and distances.

### Step 2: Find the checkerboard in each image

For each image:

1. Convert to **grayscale** (black and white) — corner detection works on brightness.
2. **Find the grid** of inner corners with `findChessboardCorners`. If the pattern is too blurry or at a bad angle, this can fail (we skip that image).
3. **Refine** the corner positions to **subpixel** accuracy with `cornerSubPix` — so we get more precise 2D positions than “whole pixel”.

So after this we have: for each image, a list of 2D pixel positions **(u, v)** for each inner corner.

### Step 3: Build 3D “object points”

We define the board in a simple coordinate system:

- Board lies in the plane **Z = 0**.
- One corner is (0, 0, 0), the next (1, 0, 0), then (2, 0, 0), … (in “square units”).
- We can scale by **square size** (e.g. 1 cm per square) so distances are in real units.

So we have one list of **3D points** that is the same for every image (the board geometry).

### Step 4: Calibrate

We pass to OpenCV:

- **Object points:** the 3D corners (same list for every image, in board coordinates).
- **Image points:** the 2D pixel positions of those corners **in each image**.
- **Image size:** width and height (same for all images).

OpenCV then **solves** for:

- **K** and **dist_coeffs** (intrinsics + distortion) that fit **all** images.
- For each image: **rvec, tvec** (rotation and translation of the board relative to the camera — the extrinsics for that view).

So we get one **K** and one **dist_coeffs** for the camera, and one pose per image.

### Step 5: Use the result

With **K** and **dist_coeffs** we can:

- **Undistort** any new image from the same camera (remove lens distortion).
- **Project** 3D points to 2D (or use other geometry), e.g. for AR or measurement.

The script saves an **undistorted** image so you can see the effect (straight lines become straight).

---

## 5. Quick glossary


| Term              | Simple meaning                                                                                                      |
| ----------------- | ------------------------------------------------------------------------------------------------------------------- |
| **Calibration**   | Figuring out the camera’s intrinsics (and per-image extrinsics) from known 3D points and their 2D positions.        |
| **Intrinsics**    | Focal length, principal point, distortion — properties of the camera/lens.                                          |
| **Extrinsics**    | Rotation and translation of the camera (or the object) in the scene.                                                |
| **K (matrix)**    | 3×3 matrix with focal lengths and principal point; turns 3D direction into 2D pixel position (ignoring distortion). |
| **Distortion**    | How the lens bends straight lines; described by k1, k2, p1, p2, k3.                                                 |
| **Inner corners** | Corners where four squares meet on the checkerboard; we count these (e.g. 9×6), not the squares.                    |
| **Object points** | 3D coordinates of the checkerboard corners in the board’s coordinate system.                                        |
| **Image points**  | 2D pixel coordinates of those same corners in each photo.                                                           |
| **Undistort**     | Apply the inverse of the distortion so the image looks like it was taken with a “perfect” lens.                     |


---

## 6. Running the script (reminder)

1. Put several checkerboard images in `data/calibration/` (or use the generated synthetic ones).
2. Make sure the **pattern** matches your board: e.g. **9×6** = 9 inner corners in one direction, 6 in the other.
3. Run:
  ```bash
   python scripts/01_camera_calibration.py --pattern 9x6
  ```
4. Check the printed **K** and **dist_coeffs**, and the saved **sample_undistorted.png** to see the effect.

If you’re still unsure about a specific word or line in the script, say which part (e.g. “object points” or “cornerSubPix”) and we can break it down further.