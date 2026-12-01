# NYCU Computer Vision

Coursework for **Computer Vision** at National Yang Ming Chiao Tung University (2026 Spring). The assignments build core geometric vision algorithms from scratch, from single-camera calibration to multi-view 3D reconstruction.

## Assignments

| HW | Topic | What I implemented | What I learned |
| --- | --- | --- | --- |
| [**HW1**](CV2026_HW1/) | Camera calibration | A calibration pipeline implemented from scratch (no `cv2.calibrateCamera`), recovering intrinsics/extrinsics and visualizing the camera poses | The pinhole model, homography-based calibration, and extrinsic visualization |
| [**HW2**](CV2026_HW2/) | Structure from Motion | A two-view SfM pipeline: feature correspondence, normalized 8-point fundamental matrix, epipolar geometry, essential-matrix decomposition, triangulation, and textured `.obj` model output | Two-view geometry, cheirality selection, and turning 2D matches into a 3D point cloud |

> `CV2026_HW2/` also contains `sfm_analysis.md`, a quantitative write-up of where the pipeline succeeds and how it could be improved.
