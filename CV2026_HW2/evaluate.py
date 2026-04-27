"""
evaluate.py — Quantitative comparison: custom SfM pipeline vs OpenCV baseline.

Runs both pipelines on the same SIFT matches and prints a side-by-side report
for six stages:

  Stage 1  SIFT matches
  Stage 2  Fundamental matrix F     (inlier count, Jaccard, Frobenius, Sampson)
  Stage 3  Essential matrix E       (singular values, manifold residual)
  Stage 4  Pose (R, t)              (rotation angle error, translation direction error)
  Stage 5  3D points                (DLT ours vs cv2.triangulatePoints, reprojection RMSE)
  Stage 6  Internal metrics         (symmetric epipolar dist, cheirality survival,
                                     parallax angles, coverage)

Usage:
    python evaluate.py                       # both datasets
    python evaluate.py --dataset mesona
    python evaluate.py --dataset statue
"""
import argparse
import os
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Import custom pipeline functions from sfm.py (in the same directory).
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sfm import (                             # noqa: E402
    parse_calib,
    sift_correspondence,
    ransac_fundamental,
    _sampson_distance,
    essential_from_fundamental,
    decompose_essential,
    select_pose,
    triangulate_dlt,
    bundle_adjustment,
    _in_front,
    DATASETS,
)


# =============================================================================
# Helper metrics (standalone — no sfm.py internals needed)
# =============================================================================

def _frob_dist(A, B):
    """Frobenius distance between unit-normed A and B."""
    na = np.linalg.norm(A, 'fro')
    nb = np.linalg.norm(B, 'fro')
    return np.linalg.norm(A / (na + 1e-12) - B / (nb + 1e-12), 'fro')


def _rotation_error_deg(R1, R2):
    """Geodesic distance in degrees; handles ±R ambiguity by taking minimum."""
    def _angle(Ra, Rb):
        cos = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
        return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return min(_angle(R1, R2), _angle(R1, -R2))


def _translation_error_deg(t1, t2):
    """Angle in degrees between unit vectors; handles ±t ambiguity."""
    u1 = t1 / (np.linalg.norm(t1) + 1e-12)
    u2 = t2 / (np.linalg.norm(t2) + 1e-12)
    cos = np.clip(u1 @ u2, -1.0, 1.0)
    angle = np.degrees(np.arccos(abs(cos)))   # abs handles sign flip
    return angle


def _reprojection_rmse(P, X3d, pts2d):
    """Project X3d (N×3) with 3×4 matrix P; return RMSE against pts2d (N×2)."""
    N = len(X3d)
    Xh = np.hstack([X3d, np.ones((N, 1))])   # N×4
    proj = (P @ Xh.T).T                        # N×3 homogeneous
    proj2d = proj[:, :2] / (proj[:, 2:3] + 1e-12)
    err = np.linalg.norm(proj2d - pts2d, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def _sym_epipolar_dist(F, pts1, pts2):
    """Mean symmetric epipolar (point-to-line) distance."""
    p1 = np.hstack([pts1, np.ones((len(pts1), 1))])
    p2 = np.hstack([pts2, np.ones((len(pts2), 1))])
    l2 = (F @ p1.T).T                          # epipolar lines in img2
    l1 = (F.T @ p2.T).T                        # epipolar lines in img1
    d2 = np.abs(np.sum(p2 * l2, axis=1)) / (np.sqrt(l2[:, 0]**2 + l2[:, 1]**2) + 1e-12)
    d1 = np.abs(np.sum(p1 * l1, axis=1)) / (np.sqrt(l1[:, 0]**2 + l1[:, 1]**2) + 1e-12)
    return float(np.mean((d1 + d2) / 2.0))


def _parallax_angles_deg(X, R, t):
    """Per-point parallax angle in degrees (angle at X between rays from cam1 and cam2)."""
    C1 = np.zeros(3)
    C2 = -R.T @ t
    r1 = X - C1
    r2 = X - C2
    n1 = np.linalg.norm(r1, axis=1, keepdims=True) + 1e-12
    n2 = np.linalg.norm(r2, axis=1, keepdims=True) + 1e-12
    cos_sim = np.sum((r1 / n1) * (r2 / n2), axis=1)
    return np.degrees(np.arccos(np.clip(cos_sim, -1.0, 1.0)))


def _jaccard(mask_a, mask_b):
    """Jaccard index of two boolean arrays of the same length."""
    inter = np.sum(mask_a & mask_b)
    union = np.sum(mask_a | mask_b)
    return float(inter) / float(union + 1e-12)


def _project_e_to_manifold(E):
    """Project E to the essential matrix manifold: (σ₁+σ₂)/2 → (m, m, 0)."""
    U, S, Vt = np.linalg.svd(E)
    m = (S[0] + S[1]) / 2.0
    return U @ np.diag([m, m, 0.0]) @ Vt


# =============================================================================
# Per-dataset comparison
# =============================================================================

def _row(label, value, width=36):
    """Print a fixed-width label: value line."""
    print(f"  {label:<{width}}: {value}")


def compare_dataset(name, img1_path, img2_path, K1, K2):
    print()
    print("=" * 60)
    print(f"  Dataset: {name}")
    print("=" * 60)

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        print(f"  ERROR: could not read images for dataset '{name}'")
        return

    # -----------------------------------------------------------------------
    # Stage 1 — SIFT matching (shared between both pipelines)
    # -----------------------------------------------------------------------
    print("\n[Stage 1]  SIFT matches (after Lowe ratio test)")
    pts1, pts2, _, _, _ = sift_correspondence(img1, img2, ratio=0.75)
    N = len(pts1)
    _row("Total matches", N)

    # -----------------------------------------------------------------------
    # Stage 2 — Fundamental matrix F
    # -----------------------------------------------------------------------
    print("\n[Stage 2]  Fundamental matrix F")

    # --- Custom: normalized 8-point + RANSAC ---
    F_ours, mask_ours = ransac_fundamental(pts1, pts2, threshold=1.0, iters=3000)
    in1_ours = pts1[mask_ours]
    in2_ours = pts2[mask_ours]

    # --- OpenCV: RANSAC FM ---
    F_cv_raw, mask_cv_raw = cv2.findFundamentalMat(
        pts1, pts2, cv2.FM_RANSAC, ransacReprojThreshold=1.0, confidence=0.99)
    mask_cv = mask_cv_raw.ravel().astype(bool) if mask_cv_raw is not None else np.zeros(N, bool)
    F_cv = F_cv_raw if F_cv_raw is not None else np.eye(3)
    in1_cv = pts1[mask_cv]
    in2_cv = pts2[mask_cv]

    inlier_ratio_ours = mask_ours.sum() / N
    inlier_ratio_cv   = mask_cv.sum() / N
    jac = _jaccard(mask_ours, mask_cv)
    frob = _frob_dist(F_ours, F_cv)

    # Sampson on own inliers
    samp_ours = _sampson_distance(F_ours, in1_ours, in2_ours)
    samp_cv   = _sampson_distance(F_cv,   in1_cv,   in2_cv)

    # Cross-eval
    samp_ours_on_cv = _sampson_distance(F_ours, in1_cv, in2_cv)
    samp_cv_on_ours = _sampson_distance(F_cv,   in1_ours, in2_ours)

    _row("Inlier count  ours / cv",
         f"{mask_ours.sum():4d} / {mask_cv.sum():4d}")
    _row("Inlier ratio  ours / cv",
         f"{inlier_ratio_ours*100:.1f}% / {inlier_ratio_cv*100:.1f}%")
    _row("Jaccard overlap (inlier sets)", f"{jac:.4f}")
    _row("Frobenius dist (unit-normed)", f"{frob:.6f}")
    _row("Sampson ours  on ours inliers",
         f"mean {samp_ours.mean():.4f}  median {np.median(samp_ours):.4f}")
    _row("Sampson cv    on cv   inliers",
         f"mean {samp_cv.mean():.4f}  median {np.median(samp_cv):.4f}")
    _row("Cross-eval: ours F on cv set",
         f"mean {samp_ours_on_cv.mean():.4f}")
    _row("Cross-eval: cv  F on ours set",
         f"mean {samp_cv_on_ours.mean():.4f}")

    # -----------------------------------------------------------------------
    # Stage 3 — Essential matrix E
    # -----------------------------------------------------------------------
    print("\n[Stage 3]  Essential matrix E")

    # Ours: through essential_from_fundamental (projects to manifold internally)
    E_raw_ours = K2.T @ F_ours @ K1
    E_ours = essential_from_fundamental(F_ours, K1, K2)

    # CV: same projection applied to K2.T @ F_cv @ K1
    E_raw_cv = K2.T @ F_cv @ K1
    E_cv = _project_e_to_manifold(E_raw_cv)

    _, S_ours, _ = np.linalg.svd(E_ours)
    _, S_cv,   _ = np.linalg.svd(E_cv)

    resid_ours = np.linalg.norm(E_raw_ours - E_ours, 'fro')
    resid_cv   = np.linalg.norm(E_raw_cv   - E_cv,   'fro')

    _row("Singular values ours",
         f"{S_ours[0]:.4f}  {S_ours[1]:.4f}  {S_ours[2]:.4f}")
    _row("Singular values cv",
         f"{S_cv[0]:.4f}  {S_cv[1]:.4f}  {S_cv[2]:.4f}")
    _row("σ₁/σ₂  ours / cv",
         f"{S_ours[0]/(S_ours[1]+1e-12):.4f} / {S_cv[0]/(S_cv[1]+1e-12):.4f}")
    _row("σ₃/σ₂  ours / cv",
         f"{S_ours[2]/(S_ours[1]+1e-12):.4f} / {S_cv[2]/(S_cv[1]+1e-12):.4f}")
    _row("Projection residual ours / cv",
         f"{resid_ours:.6f} / {resid_cv:.6f}")

    # -----------------------------------------------------------------------
    # Stage 4 — Pose
    # -----------------------------------------------------------------------
    print("\n[Stage 4]  Pose (R, t)")

    # Ours: decompose our E, pick best via cheirality
    candidates_ours = decompose_essential(E_ours)
    R_ours, t_ours, pts3d_ours, P1_ours, P2_ours, _ = select_pose(
        candidates_ours, K1, K2, in1_ours, in2_ours)

    # CV: recoverPose picks the unique (R, t) with most positive-depth points.
    # recoverPose expects points in undistorted normalized coords when cameraMatrix is given.
    # We pass K1 (both cameras share nearly the same K for Mesona; Statue has different
    # K1/K2 but recoverPose's single-K API is a standard approximation).
    try:
        _, R_cv, t_cv, mask_pose = cv2.recoverPose(
            E_cv,
            in1_cv.reshape(-1, 1, 2),
            in2_cv.reshape(-1, 1, 2),
            K1)
        t_cv = t_cv.ravel()
    except cv2.error as e:
        print(f"  WARNING: cv2.recoverPose failed: {e}")
        R_cv, t_cv = np.eye(3), np.array([1.0, 0.0, 0.0])

    rot_err = _rotation_error_deg(R_ours, R_cv)
    t_err   = _translation_error_deg(t_ours, t_cv)

    _row("Rotation error", f"{rot_err:.4f} deg")
    _row("Translation direction error", f"{t_err:.4f} deg")

    # -----------------------------------------------------------------------
    # Stage 5 — 3D point cloud (triangulation comparison)
    # -----------------------------------------------------------------------
    print("\n[Stage 5]  3D points (custom DLT vs cv2.triangulatePoints)")

    # Use the INTERSECTION of ours and cv inliers for a fair comparison.
    shared_mask = mask_ours & mask_cv
    if shared_mask.sum() < 4:
        print("  WARNING: too few shared inliers for triangulation comparison")
    else:
        in1_shared = pts1[shared_mask]
        in2_shared = pts2[shared_mask]

        # Build both cameras' projection matrices using OUR R, t (so the 3D
        # frames are identical and DLT differences are purely algorithmic).
        P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = K2 @ np.hstack([R_ours, t_ours.reshape(3, 1)])

        # Custom DLT
        X_ours = triangulate_dlt(P1, P2, in1_shared, in2_shared)

        # cv2.triangulatePoints (returns 4×N homogeneous)
        Xh_cv = cv2.triangulatePoints(
            P1, P2,
            in1_shared.T.astype(np.float64),
            in2_shared.T.astype(np.float64))
        X_cv = (Xh_cv[:3] / (Xh_cv[3:4] + 1e-12)).T   # N×3

        # Per-point distance
        dist = np.linalg.norm(X_ours - X_cv, axis=1)
        p95  = float(np.percentile(dist, 95))

        # Reprojection RMSE for both
        rmse_ours_c1 = _reprojection_rmse(P1, X_ours, in1_shared)
        rmse_ours_c2 = _reprojection_rmse(P2, X_ours, in2_shared)
        rmse_cv_c1   = _reprojection_rmse(P1, X_cv,   in1_shared)
        rmse_cv_c2   = _reprojection_rmse(P2, X_cv,   in2_shared)

        _row("Shared inlier count", shared_mask.sum())
        _row("3D dist  mean / median / p95",
             f"{dist.mean():.6f} / {np.median(dist):.6f} / {p95:.6f}")
        _row("Reprojection RMSE cam1  ours / cv",
             f"{rmse_ours_c1:.4f} px / {rmse_cv_c1:.4f} px")
        _row("Reprojection RMSE cam2  ours / cv",
             f"{rmse_ours_c2:.4f} px / {rmse_cv_c2:.4f} px")

    # -----------------------------------------------------------------------
    # Stage 5b — Bundle Adjustment (custom pipeline only)
    # -----------------------------------------------------------------------
    print("\n[Stage 5b] Bundle Adjustment (refines R, t, X jointly)")
    if shared_mask.sum() < 6:
        print("  WARNING: too few points for bundle adjustment")
    else:
        # Before BA: use the un-refined custom pose + DLT triangulation
        rmse_before_c1 = _reprojection_rmse(P1, X_ours, in1_shared)
        rmse_before_c2 = _reprojection_rmse(P2, X_ours, in2_shared)

        # Run BA starting from (R_ours, t_ours, X_ours)
        R_ba, t_ba, X_ba = bundle_adjustment(
            K1, K2, R_ours, t_ours, X_ours, in1_shared, in2_shared)
        P2_ba = K2 @ np.hstack([R_ba, t_ba.reshape(3, 1)])

        # After BA: rebuild P2 with refined pose
        rmse_after_c1 = _reprojection_rmse(P1, X_ba, in1_shared)
        rmse_after_c2 = _reprojection_rmse(P2_ba, X_ba, in2_shared)

        # Pose drift introduced by BA (sanity: should be small but non-zero)
        rot_drift = _rotation_error_deg(R_ours, R_ba)
        t_drift   = _translation_error_deg(t_ours, t_ba)

        # 3D point movement
        dX = np.linalg.norm(X_ba - X_ours, axis=1)

        _row("Reprojection RMSE cam1  before / after",
             f"{rmse_before_c1:.4f} px / {rmse_after_c1:.4f} px  "
             f"(×{rmse_before_c1/max(rmse_after_c1,1e-12):.2f})")
        _row("Reprojection RMSE cam2  before / after",
             f"{rmse_before_c2:.4f} px / {rmse_after_c2:.4f} px  "
             f"(×{rmse_before_c2/max(rmse_after_c2,1e-12):.2f})")
        _row("Pose drift  R / t",
             f"{rot_drift:.4f} deg / {t_drift:.4f} deg")
        _row("3D point shift  mean / median / max",
             f"{dX.mean():.6f} / {np.median(dX):.6f} / {dX.max():.6f}")

    # -----------------------------------------------------------------------
    # Stage 6 — Internal metrics (custom pipeline)
    # -----------------------------------------------------------------------
    print("\n[Stage 6]  Internal metrics (custom pipeline)")

    # Symmetric epipolar distance
    sym_epi = _sym_epipolar_dist(F_ours, in1_ours, in2_ours)

    # Cheirality survival
    mask_cheirality = (
        _in_front(pts3d_ours, np.eye(3), np.zeros(3)) &
        _in_front(pts3d_ours, R_ours, t_ours))
    survival = mask_cheirality.sum() / max(len(pts3d_ours), 1)
    pts3d_valid = pts3d_ours[mask_cheirality]

    # Parallax angles
    par_angles = _parallax_angles_deg(pts3d_valid, R_ours, t_ours)

    # Coverage: ratio of final valid 3D points to total raw SIFT matches
    coverage = len(pts3d_valid) / max(N, 1)

    _row("Symmetric epipolar dist", f"{sym_epi:.4f} px")
    _row("Cheirality survival rate",
         f"{mask_cheirality.sum()}/{len(pts3d_ours)}  ({survival*100:.1f}%)")
    if len(par_angles) > 0:
        _row("Parallax angles (deg)",
             f"mean {par_angles.mean():.2f}  "
             f"median {np.median(par_angles):.2f}  "
             f"min {par_angles.min():.2f}  "
             f"max {par_angles.max():.2f}")
    else:
        _row("Parallax angles (deg)", "n/a (no valid 3D points)")
    _row("Point coverage (raw→valid)", f"{coverage*100:.1f}%")

    print()


# =============================================================================
# CLI entry point
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="SfM pipeline evaluation vs OpenCV baseline")
    ap.add_argument("--dataset", choices=list(DATASETS.keys()) + ["all"], default="all",
                    help="which dataset to evaluate (default: all)")
    args = ap.parse_args()

    targets = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]

    for name in targets:
        d = DATASETS[name]
        img1_path = os.path.join(HERE, d["img1"])
        img2_path = os.path.join(HERE, d["img2"])
        calib     = os.path.join(HERE, d["calib"])
        K1, K2 = parse_calib(calib)
        compare_dataset(name, img1_path, img2_path, K1, K2)


if __name__ == "__main__":
    main()
