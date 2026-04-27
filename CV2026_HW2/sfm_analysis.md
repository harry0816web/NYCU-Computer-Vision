# `sfm.py` — Optimization Opportunities & Quantitative Evaluation

> Companion to [sfm_report.md](sfm_report.md). That document explains *how* the
> pipeline works; this one analyses *how well* it works and where it could be
> improved. Intended as raw material for the HW2 research-style report.

---

## 1. Introduction

A working SfM pipeline does not automatically mean a *good* SfM pipeline. Two
viewpoints can yield very different reconstructions depending on:
(i) which correspondences survive matching, (ii) how robustly the fundamental
matrix is estimated, (iii) whether the four-fold E-decomposition collapses to
the right cheirality solution, and (iv) how well the triangulated cloud is
turned into a clean textured mesh. Each stage introduces noise that compounds
downstream.

The two course datasets (Mesona, Statue) ship without 3D ground truth, so we
cannot evaluate accuracy directly. Instead we combine two complementary
strategies:

1. **Internal-consistency metrics** — quantities that the pipeline itself can
   compute (inlier ratio, reprojection error, parallax distribution, mesh
   quality) and that diagnose whether each stage is behaving sensibly.
2. **Cross-implementation baseline** — comparing every key intermediate
   (`F`, `R`, `t`, 3D points) against OpenCV's built-in primitives
   (`cv2.findFundamentalMat`, `cv2.recoverPose`, `cv2.triangulatePoints`),
   used as a *concordance oracle* rather than ground truth.

Together they let us claim "the custom pipeline produces results that are
self-consistent **and** agree with a well-tested reference" — a much stronger
claim than "the code runs and produces a mesh".

---

## 2. Optimization opportunities

For each item: **status quo → limitation → proposal → expected effect**.

### Stage A — Feature matching ([sfm.py:75-94](sfm.py#L75-L94))

**A1. Lowe ratio is hard-coded at 0.75.**
- *Limitation:* a single threshold cannot be optimal for both Mesona (textured
  but repetitive carving) and Statue (relatively uniform stone). A too-strict
  ratio starves the 8-point algorithm; too-loose ratio floods RANSAC with
  outliers and slows convergence.
- *Proposal:* sweep the ratio over {0.6, 0.7, 0.75, 0.8} and report the curve
  of `(matches kept, RANSAC inliers, mean reprojection RMSE)`. The "knee" of
  the inlier-RMSE curve is the dataset-aware optimum.
- *Expected effect:* Mesona typically prefers a stricter ratio (~0.7) because
  of repetitive features; Statue tolerates 0.8. Tuning per dataset typically
  yields 5–15 % more clean inliers.

**A2. No mutual nearest-neighbor (cross-check) filter.**
- *Limitation:* a SIFT keypoint in image 1 may pick its NN in image 2 even
  though that NN's own best match is a third point. These asymmetric matches
  are pure noise.
- *Proposal:* require that both images agree (`m1.queryIdx == m2.trainIdx`).
  OpenCV exposes this as `BFMatcher(crossCheck=True)`, but you cannot combine
  `crossCheck=True` with `knnMatch(k=2)`; do the cross-check manually.
- *Expected effect:* roughly 10 % fewer raw matches, but inlier ratio after
  RANSAC usually goes up several points.

**A3. No descriptor preprocessing.**
- *Limitation:* raw SIFT descriptors use L2 distance, which Arandjelović &
  Zisserman (2012) show is suboptimal.
- *Proposal:* RootSIFT — L1-normalize each descriptor then take element-wise
  square root. Drop-in replacement for the descriptor matrix; same matcher.
- *Expected effect:* small but consistent improvement in match precision,
  especially on low-contrast textures.

### Stage B — Fundamental-matrix estimation ([sfm.py:118-189](sfm.py#L118-L189))

**B1. Sampson distance is the only error metric.**
- *Limitation:* Sampson is a first-order *approximation* of the reprojection
  error. On scenes near degeneracy (planar Mesona regions), it can systematically
  underestimate the true error.
- *Proposal:* report **three** residuals on the inlier set: Sampson, symmetric
  epipolar (`½(d(x₂, Fx₁) + d(x₁, Fᵀx₂))`), and full reprojection error after
  triangulation. Discrepancies between them flag scenes where Sampson is
  unreliable.
- *Expected effect:* a more honest characterization of `F`'s quality. Useful
  in the report's "discussion" section.

**B2. RANSAC threshold is fixed at 1 px.**
- *Limitation:* image noise scales with image resolution and feature-localization
  precision, neither of which is the same on Mesona (smaller image) and Statue
  (larger image).
- *Proposal:* compute the median absolute deviation (MAD) of Sampson residuals
  on a preliminary inlier set, then set `threshold = 1.4826 × MAD × k` (k≈2.5).
  This is the standard adaptive-RANSAC scheme.
- *Expected effect:* fewer "false inliers" on noisy datasets and fewer "false
  outliers" on clean ones. Marginal improvement on Mesona, larger on Statue.

**B3. No non-linear refinement after the linear refit.**
- *Limitation:* the inlier-refit at [sfm.py:188-189](sfm.py#L188-L189) is still
  a linear least-squares solve. The minimum of the *non-linear* Sampson cost
  is generally a different `F`.
- *Proposal:* after the linear refit, run 5–10 Levenberg–Marquardt iterations
  minimizing `Σ_i sampson(F, x1_i, x2_i)` over the inlier set. Parameterize `F`
  by its 7 DoF (e.g. via the `e_3` epipole + a 2-DoF rotation) so the rank-2
  constraint is preserved.
- *Expected effect:* typically a 10–30 % drop in mean Sampson distance and a
  similar drop in reprojection RMSE downstream.

### Stage C — Essential-matrix manifold projection ([sfm.py:232-238](sfm.py#L232-L238))

**C1. The current `(σ₁+σ₂)/2` projection is *already* Frobenius-optimal —**
   this is a *justification* item, not a fix. Worth stating in the report:
   minimizing `‖E_raw − E_proj‖_F` subject to `E_proj` having SVD-form
   `U·diag(s, s, 0)·Vᵀ` gives `s* = (σ₁+σ₂)/2` and `σ₃ → 0` (Eckart–Young
   variant).

**C2. The projection residual itself is a useful diagnostic.**
- *Proposal:* report `‖E_raw − E_proj‖_F / ‖E_raw‖_F` and the singular-value
  triplet `(σ₁, σ₂, σ₃)`. A clean F yields `σ₁ ≈ σ₂` and `σ₃ ≪ σ₂`; otherwise
  F was estimated noisily.

### Stage D — Triangulation ([sfm.py:262-288](sfm.py#L262-L288))

**D1. Linear DLT only.**
- *Limitation:* DLT minimizes an algebraic quantity, not the geometric
  reprojection error. The two are equivalent only when noise is symmetric and
  homogeneous, which it is not.
- *Proposal:* after DLT, run a few iterations of Gauss–Newton on the joint
  reprojection cost `‖π(P₁, X) − x₁‖² + ‖π(P₂, X) − x₂‖²` per point. Cheap
  (each iteration is a 4×3 Jacobian solve).
- *Expected effect:* on clean stereo pairs, reprojection RMSE typically halves.

**D2. No parallax-based filter.**
- *Limitation:* points whose two-view triangulation angle is near 0° have
  numerically unbounded depth. They produce extreme outliers in the cloud
  and warp the mesh.
- *Proposal:* for each point compute the angle between rays
  `(X − C₁)` and `(X − C₂)`; drop points with angle < 1°.
- *Expected effect:* removes a small percentage of points (often 1–3 %) but
  drastically tightens the cloud's bounding box; makes the Delaunay mesh
  visibly cleaner.

### Stage E — Cheirality / pose selection ([sfm.py:289-326](sfm.py#L289-L326))

**E1. The angle-based check exactly matches the lecture slide formulation —
no change needed.**

**E2. The decision *margin* is currently discarded.**
- *Proposal:* return not only `best_count` but the full 4-tuple
  `(count_₁, count_₂, count_₃, count_₄)`. A clean dataset has one candidate
  near the inlier count and the other three near zero. A small margin (top
  two close in count) is a reliable degeneracy / pure-rotation warning.

### Stage F — Mesh + texture mapping ([sfm.py:347-397](sfm.py#L347-L397))

**F1. 2D Delaunay produces sliver triangles.**
- *Limitation:* a sliver (one tiny altitude) renders as a near-degenerate
  texture stripe and has an unreliable normal, which then makes the
  back-face check at [sfm.py:384](sfm.py#L384) flicker between branches.
- *Proposal:* after `Delaunay(pts2d_tex).simplices`, drop triangles whose
  smallest altitude / largest edge < 0.2.

**F2. 2D Delaunay edges can cross 3D depth discontinuities.**
- *Limitation:* an edge that connects a foreground and a background point
  produces a long "tent" face that bridges them in 3D.
- *Proposal:* per-face, compute `max(Z) / min(Z)`; reject if > 5 (tunable).
  Equivalently, reject faces whose 3D area-to-2D area ratio is an outlier.
- *Expected effect:* the mesh becomes "torn" along occlusion boundaries —
  visually less clean but geometrically more honest.

**F3. Visibility uses cam2 only.**
- *Limitation:* `_triangle_visible` checks orientation w.r.t. the texture
  source camera (cam2). It does not check whether the triangle is actually
  visible (in-frustum, not self-occluded) from cam1. A face that is
  side-on to cam1 will still receive cam2's texture and look implausible.
- *Proposal:* run the same visibility check w.r.t. cam1; only emit faces
  visible to **both** cameras (or document the asymmetric-texture decision).

---

## 3. Quantitative metrics catalog

Each metric below can be computed from variables already present in
[sfm.py](sfm.py); the right-most column points at where the inputs live.

| # | Metric | Formula | Inputs (sfm.py refs) | What it tells you | Healthy range |
|---|--------|---------|----------------------|-------------------|---------------|
| 1 | **Inlier ratio** | `inliers.sum() / len(pts1)` | [177-178](sfm.py#L177-L178) | match-quality / scene-difficulty proxy | 0.3–0.7 |
| 2 | **Mean / median Sampson on inliers** | `_sampson_distance(F, in1, in2)` | [146-154](sfm.py#L146-L154) | how tightly F fits its inliers | mean < 0.3 px² |
| 3 | **Symmetric epipolar distance** | `½(d(x₂,Fx₁)+d(x₁,Fᵀx₂))` over inliers | derive from `F`, `in1`, `in2` | Sampson alternative; flags noise-asymmetric scenes | mean < 1 px |
| 4 | **Reprojection RMSE (cam1, cam2)** | `√(mean ‖π(P_i, X) − x_i‖²)` | `P1`, `P2`, `pts3d` from [302-326](sfm.py#L302-L326) | end-to-end residual after triangulation | < 1.5 px each |
| 5 | **E singular-value spread** | `(σ₁, σ₂, σ₃)` of raw `E = K₂ᵀ F K₁` | [232-236](sfm.py#L232-L236) | how close raw E was to a valid one | σ₁ ≈ σ₂, σ₃ ≪ σ₂ |
| 6 | **E projection residual** | `‖E_raw − E_proj‖_F / ‖E_raw‖_F` | [236-238](sfm.py#L236-L238) | noise carried by F into E | < 0.05 |
| 7 | **Cheirality margin** | `count_top / count_2nd` | extend [302-326](sfm.py#L302-L326) | confidence that the right pose was picked | ≥ 5× |
| 8 | **Cheirality survival rate** | `(d1>0 & d2>0).sum() / len(in1)` | [294-299](sfm.py#L294-L299), [501-503](sfm.py#L501-L503) | fraction of inliers that triangulate to physical points | > 0.85 |
| 9 | **Parallax angle distribution** | per-point angle between `(X−C₁)` and `(X−C₂)` | `R`, `t`, `pts3d` | baseline-vs-depth quality; near-zero = unreliable | median > 3° |
| 10 | **Mesh aspect-ratio histogram** | `min_altitude / max_edge` per triangle | `tri`, `pts2d_tex` | sliver detector | 90% > 0.2 |
| 11 | **Mesh depth-jump histogram** | `max(Z)/min(Z)` per face | `tri`, `pts3d_valid` | occlusion-bridging detector | 95% < 5 |
| 12 | **Coverage** | `len(pts3d_valid) / len(raw SIFT matches)` | start/end of pipeline | how much input survives end-to-end | dataset-dependent |

A simple way to add these to the pipeline without touching the algorithms is
to write a new `metrics.py` that re-imports `_sampson_distance`,
`_in_front`, etc., and calls them on the artifacts already saved to
`output/<dataset>/` (`F.txt`, `E.txt`, `R.txt`, `t.txt`, `points3d.txt`).
The report can then print a table per dataset.

---

## 4. Cross-implementation baseline (OpenCV as concordance oracle)

Since neither dataset has 3D GT, OpenCV's built-ins serve as a *reference
implementation*. Disagreement between our code and OpenCV does not, by itself,
mean our code is wrong — but it is a strong signal worth investigating, and
agreement is mild evidence of correctness.

### 4.1 Fundamental matrix
```python
F_cv, mask_cv = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.99)
```
Reportable comparisons:
- **Frobenius distance** between unit-Frobenius-normalized `F` and `F_cv`
  (`F / ‖F‖_F`). Numbers below ~0.1 indicate good agreement up to sign / scale.
- **Inlier set agreement**: |our inliers ∩ cv inliers| / |our inliers ∪ cv inliers|
  (Jaccard index). Healthy ≥ 0.9.
- **Cross-evaluation**: compute the mean Sampson residual of `F_cv` on *our*
  inlier set, and vice-versa.

### 4.2 Pose recovery
```python
E_cv = K2.T @ F_cv @ K1
_, R_cv, t_cv, _ = cv2.recoverPose(E_cv, pts1, pts2, K1)
```
- **Rotation error**: `arccos((tr(Rᵀ R_cv) − 1) / 2)` in degrees. < 2° is
  excellent for two-view SfM; < 5° is acceptable.
- **Translation direction error**: `arccos(t · t_cv / (‖t‖ ‖t_cv‖))` in
  degrees. Two-view SfM is scale-blind, so only direction is comparable.
- **Same / opposite sign**: due to the four-fold ambiguity, `t_cv` may be
  `−t` and `R_cv` may be one of the two rotation candidates; a healthy
  pipeline picks the same one as `cv2.recoverPose`.

### 4.3 Triangulation
```python
pts4d_cv = cv2.triangulatePoints(P1, P2, in1.T, in2.T)
pts3d_cv = (pts4d_cv[:3] / pts4d_cv[3]).T
```
- **Per-point Euclidean distance** between our DLT cloud and OpenCV's,
  *after using the same `P1, P2`*. Should be near machine epsilon — both
  are essentially the same algorithm.
- If we additionally use OpenCV-recovered `(R_cv, t_cv)` to triangulate,
  the difference reflects pose error not triangulation error.

### 4.4 What disagreement *means*
- Large F-Frobenius distance, low inlier-set agreement → custom F estimation
  is unstable on this dataset; investigate normalization / RANSAC threshold.
- Large rotation/translation error with low F-distance → cheirality may have
  picked the wrong candidate (verify against OpenCV's choice).
- Large 3D distance with matched poses → bug in DLT.

---

## 5. Limitations & future work

- **No bundle adjustment.** Two-view SfM's `(R, t, X_i)` are jointly
  consistent only up to first order. A single Ceres / SciPy-LM pass over
  all variables would shrink residuals everywhere, but is out of scope here.
- **Two-view only.** Scale is unobservable; what we call a "3D model" is a
  3D model up to a global similarity transform.
- **Mesh is image-plane Delaunay.** Wide baselines, thin structures, and
  occlusions all break the implicit assumption that *image-plane* adjacency
  implies *3D* adjacency. A 3D mesher (Poisson, ball-pivoting) would be more
  honest but needs many more points and surface normals.
- **No outlier rejection inside triangulation.** A handful of badly
  matched but RANSAC-surviving correspondences can stretch the bounding
  box. The parallax filter (D2) and a reprojection-error filter would both
  help.
- **OpenCV "baseline" caveat.** Concordance with OpenCV says nothing about
  systematic biases shared between both implementations (e.g. both are
  point-only, neither uses line features).

---

## Cross-references

- Pipeline mechanics, step-by-step: [sfm_report.md](sfm_report.md)
- Code: [sfm.py](sfm.py)
- Datasets: [data/](data/), calibration files
  [data/Mesona_calib.txt](data/Mesona_calib.txt) and
  [data/Statue_calib.txt](data/Statue_calib.txt) (no extrinsics shipped)
- Course outline / spec walkthrough: [outline.md](outline.md)
