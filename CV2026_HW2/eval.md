# Evaluation Metrics — `evaluate.py`

This document explains each metric reported by `evaluate.py`: what it measures,
why it is useful, and the formula used to compute it. Results are organised by
the six stages that appear in the script output.

---

## Stage 1 — SIFT Matches

### Total matches after ratio test

**What it measures.**
The number of point correspondences that survive Lowe's ratio test (NNDR < 0.75)
from raw SIFT matching. This is the input cardinality shared by both pipelines
and sets the upper bound on how many 3D points can ever be recovered.

**Formula.**
```
N = |{(m, n) : m.distance < 0.75 × n.distance}|
```
where `(m, n)` are the two nearest neighbours (k=2 BFMatcher, L2 norm) of each
descriptor in image 1 against image 2.

**Why it matters.**
A very low N (< 100) indicates the images share little overlap or that the
texture is repetitive. A high N is a necessary (but not sufficient) condition
for an accurate reconstruction.

**Pipeline source.**
Both pipelines share this step.
- Custom: `sift_correspondence()` ([sfm.py:75–94](sfm.py#L75-L94)) — calls `cv2.SIFT_create()`, `cv2.BFMatcher(cv2.NORM_L2)`, `knnMatch(k=2)`, then applies the ratio test.
- No separate OpenCV baseline exists here; the same `pts1, pts2` array is fed into both F-estimation paths.

---

## Stage 2 — Fundamental Matrix F

### Inlier count and inlier ratio

**What it measures.**
The number and fraction of correspondences classified as inliers (i.e. whose
Sampson distance to the estimated F is below the RANSAC threshold of 1 px²).
Reported separately for the custom implementation and the OpenCV baseline.

**Formula.**
```
Sampson(F, x1, x2) = (x2ᵀ F x1)²  /  (‖Fx1‖₁₂² + ‖Fᵀx2‖₁₂²)

inlier_mask = Sampson(F, pts1, pts2) < threshold²
inlier_ratio = inlier_mask.sum() / N
```
`‖·‖₁₂` denotes the norm of only the first two components (the line direction).

**Why it matters.**
A higher inlier ratio means more of the SIFT matches are geometrically
consistent with the estimated epipolar geometry. Comparing ours vs cv reveals
whether the custom RANSAC + inlier-refit strategy recovers more or fewer
consensus points.

**Pipeline source.**
- Custom `F_ours` and `mask_ours`: `ransac_fundamental(pts1, pts2, threshold=1.0, iters=3000)` ([sfm.py:157–190](sfm.py#L157-L190)), which internally calls `eight_point()` ([sfm.py:118–143](sfm.py#L118-L143)) and scores with `_sampson_distance()` ([sfm.py:146–154](sfm.py#L146-L154)).
- OpenCV `F_cv` and `mask_cv`: `cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, ransacReprojThreshold=1.0, confidence=0.99)`.

---

### Jaccard overlap of inlier sets

**What it measures.**
The overlap between the two boolean inlier masks (one per implementation) over
the same N input correspondences. A value of 1.0 means both implementations
agree on every point.

**Formula.**
```
Jaccard(A, B) = |A ∩ B| / |A ∪ B|
```
where `A`, `B` are the boolean inlier masks from the two pipelines.

**Why it matters.**
High Jaccard (≥ 0.85) indicates strong concordance: both pipelines identify
essentially the same set of good matches. Low Jaccard would flag a structural
disagreement in inlier classification, pointing to a bug or a very different
RANSAC threshold.

**Pipeline source.**
- Custom inlier mask: `mask_ours` returned by `ransac_fundamental()` ([sfm.py:157–190](sfm.py#L157-L190)).
- OpenCV inlier mask: `mask_cv` returned by `cv2.findFundamentalMat()`, reshaped to a 1-D boolean array.
- Metric computed in evaluate.py: `_jaccard(mask_ours, mask_cv)`.

---

### Frobenius distance (unit-normalised)

**What it measures.**
How similar the two estimated F matrices are, independent of their arbitrary
scale. Both F matrices are first divided by their Frobenius norm before
comparison, so only the direction in matrix space matters.

**Formula.**
```
d_F = ‖F_ours / ‖F_ours‖_F  −  F_cv / ‖F_cv‖_F‖_F
```

**Why it matters.**
F is defined only up to scale, so raw entry-wise comparison is meaningless.
After unit-normalisation, `d_F ≈ 0` means the two implementations agree on the
same epipolar geometry. In practice, `d_F < 0.01` is an excellent result.

**Pipeline source.**
- `F_ours`: output of `ransac_fundamental()` → `eight_point()` ([sfm.py:118–190](sfm.py#L118-L190)).
- `F_cv`: output of `cv2.findFundamentalMat()`.
- Metric computed in evaluate.py: `_frob_dist(F_ours, F_cv)`.

---

### Sampson distance (own inliers and cross-evaluation)

**What it measures.**
The mean and median Sampson distance of each F matrix evaluated on its own
inlier set, plus the cross-evaluation: our F scored on cv's inliers and vice
versa. The cross-evaluation reveals whether one F generalises better to points
the other implementation deemed good.

**Formula.**
```
Sampson(F, x1, x2) = (x2ᵀ F x1)²  /  (‖Fx1‖₁₂² + ‖Fᵀx2‖₁₂²)

Self-eval  : mean Sampson(F_ours, in1_ours, in2_ours)
Cross-eval : mean Sampson(F_ours, in1_cv,   in2_cv)
             mean Sampson(F_cv,   in1_ours, in2_ours)
```

**Why it matters.**
Self-eval scores the fit on the points that were used to estimate F (expected to
be small). Cross-eval is more diagnostic: if our F has low cross-eval on cv's
inliers, it means our F is accurate even on the points cv trusted. A large gap
between self-eval and cross-eval indicates over-fitting to a specific inlier set.

**Pipeline source.**
- Scoring function: `_sampson_distance(F, pts1, pts2)` ([sfm.py:146–154](sfm.py#L146-L154)) — used identically for both `F_ours` and `F_cv` inside evaluate.py.
- Self-eval inputs: `(F_ours, in1_ours, in2_ours)` and `(F_cv, in1_cv, in2_cv)`.
- Cross-eval inputs: `(F_ours, in1_cv, in2_cv)` and `(F_cv, in1_ours, in2_ours)`.
- No additional OpenCV function is called; the same formula is applied to both matrices.

---

## Stage 3 — Essential Matrix E

### Singular values (σ₁, σ₂, σ₃) and ratios

**What it measures.**
The three singular values of the essential matrix after projection onto the
essential-matrix manifold. A theoretically correct E satisfies σ₁ = σ₂ > 0
and σ₃ = 0 (rank-2 with equal non-zero singular values).

**Formula.**
```
E = U diag(σ₁, σ₂, σ₃) Vᵀ   via SVD

After manifold projection:  m = (σ₁ + σ₂)/2
                            E_proj = U diag(m, m, 0) Vᵀ

σ₁/σ₂  should be ≈ 1.0   (how equal the two non-zero singular values are)
σ₃/σ₂  should be ≈ 0.0   (how singular E is)
```

**Why it matters.**
Before projection, raw `E = K₂ᵀ F K₁` may violate the manifold constraint due
to noise in F. The ratio σ₁/σ₂ measures how much correction the projection
applies. If σ₁/σ₂ is far from 1.0 (say > 1.1), F is noisy or K is
miscalibrated.

**Pipeline source.**
- Custom `E_ours`: `essential_from_fundamental(F_ours, K1, K2)` ([sfm.py:232–239](sfm.py#L232-L239)) — computes `K2.T @ F_ours @ K1` then projects to manifold via `(σ₁+σ₂)/2`.
- OpenCV `E_cv`: computed in evaluate.py as `_project_e_to_manifold(K2.T @ F_cv @ K1)`, applying the same `(σ₁+σ₂)/2` projection formula (mirrors [sfm.py:235–238](sfm.py#L235-L238)).
- SVD in both cases: `numpy.linalg.svd`. No dedicated OpenCV function used for E decomposition.

---

### Manifold projection residual

**What it measures.**
How far the raw essential matrix (before projection) is from the essential
matrix manifold. A large residual means F contains significant noise relative
to the camera intrinsics.

**Formula.**
```
residual = ‖E_raw − E_proj‖_F

where E_raw  = K₂ᵀ F K₁
      E_proj = U diag((σ₁+σ₂)/2, (σ₁+σ₂)/2, 0) Vᵀ
```

**Why it matters.**
This is a joint diagnostic of F quality and calibration consistency. The
residual is scale-dependent (it grows with ‖E_raw‖_F), so large absolute
values can result from F being normalised to a large scale — not necessarily
from a poor F estimate. Compare the ratio `residual / ‖E_raw‖_F` for a
scale-invariant view. In the Mesona result, the 3× difference between ours
(0.74) and cv (0.24) is explained by scale: our F is normalised so that
F[2,2]=1, whereas OpenCV uses unit-Frobenius normalisation, giving a smaller
‖E_raw‖_F and therefore a smaller absolute residual.

**Pipeline source.**
- Custom side: `E_raw_ours = K2.T @ F_ours @ K1`; `E_ours = essential_from_fundamental(F_ours, K1, K2)` ([sfm.py:232–239](sfm.py#L232-L239)); residual = `‖E_raw_ours − E_ours‖_F`.
- OpenCV side: `E_raw_cv = K2.T @ F_cv @ K1`; `E_cv = _project_e_to_manifold(E_raw_cv)` (evaluate.py); residual = `‖E_raw_cv − E_cv‖_F`.
- No OpenCV function for the manifold projection itself; both sides use the same NumPy SVD formula.

---

## Stage 4 — Pose (R, t)

### Rotation error (geodesic distance)

**What it measures.**
The angle between the two rotation matrices on SO(3) — the shortest rotation
that maps R_ours to R_cv. Sign ambiguity is handled by testing ±R_cv and taking
the minimum.

**Formula.**
```
θ_R = min over s ∈ {+1, −1}:
         arccos( clip( (tr(R_oursᵀ · s·R_cv) − 1) / 2,  −1, 1) )
```

**Why it matters.**
Rotation error directly quantifies how similar the two pose estimates are.
Errors < 1° are excellent; 1–3° are acceptable for real-world RANSAC without
bundle adjustment. Larger errors typically indicate different inlier sets or a
near-degenerate configuration (pure rotation, low parallax).

**Pipeline source.**
- Custom `R_ours`: `select_pose(candidates, K1, K2, in1_ours, in2_ours)` ([sfm.py:302–326](sfm.py#L302-L326)), which calls `decompose_essential(E_ours)` ([sfm.py:242–256](sfm.py#L242-L256)) to get four (R, t) candidates, then picks the one with the most cheirality-valid points via `_in_front()` ([sfm.py:289–299](sfm.py#L289-L299)).
- OpenCV `R_cv`: `cv2.recoverPose(E_cv, in1_cv.reshape(-1,1,2), in2_cv.reshape(-1,1,2), K1)` — internally triangulates to resolve sign ambiguity.
- Metric computed in evaluate.py: `_rotation_error_deg(R_ours, R_cv)`.

---

### Translation direction error

**What it measures.**
The angle between the two translation vectors as unit vectors. Only direction
is meaningful — scale is unobservable from two views without prior knowledge.
Sign ambiguity is handled by comparing `|cos θ|`.

**Formula.**
```
θ_t = arccos( |t_ours · t_cv| / (‖t_ours‖ · ‖t_cv‖) )
```

**Why it matters.**
A small translation direction error (< 2°) confirms both pipelines decompose
the essential matrix consistently and select the same chirality candidate.
A large error (> 10°) would indicate a sign-selection bug or degenerate geometry.

**Pipeline source.**
- Custom `t_ours`: same `select_pose()` call as rotation — the third column of U from `decompose_essential()` ([sfm.py:255](sfm.py#L255)), sign selected by cheirality.
- OpenCV `t_cv`: second return value of `cv2.recoverPose()` (3×1 column vector, unit length by convention).
- Metric computed in evaluate.py: `_translation_error_deg(t_ours, t_cv)`.

---

## Stage 5 — 3D Point Cloud

### 3D distance (custom DLT vs cv2.triangulatePoints)

**What it measures.**
For each point in the shared inlier set, the Euclidean distance between the 3D
position estimated by our DLT and by `cv2.triangulatePoints`, using the same
projection matrices P₁, P₂.

**Formula.**
```
dist_i = ‖X_ours,i − X_cv,i‖₂

reported: mean, median, 95th-percentile over all shared inlier points
```

**Why it matters.**
Since both methods solve the same linear system (4×4 SVD per point), they should
produce numerically identical results up to floating-point precision
(dist ≈ 10⁻⁶ or less). A non-zero distance would flag a bug in the custom DLT
implementation. The near-zero result (≈ 0.000000) confirms the custom
triangulation is a correct port of the standard algorithm.

**Pipeline source.**
- Custom `X_ours`: `triangulate_dlt(P1, P2, in1_shared, in2_shared)` ([sfm.py:262–286](sfm.py#L262-L286)) — per-point 4×4 SVD, de-homogenise.
- OpenCV `X_cv`: `cv2.triangulatePoints(P1, P2, in1_shared.T, in2_shared.T)` → 4×N homogeneous → divide by fourth row.
- Both use **the same P1, P2** (built from `R_ours, t_ours`) so any non-zero distance is purely algorithmic, not a pose difference.
- Comparison set: `shared_mask = mask_ours & mask_cv` — points that both pipelines classified as inliers.

---

### Reprojection RMSE (cam1 and cam2)

**What it measures.**
After triangulating the 3D points, project them back through P₁ and P₂ and
measure the average pixel distance to the original 2D observations. Reported
for both the custom DLT and cv triangulation results.

**Formula.**
```
π(P, X) = (P [X; 1])₁₂ / (P [X; 1])₃      (perspective division)

RMSE = √( (1/N) Σ ‖π(P, X_i) − x_i‖₂² )
```
where `x_i` is the observed 2D point and `X_i` is the triangulated 3D point.

**Why it matters.**
Linear DLT minimises an algebraic error, not geometric reprojection error.
The gap between Stage 2 Sampson scores (small, e.g. 0.08) and Stage 5
reprojection RMSE (large, e.g. 14 px) reveals this discrepancy. A large RMSE
is expected from DLT alone and motivates iterative refinement (e.g.
Gauss–Newton on reprojection error) or bundle adjustment, which can reduce
RMSE by an order of magnitude. The ratio between cam1 and cam2 RMSE indicates
whether one camera's view is more accurately reconstructed than the other.

**Pipeline source.**
- 3D points (custom): `X_ours` from `triangulate_dlt()` ([sfm.py:262–286](sfm.py#L262-L286)).
- 3D points (OpenCV): `X_cv` from `cv2.triangulatePoints()`.
- Projection matrices: `P1 = K1 @ [I | 0]`, `P2 = K2 @ [R_ours | t_ours]` — identical for both sides.
- Metric computed in evaluate.py: `_reprojection_rmse(P, X3d, pts2d)` applied to `(P1, X_ours, in1_shared)`, `(P2, X_ours, in2_shared)`, `(P1, X_cv, in1_shared)`, `(P2, X_cv, in2_shared)`.

---

## Stage 6 — Internal Metrics (Custom Pipeline Only)

### Symmetric epipolar distance

**What it measures.**
For each inlier correspondence, the average of the point-to-line distances from
`x₂` to the epipolar line `Fx₁` in image 2, and from `x₁` to `Fᵀx₂` in
image 1. Unlike Sampson distance, this is a true Euclidean distance in pixels.

**Formula.**
```
d(x₂, l₂) = |x₂ᵀ l₂| / √(l₂[0]² + l₂[1]²)     where l₂ = F x₁
d(x₁, l₁) = |x₁ᵀ l₁| / √(l₁[0]² + l₁[1]²)     where l₁ = Fᵀ x₂

sym_epi_i = (d(x₂, l₂) + d(x₁, l₁)) / 2
mean over all inliers
```

**Why it matters.**
Sampson distance is a first-order approximation of symmetric epipolar distance.
Reporting both allows verifying the approximation quality. Values < 0.5 px are
excellent; > 1 px suggests F is inaccurate or the inlier threshold is too
generous. The metric is interpretable in absolute pixel units, making it easier
to communicate than Sampson (which is dimensionless after squaring).

**Pipeline source.**
- `F_ours`: from `ransac_fundamental()` ([sfm.py:157–190](sfm.py#L157-L190)).
- Inliers `in1_ours, in2_ours`: `pts1[mask_ours]`, `pts2[mask_ours]`.
- Metric computed in evaluate.py: `_sym_epipolar_dist(F_ours, in1_ours, in2_ours)`.
- Custom-pipeline only — no direct OpenCV equivalent (OpenCV does not expose a symmetric epipolar distance function).

---

### Cheirality survival rate

**What it measures.**
The fraction of triangulated 3D points that are in front of both cameras
(positive depth in both camera frames). Points behind a camera are physically
impossible given the reconstruction and must be discarded.

**Formula.**
```
Camera centre: C = −Rᵀ t
View direction: v = R[2, :]    (third row of R)

in_front(X, R, t) = (X − C) · v > 0

survival = |{X : in_front(X, R1, t1) AND in_front(X, R2, t2)}|
           ─────────────────────────────────────────────────────
           total triangulated points
```

**Why it matters.**
A survival rate < 95% indicates that a significant fraction of inlier
correspondences triangulate to physically impossible positions — often a sign
of degenerate geometry (near-pure rotation, very small baseline) or incorrect
pose selection. A 100% survival rate (Mesona result) is ideal and confirms
the pose selection step correctly identified the unique valid (R, t) among
the four candidates.

**Pipeline source.**
- `pts3d_ours`: triangulated 3D points from `select_pose()` ([sfm.py:302–326](sfm.py#L302-L326)).
- Cheirality test: `_in_front(X, R, t)` ([sfm.py:289–299](sfm.py#L289-L299)) applied for both cameras: `_in_front(pts3d, eye(3), zeros(3))` (cam1) and `_in_front(pts3d, R_ours, t_ours)` (cam2).
- This mirrors the filter in `run()` at [sfm.py:491](sfm.py#L491).
- Custom-pipeline only — `cv2.recoverPose` internally counts cheirality-valid points but does not expose the per-point mask for this metric.

---

### Parallax angle distribution

**What it measures.**
For each triangulated 3D point X, the angle subtended at X between the optical
rays from camera 1 and camera 2. This is equivalent to the triangulation angle
— the angle at the apex of the triangle (C₁, X, C₂).

**Formula.**
```
r₁ = (X − C₁) / ‖X − C₁‖
r₂ = (X − C₂) / ‖X − C₂‖

parallax_i = arccos( clip(r₁ · r₂, −1, 1) )    [in degrees]

reported: mean, median, min, max
```

**Why it matters.**
Parallax angle is the single most important predictor of triangulation quality.
Points with very small parallax (< 1°) have nearly parallel rays — the
intersection point is numerically unstable and the depth is unreliable.
Points with parallax > 20° are well-conditioned. Values in the 5–15° range are
typical for narrow-baseline stereo and give acceptable (but not ideal) depth
accuracy. A narrow distribution of angles (like Mesona's 5.9–8.7° range)
indicates the baseline and scene depth are consistent across the field of view.

**Pipeline source.**
- `pts3d_valid`: cheirality-filtered 3D points (`pts3d_ours[mask_cheirality]`) from the custom pipeline.
- `R_ours, t_ours`: from `select_pose()` ([sfm.py:302–326](sfm.py#L302-L326)).
- Camera centres: `C1 = [0,0,0]` (cam1 = world origin), `C2 = −R_ours.T @ t_ours`.
- Metric computed in evaluate.py: `_parallax_angles_deg(pts3d_valid, R_ours, t_ours)`.
- Custom-pipeline only — no OpenCV equivalent; the computation uses R, t from Stage 4.

---

### Point coverage

**What it measures.**
The end-to-end yield of the pipeline: the fraction of initial SIFT matches
(after ratio test) that survive all stages and appear as valid 3D points in
the final point cloud.

**Formula.**
```
coverage = |pts3d_valid| / N_sift

where pts3d_valid = cheirality-filtered triangulated points
      N_sift      = total matches after Lowe ratio test (Stage 1)
```

**Why it matters.**
Coverage measures the overall efficiency of the pipeline. Losses occur at two
stages: RANSAC inlier rejection (Step 2) and cheirality filtering (Step 5). A
high coverage (e.g. 85%) means the SIFT matches are mostly geometrically
consistent and the pose is correct. Low coverage (< 50%) may signal a
degenerate configuration, an overly strict RANSAC threshold, or a wrong pose
candidate being selected.

**Pipeline source.**
- `N_sift`: total from `sift_correspondence()` ([sfm.py:75–94](sfm.py#L75-L94)).
- `pts3d_valid`: final surviving points after the cheirality mask in `run()` ([sfm.py:491–492](sfm.py#L491-L492)).
- Custom-pipeline only — denominator is the raw SIFT count, so coverage integrates losses from both RANSAC and cheirality filtering across the entire pipeline.

---

## Summary Table

| Stage | Metric | Custom pipeline source | OpenCV function | Healthy range |
|-------|--------|------------------------|-----------------|---------------|
| 1 | Total matches | `sift_correspondence()` [sfm.py:75–94](sfm.py#L75-L94) | `cv2.SIFT_create()` + `cv2.BFMatcher` (shared) | dataset-dependent |
| 2 | Inlier ratio | `ransac_fundamental()` [sfm.py:157–190](sfm.py#L157-L190) | `cv2.findFundamentalMat(..., cv2.FM_RANSAC)` | > 50% |
| 2 | Jaccard overlap | `mask_ours` from above | `mask_cv` from above | > 0.80 |
| 2 | Frobenius dist | `F_ours` from `ransac_fundamental()` | `F_cv` from `findFundamentalMat` | < 0.05 |
| 2 | Sampson (self + cross) | `_sampson_distance()` [sfm.py:146–154](sfm.py#L146-L154) | applied to both F matrices | < 0.5 |
| 3 | σ₁/σ₂, σ₃/σ₂ | `essential_from_fundamental()` [sfm.py:232–239](sfm.py#L232-L239) | same formula applied to `K2.T @ F_cv @ K1` | σ₁/σ₂ ≈ 1, σ₃/σ₂ ≈ 0 |
| 3 | Projection residual | `essential_from_fundamental()` [sfm.py:232–239](sfm.py#L232-L239) | same projection formula | small / `‖E_raw‖_F` |
| 4 | Rotation error | `select_pose()` [sfm.py:302–326](sfm.py#L302-L326) | `cv2.recoverPose(E_cv, ...)` | < 2° |
| 4 | Translation dir. error | `select_pose()` [sfm.py:302–326](sfm.py#L302-L326) | `cv2.recoverPose(E_cv, ...)` | < 5° |
| 5 | 3D distance | `triangulate_dlt()` [sfm.py:262–286](sfm.py#L262-L286) | `cv2.triangulatePoints(P1, P2, ...)` | ≈ 0 |
| 5 | Reprojection RMSE | `triangulate_dlt()` [sfm.py:262–286](sfm.py#L262-L286) | `cv2.triangulatePoints(P1, P2, ...)` | < 1 px (with BA) |
| 6 | Sym. epipolar dist | `F_ours` + `in1/in2_ours`; custom only | — | < 0.5 px |
| 6 | Cheirality survival | `_in_front()` [sfm.py:289–299](sfm.py#L289-L299); custom only | — | > 95% |
| 6 | Parallax angle | `R_ours, t_ours` from `select_pose()`; custom only | — | 5–30° |
| 6 | Coverage | `sift_correspondence()` + `_in_front()`; custom only | — | > 60% |
