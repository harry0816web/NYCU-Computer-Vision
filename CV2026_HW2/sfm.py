"""
CV2026 HW2 - Structure from Motion (SfM)

Full 8-step pipeline:
    Step 1: SIFT feature detection + Lowe ratio matching
    Step 2: Normalized 8-point algorithm + RANSAC -> Fundamental matrix F
    Step 3: Visualize interest points and epipolar lines
    Step 4: E = K2^T F K1; decompose E into 4 (R, t) candidates
    Step 5: Cheirality check -> select the unique (R, t)
    Step 6: DLT triangulation -> 3D point cloud
    Step 7: Delaunay triangulation + texture mapping -> .obj / .mtl
    Step 8: Import .obj into Blender for visualization (manual)

Code layout in this file (top to bottom):
    [BLOCK 0] Imports
    [BLOCK 1] I/O helpers            (parse calibration file)
    [BLOCK 2] Step 1                 (SIFT correspondence)
    [BLOCK 3] Step 2                 (Normalized 8-point + RANSAC for F)
    [BLOCK 4] Step 3                 (Draw epipolar lines)
    [BLOCK 5] Step 4                 (F -> E, decompose into 4 (R, t))
    [BLOCK 6] Step 5 + 6             (Triangulate + cheirality select pose)
    [BLOCK 7] Step 7                 (Write textured .obj + .mtl)
    [BLOCK 8] Visualization helpers  (3D scatter, mesh, match preview)
    [BLOCK 9] Orchestration          (run() + CLI entry point)

Usage:
    python sfm.py --dataset mesona
    python sfm.py --dataset statue
    python sfm.py --dataset custom --img1 my_data/a.jpg --img2 my_data/b.jpg \
                  --k1 my_data/K.txt --k2 my_data/K.txt
"""
import argparse
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3D projection)
from scipy.spatial import Delaunay
from scipy.optimize import least_squares


# =============================================================================
# Step 0: I/O helpers
#   Parse calibration files. Get Intrinsic(K) and normalizing with K / K[2,2].
# =============================================================================
def parse_calib(path):
    """Read K1 and K2 from a calibration txt file."""
    with open(path) as f:
        lines = [l.strip() for l in f.readlines()]
    mats, cur = [], []
    for line in lines:
        if not line or line.lower().startswith(("calibration", "camera", "k1", "k2")):
            if cur:
                mats.append(np.array(cur, dtype=np.float64))
                cur = []
            continue
        row = [float(x) for x in line.split()]
        if len(row) == 3:
            cur.append(row)
    if cur:
        mats.append(np.array(cur, dtype=np.float64))
    if len(mats) == 1:
        mats.append(mats[0].copy())
    K1, K2 = mats[0], mats[1]
    # normalize so K[2,2] == 1
    K1 = K1 / K1[2, 2]
    K2 = K2 / K2[2, 2]
    return K1, K2


# =============================================================================
# Step 1: SIFT feature correspondence
#   Detect keypoints + 128-dim descriptors in both images, match them with
#   BFMatcher, then keep only matches that pass Lowe's ratio test
# =============================================================================
def sift_correspondence(img1, img2, ratio=0.75):
    # --- Detect: DoG scale-space keypoints + 128-D HoG descriptors ---
    sift = cv2.SIFT_create()
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # --- Match: brute-force k=2 nearest neighbors in L2 descriptor space ---
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(des1, des2, k=2)

    # --- Filter: Lowe's ratio test (NNDR) to reject ambiguous matches ---
    # distance(best) < 0.75 * distance(second best)
    good = [m for m, n in raw if m.distance < ratio * n.distance]

    # --- Extract corresponding pixel coordinates ---
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    return pts1, pts2, kp1, kp2, good


# =============================================================================
# Step 3: Fundamental matrix
#   Estimate F using the normalized 8-point algo, with RANSAC to reject outliers.
# =============================================================================
def _normalize_points(pts):
    """Translate centroid to origin and scale so mean distance is sqrt(2).

    Normalizing is essential — raw pixel coordinates have very different
    magnitudes (u ~ 1000, 1 in the homogeneous slot), which makes the SVD
    matrix A poorly conditioned. After normalization, all entries are O(1).
    """
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / (d + 1e-12)
    T = np.array([[s, 0, -s * c[0]],
                  [0, s, -s * c[1]],
                  [0, 0, 1]], dtype=np.float64)
    homog = np.hstack([pts, np.ones((len(pts), 1))])
    return (T @ homog.T).T[:, :2], T


def eight_point(pts1, pts2):
    """Normalized 8-point algorithm for F."""
    # 1. normalize both point sets ---
    p1n, T1 = _normalize_points(pts1)
    p2n, T2 = _normalize_points(pts2)

    # 2. build linear system A f = 0, one row per correspondence ---
    # Using Epipolar constraint: x2^T F x1 = 0
    A = np.zeros((len(p1n), 9))
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(p1n, p2n)):
        A[i] = [x2 * x1, x2 * y1, x2,
                y2 * x1, y2 * y1, y2,
                x1,     y1,      1]

    # 3. least-squares solution = right singular vector of smallest sv ---
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)

    # 4. enforce rank-2 (F must have det = 0) by zeroing smallest sv ---
    U, S, Vt = np.linalg.svd(F)
    S[2] = 0
    F = U @ np.diag(S) @ Vt

    # 5. denormalize back to original pixel coords ---
    F = T2.T @ F @ T1
    return F / F[2, 2]


def _sampson_distance(F, pts1, pts2):
    """First-order geometric error — the standard RANSAC scoring metric for F."""
    p1 = np.hstack([pts1, np.ones((len(pts1), 1))])
    p2 = np.hstack([pts2, np.ones((len(pts2), 1))])
    Fp1 = (F @ p1.T).T
    Ftp2 = (F.T @ p2.T).T
    num = np.sum(p2 * Fp1, axis=1) ** 2
    den = Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2
    return num / (den + 1e-12)


def ransac_fundamental(pts1, pts2, threshold=1.0, iters=2000, conf=0.99, seed=0):
    """RANSAC loop around eight_point(): robust to SIFT mismatches."""
    rng = np.random.default_rng(seed)
    n = len(pts1)
    best_inliers = np.zeros(n, dtype=bool)
    best_F = None

    for _ in range(iters):
        # --- Sample 8 correspondences and fit a candidate F ---
        idx = rng.choice(n, 8, replace=False)
        try:
            F = eight_point(pts1[idx], pts2[idx])
        except np.linalg.LinAlgError:
            continue

        # --- Score: Sampson distance < threshold^2 counts as inlier ---
        err = _sampson_distance(F, pts1, pts2)
        inliers = err < threshold ** 2

        # --- Keep the consensus set with the most inliers so far ---
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
            best_F = F
            # Adaptive stop: break once we statistically have enough samples.
            frac = best_inliers.sum() / n
            if frac > 0 and frac < 1:
                needed = np.log(1 - conf) / np.log(1 - frac ** 8 + 1e-12)
                if _ > needed:
                    break

    # --- Refit F using all inliers for a final, more accurate estimate ---
    if best_F is not None and best_inliers.sum() >= 8:
        best_F = eight_point(pts1[best_inliers], pts2[best_inliers])
    return best_F, best_inliers


# =============================================================================
# Step 4: Draw interest points + epipolar lines
# =============================================================================
def draw_epipolar(img1, img2, pts1, pts2, F, seed=0):
    """Draw the epipolar line for every input correspondence in both images."""
    rng = np.random.default_rng(seed)
    out1, out2 = img1.copy(), img2.copy()

    # Epipolar lines: l2 = F x1 on image 2, l1 = F^T x2 on image 1
    lines2 = cv2.computeCorrespondEpilines(
        pts1.reshape(-1, 1, 2), 1, F).reshape(-1, 3)
    lines1 = cv2.computeCorrespondEpilines(
        pts2.reshape(-1, 1, 2), 2, F).reshape(-1, 3)

    # Draw lines and points with matching colors (one colour per correspondence)
    w1, w2 = img1.shape[1], img2.shape[1]
    for (a, b, c), p1, p2, l1 in zip(lines2, pts1, pts2, lines1):
        color = tuple(int(x) for x in rng.integers(0, 255, 3))
        # Line on image 2 (epiline of point p1).
        y0 = int(-c / (b + 1e-12))
        y1 = int(-(c + a * w2) / (b + 1e-12))
        cv2.line(out2, (0, y0), (w2, y1), color, 1)
        cv2.circle(out2, tuple(np.int32(p2)), 5, color, -1)
        # Line on image 1 (epiline of point p2).
        a1, b1, c1 = l1
        y0 = int(-c1 / (b1 + 1e-12))
        y1 = int(-(c1 + a1 * w1) / (b1 + 1e-12))
        cv2.line(out1, (0, y0), (w1, y1), color, 1)
        cv2.circle(out1, tuple(np.int32(p1)), 5, color, -1)
    return out1, out2


# =============================================================================
# Step 5: Essential matrix and its four (R, t) decompositions
# Following page88 to form 4 candidates
# =============================================================================
def essential_from_fundamental(F, K1, K2):
    # With known intrinsics, E = K2^T F K1
    E = K2.T @ F @ K1
    U, S, Vt = np.linalg.svd(E)
    # Singular values of E should be (m, m, 0) ([t]x * R)
    m = (S[0] + S[1]) / 2
    E = U @ np.diag([m, m, 0]) @ Vt
    return E


def decompose_essential(E):
    # --- SVD E = U diag(1,1,0) V^T ---
    U, _, Vt = np.linalg.svd(E)
    # Flip signs so U, V are proper rotations (det = +1).
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    # --- W is the standard 90-deg rotation used in the textbook formula ---
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
    # --- Two rotation candidates, two translation signs -> 4 pose candidates ---
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    t = U[:, 2]
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


# =============================================================================
# Step 6: DLT triangulation and select best pose with most points in front
# =============================================================================
def triangulate_dlt(P1, P2, pts1, pts2):
    """Triangulation (DLT)
    x = w * [x1, y1, 1] = P1 X
    w = p3^T X
     => x1 (p3^T X) = p1^T X
     => x1 (p3^T X) - (p1^T X) = 0
     => (x1 p3^T - p1^T) X = 0
    Similarly for y1, x2, y2.  Each gives a linear constraint on X.
    Stack them into A and take the right singular vector of the smallest sv.
    """
    N = len(pts1)
    X = np.zeros((N, 3))
    for i in range(N):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]
        A = np.vstack([
            x1 * P1[2] - P1[0],
            y1 * P1[2] - P1[1],
            x2 * P2[2] - P2[0],
            y2 * P2[2] - P2[1],
        ])
        _, _, Vt = np.linalg.svd(A)
        Xh = Vt[-1]
        X[i] = Xh[:3] / Xh[3]   # de-homogenize
    return X


def _in_front(X, R, t):
    """
    Camera center: C = -R^T t       (world coords)
    View direction: v =  R(3, :)^T   (3rd row of R, world coords)
    In-front condition: (X - C) . v > 0   (angle < 90 degrees)
    """
    C = -R.T @ t                        # camera center in world frame
    view_dir = R[2, :]                  # R(3,:)^T, 3rd row of R
    cos_sim = (X - C) @ view_dir        # |X-C| |v| cos(theta); since |v|=1,
                                        # sign of this == sign of cos(theta)
    return cos_sim > 0                  # angle < 90 deg -> in front


def select_pose(candidates, K1, K2, pts1, pts2):
    # Set Cam1 as the reference frame: P1 = K1 [I | 0] -> Cam2 = K2 [R | t]
    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    R1, t1 = np.eye(3), np.zeros(3)
    best, best_count, best_pts = None, -1, None

    # Build each of the 4 candidate poses of Cam2 and count front-of-camera points
    for R, t in candidates:
        P2 = K2 @ np.hstack([R, t.reshape(3, 1)])
        X = triangulate_dlt(P1, P2, pts1, pts2)

        # Use angle to check in_front points
        in_front1 = _in_front(X, R1, t1)
        in_front2 = _in_front(X, R, t)

        count = int(np.sum(in_front1 & in_front2))
        if count > best_count:
            best_count = count
            best = (R, t)
            best_pts = X

    # Rebuild P2 with best pose
    R, t = best
    P2 = K2 @ np.hstack([R, t.reshape(3, 1)])
    return R, t, best_pts, P1, P2, best_count


# =============================================================================
# Step 6.5: Bundle Adjustment
#   Jointly refine the cam2 pose (R, t) AND every 3D point so that the sum of
#   squared reprojection errors in BOTH cameras is minimised. Cam1 stays fixed
#   at [I | 0] (world origin); R is parametrised as a 3-DOF Rodrigues vector
#   for unconstrained least-squares (Levenberg-Marquardt via scipy).
# =============================================================================
def _reproj_rmse(P, X, pts2d):
    """Reprojection RMSE in pixels of points X (N,3) under camera P (3,4)."""
    Xh = np.hstack([X, np.ones((len(X), 1))])
    proj = (P @ Xh.T).T
    proj2d = proj[:, :2] / (proj[:, 2:3] + 1e-12)
    err = np.linalg.norm(proj2d - pts2d, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def bundle_adjustment(K1, K2, R_init, t_init, pts3d, in1, in2, max_nfev=500):
    """Two-view bundle adjustment.

    Parameters being optimised:
        rvec  (3,)    — Rodrigues vector for cam2 rotation
        tvec  (3,)    — cam2 translation
        X     (N, 3)  — 3D point positions
    Total free parameters: 6 + 3N
    Residuals (per iteration): 4N (2-D reprojection error in cam1 + cam2).

    Returns refined (R, t, X). Cam1 is held fixed at [I | 0].
    """
    N = len(pts3d)
    if N < 6:
        # Too few points to constrain the optimisation — return inputs unchanged.
        return R_init, t_init, pts3d

    # Pack initial state into a flat vector for least_squares.
    rvec0, _ = cv2.Rodrigues(R_init)
    x0 = np.concatenate([rvec0.ravel(), t_init.ravel(), pts3d.ravel()])

    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])

    def residuals(params):
        rvec = params[:3]
        tvec = params[3:6]
        X = params[6:].reshape(N, 3)

        R, _ = cv2.Rodrigues(rvec)
        P2 = K2 @ np.hstack([R, tvec.reshape(3, 1)])

        Xh = np.hstack([X, np.ones((N, 1))])
        p1h = (P1 @ Xh.T).T                    # N×3 (homogeneous img1 coords)
        p1 = p1h[:, :2] / (p1h[:, 2:3] + 1e-12)
        p2h = (P2 @ Xh.T).T                    # N×3 (homogeneous img2 coords)
        p2 = p2h[:, :2] / (p2h[:, 2:3] + 1e-12)

        # Stack residuals: [cam1 errors..., cam2 errors...]
        return np.concatenate([(p1 - in1).ravel(), (p2 - in2).ravel()])

    result = least_squares(
        residuals, x0, method="lm", max_nfev=max_nfev,
        ftol=1e-8, xtol=1e-8, gtol=1e-8)

    rvec_opt = result.x[:3]
    t_opt = result.x[3:6]
    X_opt = result.x[6:].reshape(N, 3)
    R_opt, _ = cv2.Rodrigues(rvec_opt)
    return R_opt, t_opt, X_opt


# =============================================================================
# Step 7: Textured 3D model (.obj + .mtl)
#   Python port of the provided obj_main.m / CheckVisible.m.  Delaunay-
#   triangulate the 2D texture points, emit vertices (v), texture coords (vt),
#   and faces (f i/i j/j k/k); a sidecar .mtl points at the source image.
# =============================================================================
def _triangle_visible(M, P1, P2, P3):
    """Back-face check: triangle faces camera iff dot(cam_dir, normal) < 0.

    Direct Python port of CheckVisible.m.  Flips the winding order when the
    triangle points away, so the texture is always rendered on the correct
    side.
    """
    normal = np.cross(P2 - P1, P3 - P2)
    cam_dir = M[2, :3]
    return np.dot(cam_dir, normal) < 0


def write_textured_obj(pts3d, pts2d_tex, tex_image_path, projection, out_dir,
                       im_index=1):
    """Delaunay-triangulate the 2D texture points, then emit .obj + .mtl."""
    # --- Prepare paths + copy the texture image next to the .obj ---
    os.makedirs(out_dir, exist_ok=True)
    basename = f"model{im_index}"
    obj_path = os.path.join(out_dir, f"{basename}.obj")
    mtl_path = os.path.join(out_dir, f"{basename}.mtl")
    tex_name = os.path.basename(tex_image_path)
    tex_out = os.path.join(out_dir, tex_name)
    if os.path.abspath(tex_image_path) != os.path.abspath(tex_out):
        img = cv2.imread(tex_image_path)
        cv2.imwrite(tex_out, img)
    else:
        img = cv2.imread(tex_image_path)
    h, w = img.shape[:2]

    # --- Build triangle topology in the 2D image plane (same connectivity in 3D) ---
    tri = Delaunay(pts2d_tex).simplices

    # --- Write .obj: vertices (v), UV coords (vt), faces (f) ---
    with open(obj_path, "w") as f:
        f.write("# obj file\n")
        f.write(f"mtllib {basename}.mtl\n\n")
        f.write("usemtl Texture\n")
        # Vertex block (v). Direct port of obj_main.m line 29:
        #   fprintf(fid, 'v %f %f %f\n', P(i,1), P(i,2), P(i,3));
        for P in pts3d:
            f.write(f"v {P[0]:.6f} {P[1]:.6f} {P[2]:.6f}\n")
        f.write("\n\n\n")
        # Texture-coord block (vt). OBJ UV origin is bottom-left, so flip v.
        for uv in pts2d_tex:
            u = uv[0] / w
            v = 1 - uv[1] / h
            f.write(f"vt {u:.6f} {v:.6f}\n")
        f.write("\n\n\n")
        # Face block (f) with per-face winding correction.
        for a, b, c in tri:
            if _triangle_visible(projection, pts3d[a], pts3d[b], pts3d[c]):
                i1, i2, i3 = a + 1, b + 1, c + 1
            else:
                i1, i2, i3 = b + 1, a + 1, c + 1
            f.write(f"f {i1}/{i1} {i2}/{i2} {i3}/{i3}\n")

    # --- Write .mtl: a single material pointing at the texture image ---
    with open(mtl_path, "w") as f:
        f.write("# MTL file\n")
        f.write("newmtl Texture\n")
        f.write("Ka 1 1 1\nKd 1 1 1\nKs 1 1 1\n")
        f.write(f"map_Kd {tex_name}\n")

    return obj_path, mtl_path, tri


# =============================================================================
# Visualization helpers
# =============================================================================
def plot_3d(points, out_path, title="3D point cloud"):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=4)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_mesh(points, tri, out_path, title="Delaunay mesh"):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(points[:, 0], points[:, 1], points[:, 2],
                    triangles=tri, linewidth=0.2, antialiased=True, alpha=0.7)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_match_image(img1, img2, pts1, pts2, out_path):
    kp1 = [cv2.KeyPoint(float(p[0]), float(p[1]), 5) for p in pts1]
    kp2 = [cv2.KeyPoint(float(p[0]), float(p[1]), 5) for p in pts2]
    matches = [cv2.DMatch(i, i, 0) for i in range(len(kp1))]
    out = cv2.drawMatches(img1, kp1, img2, kp2, matches, None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(out_path, out)


# =============================================================================
# CLI
# =============================================================================
DATASETS = {
    "mesona": dict(img1="data/Mesona1.JPG", img2="data/Mesona2.JPG",
                   calib="data/Mesona_calib.txt"),
    "statue": dict(img1="data/Statue1.bmp", img2="data/Statue2.bmp",
                   calib="data/Statue_calib.txt"),
}


def run(img1_path, img2_path, K1, K2, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if img1 is None or img2 is None:
        raise FileNotFoundError(f"Could not read {img1_path} or {img2_path}")

    # ----- Step 1: SIFT + ratio test -----
    print(f"[{tag}] Step 1: SIFT feature matching")
    pts1, pts2, _, _, _ = sift_correspondence(img1, img2)
    print(f"  raw good matches: {len(pts1)}")
    save_match_image(img1, img2, pts1, pts2,
                     os.path.join(out_dir, "01_matches.png"))

    # ----- Step 2: RANSAC + normalized 8-point -> F -----
    print(f"[{tag}] Step 2: RANSAC + normalized 8-point -> F")
    F, inliers = ransac_fundamental(pts1, pts2, threshold=1.0, iters=3000)
    print(f"  inliers: {inliers.sum()} / {len(pts1)}")
    in1, in2 = pts1[inliers], pts2[inliers]
    np.savetxt(os.path.join(out_dir, "F.txt"), F)

    # ----- Step 3: epipolar-line visualization -----
    print(f"[{tag}] Step 3: epipolar line visualization")
    ep1, ep2 = draw_epipolar(img1, img2, in1, in2, F)
    cv2.imwrite(os.path.join(out_dir, "03_epipolar_img1.png"), ep1)
    cv2.imwrite(os.path.join(out_dir, "03_epipolar_img2.png"), ep2)

    # ----- Step 4: F -> E -> 4 (R, t) candidates -----
    print(f"[{tag}] Step 4: E from F, decompose into 4 (R,t)")
    E = essential_from_fundamental(F, K1, K2)
    np.savetxt(os.path.join(out_dir, "E.txt"), E)
    candidates = decompose_essential(E)

    # ----- Step 5 + 6: cheirality check + DLT triangulation -----
    print(f"[{tag}] Step 5/6: cheirality check + triangulation")
    R, t, pts3d, P1, P2, n_front = select_pose(candidates, K1, K2, in1, in2)
    print(f"  points in front of both cameras: {n_front} / {len(in1)}")
    np.savetxt(os.path.join(out_dir, "R.txt"), R)
    np.savetxt(os.path.join(out_dir, "t.txt"), t)

    # Keep only cheirality-valid points for export — same angle-based test
    # as select_pose: (X - C) . R(3,:)^T > 0 for both cameras.
    mask = _in_front(pts3d, np.eye(3), np.zeros(3)) & _in_front(pts3d, R, t)
    pts3d_valid = pts3d[mask]
    in1_valid = in1[mask]
    tex_pts = in2[mask]  # use image-2 coords as texture UVs (= cam2 observations)

    # ----- Bundle Adjustment: refine R, t, and 3D points jointly -----
    print(f"[{tag}] Step 6.5: Bundle Adjustment")
    rmse_before_c1 = _reproj_rmse(P1, pts3d_valid, in1_valid)
    rmse_before_c2 = _reproj_rmse(P2, pts3d_valid, tex_pts)
    print(f"  Reproj RMSE before BA  cam1 / cam2 : "
          f"{rmse_before_c1:.4f} px / {rmse_before_c2:.4f} px")

    R, t, pts3d_valid = bundle_adjustment(
        K1, K2, R, t, pts3d_valid, in1_valid, tex_pts)
    P2 = K2 @ np.hstack([R, t.reshape(3, 1)])  # rebuild with refined pose

    rmse_after_c1 = _reproj_rmse(P1, pts3d_valid, in1_valid)
    rmse_after_c2 = _reproj_rmse(P2, pts3d_valid, tex_pts)
    print(f"  Reproj RMSE after  BA  cam1 / cam2 : "
          f"{rmse_after_c1:.4f} px / {rmse_after_c2:.4f} px")
    print(f"  Improvement            cam1 / cam2 : "
          f"{rmse_before_c1/max(rmse_after_c1,1e-12):.2f}x / "
          f"{rmse_before_c2/max(rmse_after_c2,1e-12):.2f}x")

    # Persist refined pose (overwrites the pre-BA save)
    np.savetxt(os.path.join(out_dir, "R.txt"), R)
    np.savetxt(os.path.join(out_dir, "t.txt"), t)

    plot_3d(pts3d_valid, os.path.join(out_dir, "06_pointcloud.png"),
            title=f"{tag} 3D point cloud")
    np.savetxt(os.path.join(out_dir, "points3d.txt"), pts3d_valid)

    # ----- Step 7: textured .obj / .mtl -----
    print(f"[{tag}] Step 7: textured .obj/.mtl")
    obj_path, mtl_path, tri = write_textured_obj(
        pts3d_valid, tex_pts, img2_path, P2, out_dir, im_index=2)
    plot_mesh(pts3d_valid, tri,
              os.path.join(out_dir, "07_mesh.png"),
              title=f"{tag} Delaunay mesh")
    print(f"  wrote {obj_path}")
    print(f"  wrote {mtl_path}")

    # ----- Step 8: (manual) import the .obj into Blender -----
    print(f"[{tag}] done. Outputs in {out_dir}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS.keys()) + ["custom", "all"],
                    default="all")
    ap.add_argument("--img1"); ap.add_argument("--img2")
    ap.add_argument("--k1"); ap.add_argument("--k2")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))

    if args.dataset == "custom":
        if not (args.img1 and args.img2 and args.k1):
            ap.error("--dataset custom requires --img1, --img2, --k1 (and optional --k2)")
        K1, K2 = parse_calib(args.k1)
        if args.k2:
            K1b, K2b = parse_calib(args.k2)
            K2 = K2b  # allow a separate file for cam2
        run(args.img1, args.img2, K1, K2,
            os.path.join(here, args.out, "custom"), "custom")
        return

    targets = DATASETS.keys() if args.dataset == "all" else [args.dataset]
    for name in targets:
        d = DATASETS[name]
        K1, K2 = parse_calib(os.path.join(here, d["calib"]))
        run(os.path.join(here, d["img1"]),
            os.path.join(here, d["img2"]),
            K1, K2,
            os.path.join(here, args.out, name),
            name)


if __name__ == "__main__":
    main()
