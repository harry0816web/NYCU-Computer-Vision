import os
import numpy as np
import cv2
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class SfM_Pipeline:
    def __init__(self, output_base="result"):
        self.output_base = output_base

    def parse_calib(self, path):
        """解析校正檔中的 K1, K2 矩陣 [cite: 8, 16, 31]"""
        with open(path, 'r') as f:
            lines = [l.strip() for l in f.readlines()]
        mats = []
        cur = []
        for line in lines:
            if not line or any(x in line.lower() for x in ["calibration", "camera", "k1", "k2"]):
                if cur:
                    mats.append(np.array(cur, dtype=np.float64))
                    cur = []
                continue
            row = [float(x) for x in line.split()]
            if len(row) == 3: cur.append(row)
        if cur: mats.append(np.array(cur, dtype=np.float64))
        K1, K2 = mats[0], (mats[1] if len(mats) > 1 else mats[0].copy())
        return K1 / K1[2, 2], K2 / K2[2, 2]

    # --- 新增視覺化功能 ---
    def visualize_matches(self, img1, img2, p1, p2, out_dir):
        """儲存特徵匹配預覽圖 [cite: 10, 18, 32]"""
        # 轉換為 DMatch 格式以利 OpenCV 繪製
        matches = [cv2.DMatch(i, i, 0) for i in range(len(p1))]
        kp1 = [cv2.KeyPoint(p[0], p[1], 1) for p in p1]
        kp2 = [cv2.KeyPoint(p[0], p[1], 1) for p in p2]
        
        match_img = cv2.drawMatches(img1, kp1, img2, kp2, matches[:100], None, flags=2)
        cv2.imwrite(os.path.join(out_dir, "step1_matches.png"), match_img)

    def visualize_epipolar_lines(self, img1, img2, p1, p2, F, out_dir):
        """繪製並儲存極線圖 [cite: 12, 20, 36, 56]"""
        def draw_lines(img1, img2, lines, pts1, pts2):
            r, c, _ = img1.shape
            for r, pt1, pt2 in zip(lines, pts1, pts2):
                color = tuple(np.random.randint(0, 255, 3).tolist())
                x0, y0 = map(int, [0, -r[2]/r[1]])
                x1, y1 = map(int, [c, -(r[2]+r[0]*c)/r[1]])
                img1 = cv2.line(img1, (x0, y0), (x1, y1), color, 1)
                img1 = cv2.circle(img1, tuple(pt1.astype(int)), 5, color, -1)
                img2 = cv2.circle(img2, tuple(pt2.astype(int)), 5, color, -1)
            return img1, img2

        lines1 = cv2.computeCorrespondEpilines(p2.reshape(-1, 1, 2), 2, F).reshape(-1, 3)
        img5, _ = draw_lines(img1.copy(), img2.copy(), lines1, p1, p2)
        lines2 = cv2.computeCorrespondEpilines(p1.reshape(-1, 1, 2), 1, F).reshape(-1, 3)
        img3, _ = draw_lines(img2.copy(), img1.copy(), lines2, p2, p1)
        
        cv2.imwrite(os.path.join(out_dir, "step3_epipolar_left.png"), img5)
        cv2.imwrite(os.path.join(out_dir, "step3_epipolar_right.png"), img3)

    def visualize_3d_results(self, pts3d, tri, out_dir, name):
        """繪製 3D 點雲與 Mesh 網格圖 [cite: 41, 61, 94]"""
        # 1. 3D 點雲 Scatter
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(pts3d[:, 0], pts3d[:, 1], pts3d[:, 2], s=1, c='blue')
        ax.set_title(f"3D Point Cloud - {name}")
        plt.savefig(os.path.join(out_dir, "step6_point_cloud.png"))
        plt.close()

        # 2. 3D Mesh (類似 trisurf)
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_trisurf(pts3d[:, 0], pts3d[:, 1], pts3d[:, 2], triangles=tri, cmap='viridis', edgecolor='none')
        ax.set_title(f"3D Mesh Reconstruction - {name}")
        plt.savefig(os.path.join(out_dir, "step7_mesh_plot.png"))
        plt.close()

    # --- 原始核心邏輯 (略作微調以利繪圖) ---
    def run_step1_sift(self, img1, img2):
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(img1, None)
        kp2, des2 = sift.detectAndCompute(img2, None)
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des1, des2, k=2)
        good = [m for m, n in matches if m.distance < 0.75 * n.distance]
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
        return pts1, pts2

    def normalize_points(self, pts):
        """
        步驟 1: 座標正規化
        將點群的質心移至原點，並縮放使其到原點的平均距離為 sqrt(2)
        """
        centroid = np.mean(pts, axis=0)
        shifted_pts = pts - centroid
        
        # 計算平均距離
        mean_dist = np.mean(np.sqrt(np.sum(shifted_pts**2, axis=1)))
        scale = np.sqrt(2) / mean_dist
        
        # 建立變換矩陣 T
        T = np.array([
            [scale, 0, -scale * centroid[0]],
            [0, scale, -scale * centroid[1]],
            [0, 0, 1]
        ])
        
        # 轉換座標 (增加齊次座標項)
        pts_h = np.column_stack((pts, np.ones(len(pts))))
        norm_pts = (T @ pts_h.T).T
        
        return norm_pts[:, :2], T

    def fundamental_matrix_8pt(self, p1, p2):
        """
        步驟 2 & 4: 手動實作 Normalized 8-Point Algorithm
        """
        # A. 正規化
        n1, T1 = self.normalize_points(p1)
        n2, T2 = self.normalize_points(p2)
        
        # B. 建立約束矩陣 A
        # 每列為: [u'u, u'v, u', v'u, v'v, v', u, v, 1]
        u1, v1 = n1[:, 0], n1[:, 1]
        u2, v2 = n2[:, 0], n2[:, 1]
        A = np.column_stack([u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, np.ones_like(u1)])
        
        # C. 透過 SVD 求解 Af = 0
        _, _, Vt = np.linalg.svd(A)
        F = Vt[-1].reshape(3, 3)
        
        # D. 強制 Rank-2 限制 (Singularity Constraint)
        U, S, Vt = np.linalg.svd(F)
        S[2] = 0
        F = U @ np.diag(S) @ Vt
        
        # E. 反正規化 (Denormalization)
        F = T2.T @ F @ T1
        return F / F[2, 2]

    def run_step2_fundamental(self, pts1, pts2):
        """
        整合 RANSAC 與手動 8 點演算法
        """
        # 步驟 3: 使用 OpenCV + RANSAC 取得 Inlier Mask
        F_cv2, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.99)
        inlier_mask = mask.ravel().astype(bool)
        
        # 步驟 4: 僅針對 Inliers 重新執行我們的手動 8 點演算法
        final_F = self.fundamental_matrix_8pt(pts1[inlier_mask], pts2[inlier_mask])
        
        # 步驟 5: 驗證誤差 (Epipolar Error: x'T * F * x)
        # 理想狀態下應接近 0
        p1_h = np.column_stack((pts1[inlier_mask], np.ones(np.sum(inlier_mask))))
        p2_h = np.column_stack((pts2[inlier_mask], np.ones(np.sum(inlier_mask))))
        errors = np.abs(np.sum((p2_h @ final_F) * p1_h, axis=1))
        print(f"平均極線誤差 (Epipolar Error): {np.mean(errors):.6e}")
        
        return final_F, inlier_mask

    def run_step4_essential(self, F, K1, K2):
        E = K2.T @ F @ K1
        U, S, Vt = np.linalg.svd(E)
        m = (S[0] + S[1]) / 2
        E = U @ np.diag([m, m, 0]) @ Vt
        U, _, Vt = np.linalg.svd(E)
        if np.linalg.det(U) < 0: U = -U
        if np.linalg.det(Vt) < 0: Vt = -Vt
        W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        return [(U @ W @ Vt, U[:, 2]), (U @ W @ Vt, -U[:, 2]),
                (U @ W.T @ Vt, U[:, 2]), (U @ W.T @ Vt, -U[:, 2])]

    def run_step5_6_triangulate(self, candidates, K1, K2, pts1, pts2):
        M1 = K1 @ np.eye(3, 4)
        best_pose, max_front, best_X = None, -1, None
        for R, t in candidates:
            M2 = K2 @ np.column_stack((R, t))
            A = []
            X_all = []
            for p1, p2 in zip(pts1, pts2):
                mat_A = np.array([p1[0]*M1[2]-M1[0], p1[1]*M1[2]-M1[1],
                                  p2[0]*M2[2]-M2[0], p2[1]*M2[2]-M2[1]])
                _, _, Vt = np.linalg.svd(mat_A)
                X_h = Vt[-1]
                X_all.append(X_h[:3] / X_h[3])
            X_all = np.array(X_all)
            X_cam2 = (R @ X_all.T).T + t
            front_count = np.sum((X_all[:, 2] > 0) & (X_cam2[:, 2] > 0))
            if front_count > max_front:
                max_front, best_pose, best_X = front_count, (R, t), X_all
        return best_pose, best_X, K2 @ np.column_stack(best_pose)

    def run_step7_export(self, name, pts3d, pts2d, img, M2, out_dir):
        h, w = img.shape[:2]
        obj_p, mtl_p = os.path.join(out_dir, "model.obj"), os.path.join(out_dir, "model.mtl")
        cv2.imwrite(os.path.join(out_dir, "texture.jpg"), img)
        with open(mtl_p, 'w') as f:
            f.write("newmtl Texture\nmap_Kd texture.jpg\n")
        
        tri_obj = Delaunay(pts2d)
        tri = tri_obj.simplices
        with open(obj_p, 'w') as f:
            f.write("mtllib model.mtl\nusemtl Texture\n")
            for v in pts3d: f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for p in pts2d: f.write(f"vt {p[0]/w:.6f} {1-p[1]/h:.6f}\n")
            for a, b, c in tri:
                normal = np.cross(pts3d[b]-pts3d[a], pts3d[c]-pts3d[b])
                if np.dot(M2[2, :3], normal) < 0:
                    f.write(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n")
                else:
                    f.write(f"f {b+1}/{b+1} {a+1}/{a+1} {c+1}/{c+1}\n")
        return tri

    def process(self, name, img1_p, img2_p, calib_p):
        out_path = os.path.join(self.output_base, name)
        os.makedirs(out_path, exist_ok=True)
        K1, K2 = self.parse_calib(calib_p)
        i1, i2 = cv2.imread(img1_p), cv2.imread(img2_p)
        
        # 1. Matches
        p1, p2 = self.run_step1_sift(i1, i2)
        self.visualize_matches(i1, i2, p1, p2, out_path)
        
        # 2. Fundamental & Epipolar lines [cite: 12, 19]
        F, mask = self.run_step2_fundamental(p1, p2)
        in1, in2 = p1[mask], p2[mask]
        self.visualize_epipolar_lines(i1, i2, in1, in2, F, out_path)
        
        # 4, 5, 6. Pose & Triangulation
        candidates = self.run_step4_essential(F, K1, K2)
        (R, t), pts3d, M2 = self.run_step5_6_triangulate(candidates, K1, K2, in1, in2)
        
        # 過濾合法 3D 點
        valid = (pts3d[:, 2] > 0) & (((R @ pts3d.T).T + t)[:, 2] > 0)
        v_pts3d, v_pts2d = pts3d[valid], in2[valid]
        
        # 7. Export OBJ & Visualize Mesh [cite: 60, 74]
        tri = self.run_step7_export(name, v_pts3d, v_pts2d, i2, M2, out_path)
        self.visualize_3d_results(v_pts3d, tri, out_path, name)
        
        print(f"[{name}] 重建與繪圖完成，檔案置於 {out_path}")

if __name__ == "__main__":
    sfm = SfM_Pipeline()
    sfm.process("Mesona", "data/Mesona1.JPG", "data/Mesona2.JPG", "data/Mesona_calib.txt")
    sfm.process("Statue", "data/Statue1.bmp", "data/Statue2.bmp", "data/Statue_calib.txt")
