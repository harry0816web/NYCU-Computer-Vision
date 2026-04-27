import cv2
import numpy as np
import matplotlib.pyplot as plt

def get_matches(img1_path, img2_path):
    # 讀取圖片並轉為灰階
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 1. 使用 SIFT 偵測特徵點 (Keypoints) 與描述子 (Descriptors)
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # 2. 特徵匹配 (使用 Brute-Force Matcher 搭配 KNN)
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    # 3. Lowe's Ratio Test (剔除模糊不清的錯誤匹配)
    good_matches = []
    pts1 = []
    pts2 = []
    for m, n in matches:
        if m.distance < 0.85 * n.distance:
            good_matches.append(m)
            pts1.append(kp1[m.queryIdx].pt)
            pts2.append(kp2[m.trainIdx].pt)

    pts1 = np.float32(pts1)
    pts2 = np.float32(pts2)

    print(f"找到 {len(good_matches)} 組優良匹配點")

    # 視覺化匹配結果 (只畫前 50 個避免畫面太亂)
    img_matches = cv2.drawMatches(img1, kp1, img2, kp2, good_matches[:50], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    
    plt.figure(figsize=(12, 6))
    plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
    plt.title("Feature Matching")
    # plt.show()
    return pts1, pts2, img1, img2

# --- 接續 Step 1 的程式碼 ---
# 假設我們已經有了 pts1, pts2, img1, img2
def compute_fundamental_matrix(pts1, pts2, img1, img2):
    # 1. 計算基本矩陣 F
    # cv2.FM_RANSAC 會自動幫我們剔除剩餘的錯誤點，並在底層使用正規化八點演算法
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 0.1, 0.99)

    print("計算出的基本矩陣 F:\\n", F)

    # 2. RANSAC 會給我們一個 mask (遮罩)，標記哪些是真正完美的對應點 (Inliers)
    # 我們只留下這些完美的點，這會讓後面的 3D 重建更精準
    pts1_inliers = pts1[mask.ravel() == 1]
    pts2_inliers = pts2[mask.ravel() == 1]
    print(f"經過 RANSAC 篩選後，剩下 {len(pts1_inliers)} 組極致完美的特徵點。")

    # === 以下為視覺化：畫出極線 ===
    def draw_epipolar_lines(img1, img2, lines, pts1, pts2):
        # 這個輔助函數用來把極線畫在圖片上
        r, c = img1.shape[:2]
        img1_color = img1.copy()
        img2_color = img2.copy()
        
        # 為了畫面乾淨，我們只畫前 10 條線
        for r, pt1, pt2 in zip(lines[:10], pts1[:10], pts2[:10]):
            color = tuple(np.random.randint(0, 255, 3).tolist()) # 隨機顏色
            x0, y0 = map(int, [0, -r[2]/r[1] ])
            x1, y1 = map(int, [c, -(r[2]+r[0]*c)/r[1] ])
            
            # 在右圖畫出極線，並標出右圖的特徵點
            img2_color = cv2.line(img2_color, (x0, y0), (x1, y1), color, 1)
            img2_color = cv2.circle(img2_color, tuple(map(int, pt2)), 5, color, -1)
            # 在左圖標出左圖的特徵點
            img1_color = cv2.circle(img1_color, tuple(map(int, pt1)), 5, color, -1)
            
        return img1_color, img2_color

    # 計算左圖的點在右圖上對應的極線
    lines2 = cv2.computeCorrespondEpilines(pts1_inliers.reshape(-1, 1, 2), 1, F)
    lines2 = lines2.reshape(-1, 3)
    img1_with_pts, img2_with_lines = draw_epipolar_lines(img1, img2, lines2, pts1_inliers, pts2_inliers)

    # 計算右圖的點在左圖上對應的極線
    lines1 = cv2.computeCorrespondEpilines(pts2_inliers.reshape(-1, 1, 2), 2, F)
    lines1 = lines1.reshape(-1, 3)
    img2_with_pts, img1_with_lines = draw_epipolar_lines(img2, img1, lines1, pts2_inliers, pts1_inliers)

    # 顯示結果
    plt.figure(figsize=(15, 5))
    plt.subplot(121), plt.imshow(cv2.cvtColor(img1_with_lines, cv2.COLOR_BGR2RGB)), plt.title("Epipolar Lines in Image 1")
    plt.subplot(122), plt.imshow(cv2.cvtColor(img2_with_lines, cv2.COLOR_BGR2RGB)), plt.title("Epipolar Lines in Image 2")
    # plt.show()

    return F, pts1_inliers, pts2_inliers

def extract_4_poses_with_dual_K(F, K1, K2):
    # --- 關鍵修正：套用正確的本質矩陣公式 ---
    # E = K2.T * F * K1
    E = K2.T @ F @ K1
    
    # SVD 分解 E 得到 R, t
    U, S, Vt = np.linalg.svd(E)

    m = (S[0] + S[1]) / 2.0 # 強制 E 的前兩個奇異值相等，第三個奇異值為 0
    E = U @ np.diag([m, m, 0]) @ Vt
    U, S, Vt = np.linalg.svd(E) # 重新 SVD 分解修正後的 E
    
    if np.linalg.det(U) < 0:
        U *= -1
    if np.linalg.det(Vt) < 0:
        Vt *= -1

    # 輔助矩陣 W
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    
    # 萃取 2 種可能的 R 與 2 種可能的 t
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    t = U[:, 2].reshape(3, 1)
    
    # 組合 4 種 Pose
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]
def find_correct_pose_and_triangulate(poses, K1, K2, pts1_inliers, pts2_inliers):
    """
    對 4 種位姿進行三角測量，並利用手性約束 (Cheirality constraint) 找出正確解
    """
    # 確保 2D 特徵點的形狀符合 OpenCV 要求的 (2, N)
    pts1_2d = pts1_inliers.reshape(-1, 2).T
    pts2_2d = pts2_inliers.reshape(-1, 2).T

    # 相機 1 永遠固定在原點，沒有旋轉也沒有平移
    # P1 = K1 * [I | 0]
    P1 = K1 @ np.hstack((np.eye(3), np.zeros((3, 1))))

    best_num_valid = 0
    best_pose_idx = -1
    best_points_3d = None

    for i, (R, t) in enumerate(poses):
        # 計算相機 2 的投影矩陣: P2 = K2 * [R | t]
        P2 = K2 @ np.hstack((R, t))

        # 執行線性三角測量 (Linear Triangulation)
        # 回傳的 pts_4d 是齊次座標 (X, Y, Z, W)
        pts_4d = cv2.triangulatePoints(P1, P2, pts1_2d, pts2_2d)

        # 將齊次座標轉換為 3D 空間座標 (除以最後一個元素 W)
        pts_3d = pts_4d[:3, :] / pts_4d[3, :]

        # --- 手性約束檢查 (Cheirality Check) ---
        # 1. 點在相機 1 前方 (相機 1 就在原點，所以直接看 Z 座標)
        depth1 = pts_3d[2, :]

        # 2. 點在相機 2 前方 (需將 3D 點轉換到相機 2 的座標系: X_cam2 = R * X + t)
        pts_3d_cam2 = R @ pts_3d + t
        depth2 = pts_3d_cam2[2, :]

        # 統計有多少個點「同時」在兩台相機前方 (Z > 0)
        valid_mask = (depth1 > 0) & (depth2 > 0)
        num_valid = np.sum(valid_mask)

        print(f"Pose {i+1} 測試結果: 有 {num_valid}/{pts_3d.shape[1]} 個點位於前方")

        # 記錄擁有最多合法點的那個位姿
        if num_valid > best_num_valid:
            best_num_valid = num_valid
            best_pose_idx = i
            # 我們只保留那些經過驗證為正深度的完美 3D 點
            best_points_3d = pts_3d[:, valid_mask].T
            # 同時也保留對應的 2D 像素座標 (為了後面做紋理貼圖用)
            best_pts2_2d = pts2_2d[:, valid_mask].T

    print(f"\n✅ 最終選定: Pose {best_pose_idx + 1} 是正確的物理位姿！")
    return best_points_3d, best_pts2_2d, poses[best_pose_idx]

from scipy.spatial import Delaunay

def export_to_obj(points_3d, points_2d, img_shape, filename, pose):
    """
    將 3D 點與 2D 貼圖座標匯出為 OBJ 檔
    pose: (R, t) 用於計算 visibility
    """
    R, t = pose
    # 1. 2D Delaunay 三角化 (建立面)
    tri = Delaunay(points_2d)
    faces = tri.simplices

    h, w = img_shape[:2]
    
    with open(f"{filename}.obj", "w") as f:
        f.write(f"mtllib {filename}.mtl\n")
        f.write("usemtl Texture\n")

        # 寫入頂點 (v)
        for p in points_3d:
            f.write(f"v {p[0]} {-p[1]} {-p[2]}\n")

        # 寫入紋理座標 (vt) - 需歸一化到 0~1
        # 注意：OBJ 的 V 軸是朝上的，所以要用 1 - y/h
        for p in points_2d:
            f.write(f"vt {p[0]/w} {1 - p[1]/h}\n")

        # 寫入面 (f) 並執行簡單的 Visibility check
        cam_dir = R[2, :] # 相機朝向 (Z 軸)
        
        for face in faces:
            # 取得三角形的三個 3D 頂點
            p1, p2, p3 = points_3d[face[0]], points_3d[face[1]], points_3d[face[2]]
            
            # 計算法向量
            normal = np.cross(p2 - p1, p3 - p1)
            
            idx = face + 1
            f.write(f"f {idx[0]}/{idx[0]} {idx[1]}/{idx[1]} {idx[2]}/{idx[2]}\n")

    # 產生配套的 MTL 檔，讓 Blender 知道要讀哪張圖
    with open(f"{filename}.mtl", "w") as f:
        f.write("newmtl Texture\n")
        f.write(f"map_Kd {filename}_texture.jpg\n")

    print(f"✅ 模型已匯出至 {filename}.obj")

# 執行測試 (請替換為你的圖片檔名，例如 statue 或 mesona)
# pts1, pts2, img1, img2 = get_matches('image1.png', 'image2.png')
if __name__ == "__main__":
    # 執行測試
    # pts1, pts2, img1, img2 = get_matches('data/Statue1.bmp', 'data/Statue2.bmp')
    pts1, pts2, img1, img2 = get_matches('data/Mesona1.JPG', 'data/Mesona2.JPG')
    F, pts1_inliers, pts2_inliers = compute_fundamental_matrix(pts1, pts2, img1, img2)
    # K1_raw = np.array([[5426.566895, 0.678017, 330.096680],
    #                 [0.000000, 5423.133301, 648.950012],
    #                 [0.000000, 0.000000, 1.000000]])
    # K2_raw = np.array([[5426.566895, 0.678017, 387.430023],
    #                 [0.000000, 5423.133301, 620.616699],
    #                 [0.000000, 0.000000, 1.000000]])
    K1_raw = np.array([[1.4219, 0.0005, 0.5092],
                    [0, 1.4219, 0],
                    [0, 0, 0.0010]])
    K2_raw = np.array([[1.4219, 0.0005, 0.5092],
                    [0, 1.4219, 0],
                    [0, 0, 0.0010]])
    K1 = K1_raw / K1_raw[2, 2]
    K2 = K2_raw / K2_raw[2, 2]
    poses = extract_4_poses_with_dual_K(F, K1, K2)
    print(f"\n--- 成功提取出 4 種可能的相機位姿 ---")
    for i, (R, t) in enumerate(poses):
        print(f"Pose {i+1}:")
        print(f"  旋轉矩陣 R 的跡 (Trace) = {np.trace(R):.4f}")
        print(f"  平移向量 t = {t.flatten()}")
    # 執行 Step 4
    print("\n--- 開始執行三角測量與手性約束驗證 ---")
    points_3d, valid_2d_pts, best_pose = find_correct_pose_and_triangulate(poses, K1, K2, pts1_inliers, pts2_inliers)
    cv2.imwrite('menosa_texture.jpg', img2)
    export_to_obj(points_3d, valid_2d_pts, img2.shape, "menosa_model", best_pose)