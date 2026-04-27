import os
import numpy as np
import cv2
import glob
import matplotlib.pyplot as plt
import camera_calibration_show_extrinsics as show
from PIL import Image
# prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
# (8,6) is for the given testing images.
# If you use the another data (e.g. pictures you take by your smartphone), 
# you need to set the corresponding numbers.
corner_x = 10
corner_y = 7
objp = np.zeros((corner_x*corner_y,3), np.float32)
objp[:,:2] = np.mgrid[0:corner_x, 0:corner_y].T.reshape(-1,2)

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d points in real world space
imgpoints = [] # 2d points in image plane.

# Make a list of calibration images
# images = glob.glob('data/*.jpg')
images = glob.glob('ours-data/*.JPG')

# Step through the list and search for chessboard corners
print('Start finding chessboard corners...')
for idx, fname in enumerate(images):
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plt.imshow(gray)

    #Find the chessboard corners
    print('find the chessboard corners of',fname)
    ret, corners = cv2.findChessboardCorners(gray, (corner_x,corner_y), None)

    # If found, add object points, image points
    if ret == True:
        objpoints.append(objp)
        imgpoints.append(corners)

        # Draw and display the corners
        cv2.drawChessboardCorners(img, (corner_x,corner_y), corners, ret)
        plt.imshow(img)


#######################################################################################################
#                                Homework 1 Camera Calibration                                        #
#               You need to implement camera calibration(02-camera p.76-80) here.                     #
#   DO NOT use the function directly, you need to write your own calibration function from scratch.   #
#                                          H I N T                                                    #
#                        1.Use the points in each images to find Hi                                   #
#                        2.Use Hi to find out the intrinsic matrix K                                  #
#                        3.Find out the extrensics matrix of each images.                             #
#######################################################################################################
print('Camera calibration...')
img_size = img[0].shape
# You need to comment these functions and write your calibration function from scratch.
# Notice that rvecs is rotation vector, not the rotation matrix, and tvecs is translation vector.
# In practice, you'll derive extrinsics matrixes directly. The shape must be [pts_num,3,4], and use them to plot.
# ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_size,None,None)
# Vr = np.array(rvecs)
# Tr = np.array(tvecs)
# extrinsics = np.concatenate((Vr, Tr), axis=1).reshape(-1,6)
"""
Write your code here
"""
def compute_homography_svd(pts_src, pts_dst):
    """
    Compute homography H (3x3) such that pts_dst ~ H * pts_src
    using the Direct Linear Transform (DLT) with SVD and isotropic normalization.
    pts_src: (N, 2) source points (world)
    pts_dst: (N, 2) destination points (image)
    """
    N = pts_src.shape[0]

    # --- isotropic normalization for numerical stability ---
    def norm_matrix(pts):
        mean = pts.mean(axis=0)
        scale = np.sqrt(2) / np.std(pts - mean)
        T = np.array([
            [scale, 0,     -scale * mean[0]],
            [0,     scale, -scale * mean[1]],
            [0,     0,      1              ]
        ])
        return T

    T_src = norm_matrix(pts_src)
    T_dst = norm_matrix(pts_dst)

    pts_src_h = np.hstack([pts_src, np.ones((N, 1))])  # (N, 3)
    pts_dst_h = np.hstack([pts_dst, np.ones((N, 1))])

    ps = (T_src @ pts_src_h.T).T  # normalized source
    pd = (T_dst @ pts_dst_h.T).T  # normalized destination

    # --- build 2N x 9 matrix A ---
    A = []
    for i in range(N):
        X, Y = ps[i, 0], ps[i, 1]
        u, v = pd[i, 0], pd[i, 1]
        A.append([ X,  Y,  1,  0,  0,  0, -u*X, -u*Y, -u])
        A.append([ 0,  0,  0,  X,  Y,  1, -v*X, -v*Y, -v])
    A = np.array(A)

    # --- solve Ah = 0 via SVD: h = last row of V^T ---
    _, _, Vt = np.linalg.svd(A)
    H_norm = Vt[-1].reshape(3, 3)

    # --- denormalize: H = T_dst^{-1} @ H_norm @ T_src ---
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    H = H / H[2, 2]
    return H

H_list = []
for i in range(len(objpoints)):
    # ignore the z-axis (2D calibration)
    pts_obj = objpoints[i][:, :2]
    pts_img = imgpoints[i].reshape(-1, 2)
    # calculate Homography matrix via SVD (DLT)
    H = compute_homography_svd(pts_obj, pts_img)
    H_list.append(H)

# ==========================================
# Step 2: use Hi to build V matrix, solve b and then get B, finally use Cholesky to get K
# ==========================================
def v_pq(p, q, H):
    return np.array([
        H[0, p]*H[0, q],
        H[0, p]*H[1, q] + H[1, p]*H[0, q],
        H[1, p]*H[1, q],
        H[2, p]*H[0, q] + H[0, p]*H[2, q],
        H[2, p]*H[1, q] + H[1, p]*H[2, q],
        H[2, p]*H[2, q]
    ])

V = []
for H in H_list:
    # use 2 constraints (orthogonal, ||r1|| = ||r2|| = 1) from each image to build V matrix
    v12 = v_pq(0, 1, H)
    v11 = v_pq(0, 0, H)
    v22 = v_pq(1, 1, H)
    V.append(v12)
    V.append(v11 - v22)
V = np.array(V)

# Solve argmin(b) for Vb = 0 with SVD
U, S, Vt = np.linalg.svd(V)
b = Vt[-1]

# if b satisfies Vb = 0, then -b also satisfies V(-b) = 0
# ensure K[0,0]((sx/f)^2) > 0 to avoid ambiguity
if b[0] < 0:
    b = -b

# rebuild symmetric matrix B
B = np.array([
    [b[0], b[1], b[3]],
    [b[1], b[2], b[4]],
    [b[3], b[4], b[5]]
])

# 使用 Cholesky 分解找出 K
# 數學關係為: B = K^{-T} * K^{-1}
# Cholesky 分解會得到下三角矩陣 L 使得 B = L * L^T
# 因此 L = K^{-T} => K = (L^T)^{-1}
L = np.linalg.cholesky(B)
K = np.linalg.inv(L.T)

# normalize K to ensure K[2,2] = 1
K = K / K[2, 2]
mtx = K

# ==========================================
# Step 3: get Extrinsics [R|t] from K and Hi
# ==========================================
extrinsics_list = []
K_inv = np.linalg.inv(K)

for H in H_list:
    h0 = H[:, 0]
    h1 = H[:, 1]
    h2 = H[:, 2]
    
    # scale factor lambda (||r1|| = ||r2|| = ||r3|| = 1)
    lam = 1.0 / np.linalg.norm(K_inv @ h0)
    
    # get r1, r2, r3, t
    r0 = lam * (K_inv @ h0)
    r1 = lam * (K_inv @ h1)
    # r1 x r2 = r3
    r2 = np.cross(r0, r1)
    t  = lam * (K_inv @ h2)
    
    R = np.column_stack((r0, r1, r2))
    
    # Get Extrinsics [R|t]
    ext = np.column_stack((R, t))
    extrinsics_list.append(ext)
extrinsics = np.array(extrinsics_list)

"""
"""
# show the camera extrinsics
print('Show the camera extrinsics')
# plot setting
# You can modify it for better visualization
# fig = plt.figure(figsize=(10, 10))
# ax = fig.gca(projection='3d')
fig, ax = plt.subplots(subplot_kw={'projection': '3d'}, figsize=(10, 10))

# camera setting
camera_matrix = mtx
cam_width = 0.064/0.1
cam_height = 0.032/0.1
scale_focal = 1600
# chess board setting
board_width = 8
board_height = 6
square_size = 1
# display
# True -> fix board, moving cameras
# False -> fix camera, moving boards
min_values, max_values = show.draw_camera_boards(ax, camera_matrix, cam_width, cam_height,
                                                scale_focal, extrinsics, board_width,
                                                board_height, square_size, True)

X_min = min_values[0]
X_max = max_values[0]
Y_min = min_values[1]
Y_max = max_values[1]
Z_min = min_values[2]
Z_max = max_values[2]
max_range = np.array([X_max-X_min, Y_max-Y_min, Z_max-Z_min]).max() / 2.0

mid_x = (X_max+X_min) * 0.5
mid_y = (Y_max+Y_min) * 0.5
mid_z = (Z_max+Z_min) * 0.5
ax.set_xlim(mid_x - max_range, mid_x + max_range)
ax.set_ylim(mid_y - max_range, 0)
ax.set_zlim(mid_z - max_range, mid_z + max_range)

ax.set_xlabel('x')
ax.set_ylabel('z')
ax.set_zlabel('-y')
ax.set_title('Extrinsic Parameters Visualization')
# =====Save Extrinsics Plot=====
extrinsics_plot_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'extrinsics_visualization.png'
)
fig.savefig(extrinsics_plot_path, dpi=150, bbox_inches='tight')
print('Saved extrinsics plot to', extrinsics_plot_path)
#==========================================
plt.show()

#animation for rotating plot
"""
for angle in range(0, 360):
    ax.view_init(30, angle)
    plt.draw()
    plt.pause(.001)
"""
