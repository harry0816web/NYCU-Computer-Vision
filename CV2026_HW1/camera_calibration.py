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
corner_x = 7
corner_y = 7
objp = np.zeros((corner_x*corner_y,3), np.float32)
objp[:,:2] = np.mgrid[0:corner_x, 0:corner_y].T.reshape(-1,2)

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d points in real world space
imgpoints = [] # 2d points in image plane.

# Make a list of calibration images
images = glob.glob('data/*.jpg')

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
# 1. Homography Estimation
def compute_homography(pts_obj, pts_img):
    pts_img = pts_img.reshape(-1, 2)
    A = []
    for i in range(len(pts_obj)):
        x, y = pts_obj[i][0], pts_obj[i][1]
        u, v = pts_img[i][0], pts_img[i][1]
        A.append([-x, -y, -1, 0, 0, 0, u*x, u*y, u])
        A.append([0, 0, 0, -x, -y, -1, v*x, v*y, v])
    
    A = np.array(A)
    
    _, _, vh = np.linalg.svd(A)
    h = vh[-1, :]

    H = h.reshape(3, 3)

    return H / H[2, 2]

all_H = []
for i in range(len(imgpoints)):
    H = compute_homography(objpoints[i][:, :2], imgpoints[i])
    all_H.append(H)

# 2. Solving for Matrix B (Vb=0)
def get_v(i, j, H):
    return np.array([
        H[0,i]*H[0,j],
        H[0,i]*H[1,j] + H[1,i]*H[0,j],
        H[1,i]*H[1,j],
        H[2,i]*H[0,j] + H[0,i]*H[2,j],
        H[2,i]*H[1,j] + H[1,i]*H[2,j],
        H[2,i]*H[2,j]
    ])

V = []
for H in all_H:
    v12 = get_v(0, 1, H)
    v11 = get_v(0, 0, H)
    v22 = get_v(1, 1, H)
    # h1.T * B * h2 = 0 且 h1.T * B * h1 = h2.T * B * h2
    V.append(v12)
    V.append(v11 - v22)

V = np.array(V)
#  SVD solve Vb = 0
_, _, vh = np.linalg.svd(V)
b = vh[-1]

# 3. Extracting Intrinsic Matrix
B = np.array([
    [b[0], b[1], b[3]],
    [b[1], b[2], b[4]],
    [b[3], b[4], b[5]]
])

# Esure B Positive Definite
if B[0,0] < 0: B = -B

# B = K_inv.T * K_inv
L = np.linalg.cholesky(B)
K = np.linalg.inv(L.T)
K /= K[2,2] # Normalize K[2,2] = 1
mtx = K

# 4. Computing Extrinsic Parameters [R|t]
K_inv = np.linalg.inv(K)
all_extrinsics = []

for H in all_H:
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
    lambda_ = 1 / np.linalg.norm(K_inv @ h1)
    
    r1 = lambda_ * (K_inv @ h1)
    r2 = lambda_ * (K_inv @ h2)
    r3 = np.cross(r1, r2)# Ensure r3 is orthogonal to r1 and r2
    t  = lambda_ * (K_inv @ h3)
    
    # Stack r1, r2, r3 to form the rotation matrix R
    R = np.stack((r1, r2, r3), axis=1)
    
    # Ensure R is a valid rotation matrix by performing SVD and reconstructing it
    u, s, vh = np.linalg.svd(R)
    R = u @ vh
    
    extrinsic = np.hstack((R, t.reshape(3, 1)))
    all_extrinsics.append(extrinsic)

# Convert list of extrinsics to numpy array
extrinsics = np.array(all_extrinsics)

# show the camera extrinsics
print('Show the camera extrinsics')
# plot setting
# You can modify it for better visualization
fig = plt.figure(figsize=(10, 10))
ax = fig.gca(projection='3d')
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
plt.show()



#animation for rotating plot
"""
for angle in range(0, 360):
    ax.view_init(30, angle)
    plt.draw()
    plt.pause(.001)
"""