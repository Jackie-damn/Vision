import cv2
import numpy as np
from ultralytics import YOLO
import glob
import os

# -----------------------------
# 必须修改：相机内参
# -----------------------------
K = np.array([[fx, 0, cx],
              [0, fy, cy],
              [0,  0,  1]], dtype=np.float32)

dist = np.array([k1, k2, p1, p2, k3], dtype=np.float32)


# -----------------------------
# 必须修改：物体 3D 基准点
# -----------------------------
keypoints_3d = np.array([
    [X0, Y0, Z0],
    [X1, Y1, Z1],
    [X2, Y2, Z2],
    ...
], dtype=np.float32)


# -----------------------------
# 加载 YOLOv8 Pose 模型
# -----------------------------
model = YOLO("your_model.pt")

# 图片目录
img_dir = "your_image_folder"
img_list = glob.glob(os.path.join(img_dir, "*.jpg"))


for img_path in img_list:
    img = cv2.imread(img_path)

    # YOLOv8 pose 推理
    results = model(img, verbose=False)[0]

    if len(results.keypoints) == 0:
        print(f"No pose detected: {img_path}")
        continue

    # YOLO 输出尺寸为 (num_kpts, 3) → x,y,confidence
    kpts_2d = results.keypoints[0].cpu().numpy()[:, :2].astype(np.float32)

    # 如果关键点数量不一致，跳过
    if kpts_2d.shape[0] != keypoints_3d.shape[0]:
        print("Keypoint count mismatch. Skipping...")
        continue

    # -----------------------------
    # 求解 PnP 位姿
    # -----------------------------
    success, rvec, tvec = cv2.solvePnP(
        keypoints_3d,
        kpts_2d,
        K,
        dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE  # 或 SOLVEPNP_ITERATIVE
    )

    if not success:
        print("PnP failed:", img_path)
        continue

    # 旋转向量转旋转矩阵
    R, _ = cv2.Rodrigues(rvec)

    print(f"\nImage: {img_path}")
    print("Rotation matrix:\n", R)
    print("Translation:\n", tvec)

    # -----------------------------
    # 计算重投影误差（评估用）
    # -----------------------------
    proj, _ = cv2.projectPoints(keypoints_3d, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)

    error = np.mean(np.linalg.norm(proj - kpts_2d, axis=1))
    print("Reprojection error:", error, "pixels")

