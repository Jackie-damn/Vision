import cv2
import numpy as np
from ultralytics import YOLO
import math
import time

# =============================
# 1. 加载 YOLOv8 Pose 模型
# =============================
model = YOLO("best.pt")

# =============================
# 2. 加载相机内参
# =============================
param_path = "lenovo_camera_params.npz"
try:
    with np.load(param_path) as data:
        K = data['camera_matrix'].astype(np.float32)
        dist = data['dist_coeffs'].astype(np.float32)
    print("相机内参加载成功")
except:
    raise FileNotFoundError("未找到相机内参文件")

# =============================
# 3. 充电口 3D 模板点（单位 mm）
# =============================
obj_points_3d = np.array([
    [17, 0, 0],  # DC+
    [0, 21, 0],  # CC2
    [-17, 0, 0],  # DC-
    [0, -21, 0],  # PE
], dtype=np.float32)

# =============================
# 4. 打开 USB 摄像头
# =============================
cap = cv2.VideoCapture(0)  # 修改成你的设备 ID
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("无法打开摄像头")

print("开始实时检测，按 Q 退出...")

# =============================
# 5. 主循环
# =============================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # YOLO 推理
    results = model(frame, verbose=False)[0]

    if results.keypoints is not None and results.keypoints.xy.shape[0] > 0:
        keypoints = results.keypoints.xy[0].cpu().numpy()  # Nx2

        # 取 4 个关键点（顺序需与你训练的一致）
        img_points_2d = keypoints[[0, 1, 2, 3], :].astype(np.float32)

        # =============================
        # SolvePnP 求变换
        # =============================
        success, rvec, tvec = cv2.solvePnP(
            obj_points_3d,
            img_points_2d,
            K, dist,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            # 计算欧拉角
            R, _ = cv2.Rodrigues(rvec)
            sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
            if sy < 1e-6:
                x = math.atan2(-R[1, 2], R[1, 1])
                y = math.atan2(-R[2, 0], sy)
                z = 0
            else:
                x = math.atan2(R[2, 1], R[2, 2])
                y = math.atan2(-R[2, 0], sy)
                z = math.atan2(R[1, 0], R[0, 0])
            euler = np.degrees([x, y, z])

            # =============================
            # 重投影误差
            # =============================
            proj_pts, _ = cv2.projectPoints(obj_points_3d, rvec, tvec, K, dist)
            proj_pts = proj_pts.squeeze()
            errors = np.linalg.norm(proj_pts - img_points_2d, axis=1)
            mean_err = errors.mean()

            # =============================
            # 图像上绘制可视化
            # =============================
            for p in img_points_2d:
                cv2.circle(frame, tuple(p.astype(int)), 6, (0, 255, 0), -1)

            # 绘制相机视野中心点 (图像中心)
            h, w = frame.shape[:2]
            center_point = (w // 2, h // 2)

            # 绘制坐标轴
            axis_3d = np.float32([[50, 0, 0], [0, 50, 0], [0, 0, 50]])
            axis_2d, _ = cv2.projectPoints(axis_3d, rvec, tvec, K, dist)
            origin = center_point

            cv2.line(frame, tuple(origin), tuple(axis_2d[0].ravel().astype(int)), (0, 0, 255), 2)
            cv2.line(frame, tuple(origin), tuple(axis_2d[1].ravel().astype(int)), (0, 255, 0), 2)
            cv2.line(frame, tuple(origin), tuple(axis_2d[2].ravel().astype(int)), (255, 0, 0), 2)

            # =============================
            # 文本输出
            # =============================
            cv2.putText(frame, f"tvec(mm): X={tvec[0][0]:.1f}, Y={tvec[1][0]:.1f}, Z={tvec[2][0]:.1f}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Euler(deg): Rx={euler[0]:.1f}, Ry={euler[1]:.1f}, Rz={euler[2]:.1f}",
                        (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Reproj Err: {mean_err:.2f}px",
                        (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # 显示画面
    cv2.imshow("YOLO + PnP Realtime", frame)

    # 按 Q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
