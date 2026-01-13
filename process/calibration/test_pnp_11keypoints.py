import cv2
import numpy as np
from ultralytics import YOLO
import math
import os

input_path = r"d:\AI\Vision\process\calibration\charging_port_0359.jpg"

# =============================
# 1. 加载 YOLOv8 Pose 模型
# =============================
model = YOLO("yolo11x-pose-best.pt")


# =============================
# 2. 设置相机内参（从文件加载）
# =============================
param_path = r"d:\AI\Vision\process\calibration\WSD_camera_params.npz"
try:
    with np.load(param_path) as data:
        K = data['camera_matrix'].astype(np.float32)
        dist = data['dist_coeffs'].astype(np.float32)
    print(f"已加载相机参数: {param_path}")
    print("内参矩阵 K:\n", K)
    print("畸变系数 dist:\n", dist)
except FileNotFoundError:
    print(f"未找到标定文件: {param_path}，将使用默认参数")
    K = np.array([
        [1420.5, 0,     640.0],
        [0,      1418.1, 360.0],
        [0,      0,      1]
    ], dtype=np.float32)
    dist = np.array([0.01, -0.02, 0, 0, 0.005], dtype=np.float32)


# =============================
# 3. 设置充电口 3D 模板点（替换为你的）
# =============================
obj_points_3d = np.array([
    [ 17, -1.2, -7.5],    # 0 直流电源正（DC+）
    [  0,  21, -12.5],    # 1 充电连接确认（CC2）
    [-17, -1.2, -7.5],    # 2 直流电源负（DC-）
    [  0, -21, -7.5],    # 3 保护接地（PE）
    [-12,  21, -17.5],    # 4 充电通信CAN_L（S-）
    [ 12,  21, -17.5],    # 5 充电通信CAN_H（S+）
    [  0,   9, -17.5],    # 6 充电连接确认（CC1）
    [-14.25, -21, -17.5],    # 7 低压辅助电源负（A-）
    [14.25, -21, -17.5],    # 8 低压辅助电源正（A+）
    [-16.1,  28.1,   0],    # 9 边缘点1（Edg1）
    [ 16.1,  28.1,   0],    # 10 边缘点2（Edg2）
], dtype=np.float32)


# =============================
# 4. 加载测试图片
# =============================
img = cv2.imread(input_path)
if img is None:
    raise FileNotFoundError("未找到图片 test.jpg")


# =============================
# 5. YOLO-Pose 推理
# =============================
results = model(img)[0]
# results = model(0)[0]

if results.keypoints is None:
    raise RuntimeError("未检测到关键点")

# 一次检测只处理一个对象
keypoints = results.keypoints.xy[0].cpu().numpy()   # shape: (N, 2)

# 取出你定义的 N 个关键点
# 必须保证顺序和 obj_points_3d 对齐
img_points_2d = keypoints.astype(np.float32)


# =============================
# 6. solvePnP 求解位姿
# =============================
success, rvec, tvec = cv2.solvePnP(
    obj_points_3d,
    img_points_2d,
    K, dist,
    flags=cv2.SOLVEPNP_ITERATIVE
)

if not success:
    raise RuntimeError("solvePnP 求解失败")


# =============================
# 7. 转成欧拉角（机械臂常用）
# =============================
R, _ = cv2.Rodrigues(rvec)

# 计算欧拉角（ZYX顺序）
sy = math.sqrt(R[0,0]**2 + R[1,0]**2)

if sy < 1e-6:  # 奇异
    x = math.atan2(-R[1,2], R[1,1])
    y = math.atan2(-R[2,0], sy)
    z = 0
else:
    x = math.atan2(R[2,1], R[2,2])
    y = math.atan2(-R[2,0], sy)
    z = math.atan2(R[1,0], R[0,0])

euler_deg = np.degrees([x, y, z])


# =============================
# 8. 打印结果
# =============================
print("=" * 40)
print("Rotation vector (rvec):\n", rvec)
print("Translation vector (tvec):\n", tvec)
print("Euler angles (deg):\n", euler_deg)
print("=" * 40)


# =============================
# 验证1：重投影误差
# =============================
projected_points, _ = cv2.projectPoints(
    obj_points_3d, rvec, tvec, K, dist
)

projected_points = projected_points.squeeze()

errors = np.linalg.norm(projected_points - img_points_2d, axis=1)
print("Per-point reprojection error:", errors)
print("Mean reprojection error: %.4f px" % errors.mean())
print("=" * 40)


# =============================
# 9. 绘制关键点和坐标轴
# =============================
for p in img_points_2d:
    cv2.circle(img, tuple(p.astype(int)), 6, (0, 255, 0), -1)

# 绘制相机视野中心点 (图像中心)
h, w = img.shape[:2]
center_point = (w // 2, h // 2)
# 画个十字标记，颜色设为紫色 (255, 0, 255) 以便区分
cv2.drawMarker(img, center_point, (255, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=30, thickness=2)

# --- 关键点0 和 关键点2 的中点 ---
p0 = img_points_2d[0]
p1 = img_points_2d[2]
origin_2d = ((p0 + p1) / 2).astype(int)  # 坐标轴原点

# 在图像上画坐标轴（X=红, Y=绿, Z=蓝）
axis_len = 80
axis_3d = np.float32([
    [axis_len, 0, 0],
    [0, axis_len, 0],
    [0, 0, axis_len]
])

axis_2d, _ = cv2.projectPoints(axis_3d, rvec, tvec, K, dist)

cv2.line(img, tuple(origin_2d), tuple(axis_2d[0].ravel().astype(int)), (0,0,255), 3)
cv2.line(img, tuple(origin_2d), tuple(axis_2d[1].ravel().astype(int)), (0,255,0), 3)
cv2.line(img, tuple(origin_2d), tuple(axis_2d[2].ravel().astype(int)), (255,0,0), 3)

cv2.imshow("pnp_result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 获取原始图片的文件名（不含扩展名）
base_name = os.path.splitext(os.path.basename(input_path))[0]
# 构造新的输出路径
output_path = f"{base_name}_pnp_result.jpg"
# 保存图像
cv2.imwrite(output_path, img)
print("Saved pnp_result.jpg")