"""
手眼标定结果应用工具

功能:
1. 加载手眼标定结果
2. 将相机坐标系下的点转换到机械臂基座坐标系
3. 实时演示坐标转换

坐标转换链:
P_base = T_gripper2base @ T_cam2gripper @ P_cam

其中:
- P_cam: 目标在相机坐标系下的位置 (来自视觉检测)
- T_cam2gripper: 相机到机械臂末端的变换 (手眼标定结果)
- T_gripper2base: 机械臂末端到基座的变换 (从机械臂控制器获取)
- P_base: 目标在基座坐标系下的位置 (用于机械臂运动规划)
"""

import cv2
import numpy as np
import json
import glob

# ================= 配置区域 =================
CHECKERBOARD = (8, 11)
SQUARE_SIZE = 30.0
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CAMERA_PARAMS_FILE = "WSD_camera_params.npz"
# ===========================================


def load_hand_eye_result(filepath):
    """加载手眼标定结果"""
    if filepath.endswith('.npz'):
        data = np.load(filepath)
        T_cam2gripper = data['T_cam2gripper']
        camera_matrix = data['camera_matrix']
        dist_coeffs = data['dist_coeffs']
        method = str(data.get('method', 'Unknown'))
        mean_error = float(data.get('mean_error', 0))
        return T_cam2gripper, camera_matrix, dist_coeffs, method, mean_error
    elif filepath.endswith('.json'):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        T_cam2gripper = np.array(data['transform_matrix'])
        # 需要额外加载相机参数
        cam_data = np.load(CAMERA_PARAMS_FILE)
        camera_matrix = cam_data['camera_matrix']
        dist_coeffs = cam_data['dist_coeffs']
        return T_cam2gripper, camera_matrix, dist_coeffs, data['method'], data['mean_error_mm']
    else:
        raise ValueError("不支持的文件格式，请使用 .npz 或 .json")


def find_latest_calibration():
    """查找最新的手眼标定结果文件"""
    npz_files = glob.glob("hand_eye_*.npz")
    if npz_files:
        return sorted(npz_files)[-1]
    json_files = glob.glob("hand_eye_*.json")
    if json_files:
        return sorted(json_files)[-1]
    return None


def euler_to_rotation_matrix(rx, ry, rz):
    """欧拉角(弧度)转旋转矩阵"""
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def pose_to_matrix(x, y, z, rx, ry, rz, angle_unit='deg'):
    """位姿转4x4变换矩阵"""
    if angle_unit == 'deg':
        rx, ry, rz = np.deg2rad([rx, ry, rz])
    R = euler_to_rotation_matrix(rx, ry, rz)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


def transform_point(point_cam, T_cam2gripper, T_gripper2base):
    """
    将相机坐标系下的点转换到基座坐标系
    
    参数:
        point_cam: 相机坐标系下的点 [x, y, z] (mm)
        T_cam2gripper: 相机到末端的变换矩阵 (手眼标定结果)
        T_gripper2base: 末端到基座的变换矩阵 (当前机械臂位姿)
    
    返回:
        point_base: 基座坐标系下的点 [x, y, z] (mm)
    """
    # 齐次坐标
    P_cam = np.array([point_cam[0], point_cam[1], point_cam[2], 1.0])
    
    # 坐标转换: P_base = T_gripper2base @ T_cam2gripper @ P_cam
    P_base = T_gripper2base @ T_cam2gripper @ P_cam
    
    return P_base[:3]


def detect_target(frame, camera_matrix, dist_coeffs):
    """
    检测目标并返回其在相机坐标系下的位置
    这里以棋盘格原点为示例，实际应用中可替换为其他目标检测
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK
    )
    
    if not found:
        return False, None, None, frame
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp = objp * SQUARE_SIZE
    
    success, rvec, tvec = cv2.solvePnP(objp, corners2, camera_matrix, dist_coeffs)
    
    if not success:
        return False, None, None, frame
    
    # 目标点(标定板原点)在相机坐标系下的位置
    target_in_cam = tvec.flatten()
    
    # 可视化
    vis = frame.copy()
    cv2.drawChessboardCorners(vis, CHECKERBOARD, corners2, found)
    
    # 绘制坐标轴
    axis_length = SQUARE_SIZE * 3
    axis_pts = np.float32([[0, 0, 0], [axis_length, 0, 0], 
                           [0, axis_length, 0], [0, 0, -axis_length]])
    imgpts, _ = cv2.projectPoints(axis_pts, rvec, tvec, camera_matrix, dist_coeffs)
    imgpts = imgpts.astype(int)
    origin = tuple(imgpts[0].ravel())
    cv2.line(vis, origin, tuple(imgpts[1].ravel()), (0, 0, 255), 3)  # X-红
    cv2.line(vis, origin, tuple(imgpts[2].ravel()), (0, 255, 0), 3)  # Y-绿
    cv2.line(vis, origin, tuple(imgpts[3].ravel()), (255, 0, 0), 3)  # Z-蓝
    
    return True, target_in_cam, (rvec, tvec), vis


def demo_coordinate_transform():
    """演示坐标转换"""
    # 查找并加载手眼标定结果
    calib_file = find_latest_calibration()
    if calib_file is None:
        print("[错误] 未找到手眼标定结果文件")
        print("请先运行 hand_eye_calibration.py 进行标定")
        return
    
    print(f"加载标定结果: {calib_file}")
    T_cam2gripper, camera_matrix, dist_coeffs, method, mean_error = load_hand_eye_result(calib_file)
    
    print(f"标定方法: {method}")
    print(f"标定误差: {mean_error:.2f} mm")
    print(f"\nT_cam2gripper:\n{T_cam2gripper}")
    
    # 打开相机
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    if not cap.isOpened():
        print("[错误] 无法打开相机")
        return
    
    print("\n" + "="*60)
    print("        坐标转换演示")
    print("="*60)
    print("\n操作说明:")
    print("  [P] 输入当前机械臂位姿")
    print("  [Q] 退出")
    print("\n请确保能看到棋盘格目标")
    
    # 默认机械臂位姿 (可通过P键更新)
    T_gripper2base = np.eye(4)
    gripper_pose_str = "0, 0, 0, 0, 0, 0"
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # 检测目标
        success, target_cam, pose_data, vis = detect_target(frame, camera_matrix, dist_coeffs)
        
        # 显示信息
        cv2.putText(vis, f"Hand-Eye Result: {calib_file}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(vis, f"Robot Pose: {gripper_pose_str}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        if success:
            # 计算目标在基座坐标系下的位置
            target_base = transform_point(target_cam, T_cam2gripper, T_gripper2base)
            
            # 显示坐标
            cv2.putText(vis, f"Target in Camera: [{target_cam[0]:.1f}, {target_cam[1]:.1f}, {target_cam[2]:.1f}] mm",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(vis, f"Target in Base: [{target_base[0]:.1f}, {target_base[1]:.1f}, {target_base[2]:.1f}] mm",
                        (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(vis, "No target detected", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.putText(vis, "[P] Update robot pose  [Q] Quit", (10, FRAME_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        cv2.imshow('Coordinate Transform Demo', vis)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('p'):
            print("\n请输入当前机械臂位姿 (x, y, z, rx, ry, rz):")
            pose_str = input(">>> ")
            try:
                values = [float(v.strip()) for v in pose_str.split(',')]
                if len(values) == 6:
                    x, y, z, rx, ry, rz = values
                    T_gripper2base = pose_to_matrix(x, y, z, rx, ry, rz)
                    gripper_pose_str = f"{x:.1f}, {y:.1f}, {z:.1f}, {rx:.1f}, {ry:.1f}, {rz:.1f}"
                    print(f"已更新机械臂位姿")
            except:
                print("格式错误")
        
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


def calculate_single_point():
    """单点坐标转换计算"""
    calib_file = find_latest_calibration()
    if calib_file is None:
        print("[错误] 未找到手眼标定结果文件")
        return
    
    print(f"使用标定结果: {calib_file}")
    T_cam2gripper, _, _, _, _ = load_hand_eye_result(calib_file)
    
    print("\n输入相机坐标系下的目标点 (x, y, z) mm:")
    cam_str = input(">>> ")
    
    print("输入当前机械臂末端位姿 (x, y, z, rx, ry, rz):")
    pose_str = input(">>> ")
    
    try:
        cam_values = [float(v.strip()) for v in cam_str.split(',')]
        pose_values = [float(v.strip()) for v in pose_str.split(',')]
        
        point_cam = cam_values[:3]
        x, y, z, rx, ry, rz = pose_values
        T_gripper2base = pose_to_matrix(x, y, z, rx, ry, rz)
        
        point_base = transform_point(point_cam, T_cam2gripper, T_gripper2base)
        
        print(f"\n目标在相机坐标系: [{point_cam[0]:.2f}, {point_cam[1]:.2f}, {point_cam[2]:.2f}] mm")
        print(f"目标在基座坐标系: [{point_base[0]:.2f}, {point_base[1]:.2f}, {point_base[2]:.2f}] mm")
        
    except Exception as e:
        print(f"计算错误: {e}")


def main():
    print("="*60)
    print("       手眼标定结果应用工具")
    print("="*60)
    print("\n功能选择:")
    print("  1. 实时坐标转换演示")
    print("  2. 单点坐标计算")
    print("  3. 查看标定结果")
    
    choice = input("\n请选择 [1/2/3]: ").strip()
    
    if choice == '1':
        demo_coordinate_transform()
    elif choice == '2':
        calculate_single_point()
    elif choice == '3':
        calib_file = find_latest_calibration()
        if calib_file:
            T, _, _, method, error = load_hand_eye_result(calib_file)
            print(f"\n标定文件: {calib_file}")
            print(f"方法: {method}")
            print(f"误差: {error:.2f} mm")
            print(f"\nT_cam2gripper:\n{T}")
            print(f"\n平移向量: {T[:3, 3]}")
        else:
            print("未找到标定结果文件")


if __name__ == "__main__":
    main()
