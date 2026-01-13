"""
手眼标定辅助工具 - 批量数据采集与自动化标定

支持两种工作模式:
1. 交互式采集: 实时显示相机画面，手动输入机械臂位姿
2. 批量模式: 从CSV文件读取机械臂位姿，自动采集对应图像

CSV文件格式:
index,x,y,z,rx,ry,rz
1,100.0,200.0,300.0,0.0,0.0,90.0
2,110.0,210.0,310.0,5.0,0.0,90.0
...
"""

import cv2
import numpy as np
import csv
import os
import json
from datetime import datetime

# ================= 配置区域 =================
CHECKERBOARD = (8, 11)
SQUARE_SIZE = 30.0
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CAMERA_PARAMS_FILE = "WSD_camera_params.npz"
# ===========================================


def load_camera_params(filepath):
    """加载相机内参"""
    data = np.load(filepath)
    return data['camera_matrix'], data['dist_coeffs']


def detect_and_solve_pnp(frame, camera_matrix, dist_coeffs):
    """检测棋盘格并求解位姿"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    
    if not found:
        return False, None, None
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp = objp * SQUARE_SIZE
    
    success, rvec, tvec = cv2.solvePnP(objp, corners2, camera_matrix, dist_coeffs)
    return success, rvec, tvec


def euler_to_rotation_matrix(rx, ry, rz):
    """欧拉角(弧度)转旋转矩阵 - XYZ顺序"""
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)]
    ])
    Ry = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)]
    ])
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1]
    ])
    return Rz @ Ry @ Rx


def pose_to_matrix(x, y, z, rx, ry, rz, angle_unit='deg'):
    """位姿转4x4齐次变换矩阵"""
    if angle_unit == 'deg':
        rx, ry, rz = np.deg2rad([rx, ry, rz])
    R = euler_to_rotation_matrix(rx, ry, rz)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


def rodrigues_to_matrix(rvec, tvec):
    """旋转向量转4x4矩阵"""
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T


def hand_eye_calibrate(R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list):
    """使用多种方法进行手眼标定，返回最佳结果"""
    methods = {
        'TSAI': cv2.CALIB_HAND_EYE_TSAI,
        'PARK': cv2.CALIB_HAND_EYE_PARK,
        'HORAUD': cv2.CALIB_HAND_EYE_HORAUD,
        'ANDREFF': cv2.CALIB_HAND_EYE_ANDREFF,
        'DANIILIDIS': cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    
    results = []
    for name, flag in methods.items():
        try:
            R, t = cv2.calibrateHandEye(
                R_g2b_list, t_g2b_list,
                R_t2c_list, t_t2c_list,
                method=flag
            )
            results.append((name, R, t))
        except:
            pass
    
    return results


def validate_result(R_c2g, t_c2g, gripper_poses, target_poses):
    """验证标定结果 - 计算标定板位置一致性"""
    T_c2g = np.eye(4)
    T_c2g[:3, :3] = R_c2g
    T_c2g[:3, 3] = t_c2g.flatten()
    
    target_in_base = []
    for T_g2b, T_t2c in zip(gripper_poses, target_poses):
        T_t2b = T_g2b @ T_c2g @ T_t2c
        target_in_base.append(T_t2b[:3, 3])
    
    positions = np.array(target_in_base)
    mean_pos = np.mean(positions, axis=0)
    errors = np.linalg.norm(positions - mean_pos, axis=1)
    
    return np.mean(errors), np.max(errors), np.std(errors)


def save_pose_template(output_path, num_poses=20):
    """生成机械臂位姿模板CSV文件"""
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'x', 'y', 'z', 'rx', 'ry', 'rz'])
        for i in range(1, num_poses + 1):
            writer.writerow([i, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    print(f"已生成位姿模板: {output_path}")
    print("请填写机械臂在各个采集点的末端位姿 (单位: mm, 度)")


def load_poses_from_csv(csv_path):
    """从CSV文件加载机械臂位姿"""
    poses = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = float(row['x'])
            y = float(row['y'])
            z = float(row['z'])
            rx = float(row['rx'])
            ry = float(row['ry'])
            rz = float(row['rz'])
            poses.append((x, y, z, rx, ry, rz))
    return poses


def collect_data_interactive(camera_matrix, dist_coeffs):
    """交互式数据采集"""
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    if not cap.isOpened():
        print("[错误] 无法打开相机")
        return None, None
    
    gripper_poses = []
    target_poses = []
    R_g2b_list = []
    t_g2b_list = []
    R_t2c_list = []
    t_t2c_list = []
    
    print("\n交互式采集模式")
    print("[S] 采集当前帧  [D] 删除上一帧  [Q] 结束采集")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        success, rvec, tvec = detect_and_solve_pnp(frame, camera_matrix, dist_coeffs)
        
        vis = frame.copy()
        color = (0, 255, 0) if success else (0, 0, 255)
        text = "检测成功" if success else "未检测到棋盘格"
        cv2.putText(vis, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(vis, f"已采集: {len(gripper_poses)}", (20, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        if success:
            # 绘制坐标轴
            axis_length = SQUARE_SIZE * 3
            objp = np.float32([[0, 0, 0], [axis_length, 0, 0], 
                               [0, axis_length, 0], [0, 0, -axis_length]])
            imgpts, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
            imgpts = imgpts.astype(int)
            origin = tuple(imgpts[0].ravel())
            cv2.line(vis, origin, tuple(imgpts[1].ravel()), (0, 0, 255), 3)
            cv2.line(vis, origin, tuple(imgpts[2].ravel()), (0, 255, 0), 3)
            cv2.line(vis, origin, tuple(imgpts[3].ravel()), (255, 0, 0), 3)
        
        cv2.imshow('Hand-Eye Calibration', vis)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s') and success:
            print(f"\n采集点 {len(gripper_poses) + 1}")
            print("请输入机械臂末端位姿 (x, y, z, rx, ry, rz):")
            pose_str = input(">>> ")
            try:
                values = [float(v.strip()) for v in pose_str.split(',')]
                if len(values) == 6:
                    x, y, z, rx, ry, rz = values
                    T_gripper = pose_to_matrix(x, y, z, rx, ry, rz)
                    T_target = rodrigues_to_matrix(rvec, tvec)
                    
                    gripper_poses.append(T_gripper)
                    target_poses.append(T_target)
                    R_g2b_list.append(T_gripper[:3, :3])
                    t_g2b_list.append(T_gripper[:3, 3].reshape(3, 1))
                    R_t2c_list.append(T_target[:3, :3])
                    t_t2c_list.append(T_target[:3, 3].reshape(3, 1))
                    print(f"已保存，当前 {len(gripper_poses)} 组数据")
            except:
                print("格式错误，请重新输入")
        
        elif key == ord('d') and len(gripper_poses) > 0:
            gripper_poses.pop()
            target_poses.pop()
            R_g2b_list.pop()
            t_g2b_list.pop()
            R_t2c_list.pop()
            t_t2c_list.pop()
            print(f"已删除，剩余 {len(gripper_poses)} 组数据")
        
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if len(gripper_poses) < 10:
        print("[警告] 数据量不足，建议至少采集15组")
        return None, None
    
    return (gripper_poses, target_poses, R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list), None


def run_calibration(data):
    """执行标定"""
    gripper_poses, target_poses, R_g2b, t_g2b, R_t2c, t_t2c = data
    
    print(f"\n使用 {len(gripper_poses)} 组数据进行手眼标定...")
    results = hand_eye_calibrate(R_g2b, t_g2b, R_t2c, t_t2c)
    
    if not results:
        print("[错误] 标定失败")
        return None
    
    best_result = None
    best_error = float('inf')
    
    print("\n各方法标定结果:")
    print("-" * 50)
    
    for name, R, t in results:
        mean_err, max_err, std_err = validate_result(R, t, gripper_poses, target_poses)
        print(f"{name:12s} - 平均误差: {mean_err:.2f}mm, 最大: {max_err:.2f}mm")
        
        if mean_err < best_error:
            best_error = mean_err
            best_result = (name, R, t, mean_err, max_err)
    
    return best_result


def save_result(result, camera_matrix, dist_coeffs, sample_count):
    """保存标定结果"""
    name, R, t, mean_err, max_err = result
    
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.flatten()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 保存NPZ
    npz_file = f"hand_eye_{timestamp}.npz"
    np.savez(npz_file,
             T_cam2gripper=T,
             R_cam2gripper=R,
             t_cam2gripper=t,
             camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs,
             method=name,
             mean_error=mean_err,
             max_error=max_err,
             sample_count=sample_count)
    
    # 保存JSON
    json_file = f"hand_eye_{timestamp}.json"
    result_dict = {
        'method': name,
        'mean_error_mm': float(mean_err),
        'max_error_mm': float(max_err),
        'translation_mm': t.flatten().tolist(),
        'rotation_matrix': R.tolist(),
        'transform_matrix': T.tolist(),
        'samples': sample_count,
        'timestamp': timestamp
    }
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存:")
    print(f"  NPZ: {npz_file}")
    print(f"  JSON: {json_file}")
    
    return npz_file


def main():
    print("="*60)
    print("       手眼标定工具 - Eye-in-Hand")
    print("="*60)
    print("\n功能选择:")
    print("  1. 交互式采集标定")
    print("  2. 生成位姿模板CSV")
    print("  3. 从已保存数据标定 (开发中)")
    
    choice = input("\n请选择 [1/2/3]: ").strip()
    
    if choice == '2':
        save_pose_template("robot_poses_template.csv")
        return
    
    if choice == '1':
        # 加载相机内参
        try:
            camera_matrix, dist_coeffs = load_camera_params(CAMERA_PARAMS_FILE)
            print(f"已加载相机内参: {CAMERA_PARAMS_FILE}")
        except:
            print(f"[错误] 无法加载 {CAMERA_PARAMS_FILE}")
            return
        
        # 采集数据
        result = collect_data_interactive(camera_matrix, dist_coeffs)
        if result[0] is None:
            return
        
        data = result[0]
        
        # 执行标定
        best = run_calibration(data)
        if best is None:
            return
        
        # 输出结果
        name, R, t, mean_err, max_err = best
        print("\n" + "="*60)
        print("               标定完成")
        print("="*60)
        print(f"\n最佳方法: {name}")
        print(f"平均误差: {mean_err:.2f} mm")
        print(f"最大误差: {max_err:.2f} mm")
        print(f"\n相机到末端变换 T_cam2gripper:")
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.flatten()
        print(T)
        print(f"\n平移 (mm): {t.flatten()}")
        
        # 保存
        save_result(best, camera_matrix, dist_coeffs, len(data[0]))


if __name__ == "__main__":
    main()
