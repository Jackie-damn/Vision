"""
手眼标定程序 - Eye-in-Hand (眼在手上) 配置
相机固定安装在机械臂末端

使用方法:
1. 将棋盘格标定板固定放置在机械臂工作空间内
2. 移动机械臂到不同位姿，每次采集:
   - 机械臂末端位姿 (从机械臂控制器获取)
   - 相机看到的标定板图像
3. 采集15-25组数据后进行标定计算
4. 得到相机相对于机械臂末端的变换矩阵

数学原理:
Eye-in-Hand: AX = XB
- A: 两次机械臂末端位姿之间的相对变换
- X: 相机到机械臂末端的变换 (待求)
- B: 两次标定板相对于相机位姿之间的相对变换
"""

import cv2
import numpy as np
import time
import json
import os
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

# ================= 配置区域 =================
# 1. 棋盘格内角点数量 (行, 列) - 注意是内角点数
CHECKERBOARD = (8, 11)
# 2. 单个方格的真实边长 (毫米)
SQUARE_SIZE = 30.0
# 3. 相机索引
CAMERA_INDEX = 0
# 4. 相机分辨率
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
# 5. 相机内参文件路径 (JSON格式)
CAMERA_PARAMS_FILE = "camera_calibration_20251226_152641.json"
# 6. 最少采集数量
MIN_SAMPLES = 15
# ===========================================


def load_camera_params(filepath):
    """从JSON文件加载相机内参"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    camera_matrix = np.array(data['camera_matrix'])
    dist_coeffs = np.array(data['dist_coeffs'])
    
    print(f"已加载相机内参: {filepath}")
    print(f"  内参矩阵 K:\n{camera_matrix}")
    print(f"  畸变系数: {dist_coeffs.flatten()}")
    return camera_matrix, dist_coeffs


def rodrigues_to_matrix(rvec, tvec):
    """将旋转向量和平移向量转换为4x4齐次变换矩阵"""
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T


def matrix_to_rodrigues(T):
    """将4x4齐次变换矩阵转换为旋转向量和平移向量"""
    R = T[:3, :3]
    t = T[:3, 3]
    rvec, _ = cv2.Rodrigues(R)
    return rvec, t.reshape(3, 1)


def euler_to_rotation_matrix(rx, ry, rz, order='xyz'):
    """
    欧拉角转旋转矩阵
    rx, ry, rz: 绕X, Y, Z轴的旋转角度 (弧度)
    order: 旋转顺序
    """
    print(f"[DEBUG] euler_to_rotation_matrix: 输入 rx={rx}, ry={ry}, rz={rz}, order={order}", flush=True)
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
    
    if order == 'xyz':
        R = Rz @ Ry @ Rx
    elif order == 'zyx':
        R = Rx @ Ry @ Rz
    elif order == 'zyz':
        R = Rz @ Ry @ Rz
    else:
        R = Rz @ Ry @ Rx
    return R


def rotation_matrix_to_euler(R, order='xyz'):
    """旋转矩阵转欧拉角 (弧度)"""
    if order == 'xyz':
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6
        if not singular:
            rx = np.arctan2(R[2, 1], R[2, 2])
            ry = np.arctan2(-R[2, 0], sy)
            rz = np.arctan2(R[1, 0], R[0, 0])
        else:
            rx = np.arctan2(-R[1, 2], R[1, 1])
            ry = np.arctan2(-R[2, 0], sy)
            rz = 0
        return rx, ry, rz
    return 0, 0, 0


def create_pose_matrix(x, y, z, rx, ry, rz, angle_unit='deg', order='xyz'):
    """
    根据位置和欧拉角创建4x4齐次变换矩阵
    x, y, z: 平移 (毫米)
    rx, ry, rz: 欧拉角
    angle_unit: 'deg' 或 'rad'
    """
    if angle_unit == 'deg':
        rx, ry, rz = np.deg2rad([rx, ry, rz])
    
    R = euler_to_rotation_matrix(rx, ry, rz, order)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


def parse_robot_pose(pose_str):
    """
    解析机械臂位姿字符串
    支持格式: "x, y, z, rx, ry, rz" (单位: mm 和 度)
    返回: 4x4变换矩阵
    """
    try:
        values = [float(v.strip()) for v in pose_str.split(',')]
        if len(values) != 6:
            return None
        x, y, z, rx, ry, rz = values
        return create_pose_matrix(x, y, z, rx, ry, rz, angle_unit='deg')
    except:
        return None


def cv2_put_chinese_text(img, text, position, font_size=24, color=(255, 255, 255)):
    """
    在OpenCV图像上绘制中文文本
    img: OpenCV图像 (BGR格式)
    text: 要绘制的文本
    position: 文本位置 (x, y)
    font_size: 字体大小
    color: 文本颜色 (BGR格式)
    """
    # 转换为PIL图像 (RGB格式)
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # 尝试加载中文字体
    try:
        font = ImageFont.truetype("msyh.ttc", font_size)  # 微软雅黑
    except:
        try:
            font = ImageFont.truetype("simsun.ttc", font_size)  # 宋体
        except:
            font = ImageFont.load_default()
    
    # PIL使用RGB颜色，需要转换BGR到RGB
    rgb_color = (color[2], color[1], color[0])
    draw.text(position, text, font=font, fill=rgb_color)
    
    # 转换回OpenCV图像 (BGR格式)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def detect_chessboard(frame, camera_matrix, dist_coeffs):
    """
    检测棋盘格并计算标定板相对于相机的位姿
    返回: (成功标志, 角点, 旋转向量, 平移向量, 可视化图像)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    vis_image = frame.copy()
    
    # 寻找棋盘格角点
    found, corners = cv2.findChessboardCorners(
        gray, CHECKERBOARD,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    
    if not found:
        return False, None, None, None, vis_image
    
    # 亚像素精确化
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    
    # 3D世界坐标点 (标定板坐标系)
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp = objp * SQUARE_SIZE
    
    # 使用PnP求解标定板相对于相机的位姿
    success, rvec, tvec = cv2.solvePnP(objp, corners2, camera_matrix, dist_coeffs)
    
    if success:
        # 绘制坐标轴
        axis_length = SQUARE_SIZE * 3
        axis_points = np.float32([
            [0, 0, 0],
            [axis_length, 0, 0],
            [0, axis_length, 0],
            [0, 0, -axis_length]
        ])
        imgpts, _ = cv2.projectPoints(axis_points, rvec, tvec, camera_matrix, dist_coeffs)
        imgpts = imgpts.astype(int)
        
        origin = tuple(imgpts[0].ravel())
        cv2.line(vis_image, origin, tuple(imgpts[1].ravel()), (0, 0, 255), 3)  # X - 红
        cv2.line(vis_image, origin, tuple(imgpts[2].ravel()), (0, 255, 0), 3)  # Y - 绿
        cv2.line(vis_image, origin, tuple(imgpts[3].ravel()), (255, 0, 0), 3)  # Z - 蓝
        
        # 绘制角点
        cv2.drawChessboardCorners(vis_image, CHECKERBOARD, corners2, found)
    
    return success, corners2, rvec, tvec, vis_image


def hand_eye_calibrate(R_gripper2base_list, t_gripper2base_list, 
                        R_target2cam_list, t_target2cam_list, method='TSAI'):
    """
    执行手眼标定
    
    Eye-in-Hand配置:
    - R_gripper2base, t_gripper2base: 机械臂末端(gripper)相对于基座(base)的位姿
    - R_target2cam, t_target2cam: 标定板(target)相对于相机(cam)的位姿
    
    返回: 相机相对于机械臂末端的变换 (R_cam2gripper, t_cam2gripper)
    """
    methods = {
        'TSAI': cv2.CALIB_HAND_EYE_TSAI,
        'PARK': cv2.CALIB_HAND_EYE_PARK,
        'HORAUD': cv2.CALIB_HAND_EYE_HORAUD,
        'ANDREFF': cv2.CALIB_HAND_EYE_ANDREFF,
        'DANIILIDIS': cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    
    method_flag = methods.get(method.upper(), cv2.CALIB_HAND_EYE_TSAI)
    
    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_gripper2base_list, t_gripper2base_list,
        R_target2cam_list, t_target2cam_list,
        method=method_flag
    )
    
    return R_cam2gripper, t_cam2gripper


def validate_calibration(R_cam2gripper, t_cam2gripper, 
                         gripper2base_list, target2cam_list):
    """
    验证标定结果
    计算标定板在基座坐标系下位置的一致性
    """
    T_cam2gripper = np.eye(4)
    T_cam2gripper[:3, :3] = R_cam2gripper
    T_cam2gripper[:3, 3] = t_cam2gripper.flatten()
    
    target_in_base_list = []
    
    for T_gripper2base, T_target2cam in zip(gripper2base_list, target2cam_list):
        # 标定板在基座坐标系下的位置
        # T_target2base = T_gripper2base @ T_cam2gripper @ T_target2cam
        T_target2base = T_gripper2base @ T_cam2gripper @ T_target2cam
        target_in_base_list.append(T_target2base[:3, 3])
    
    target_positions = np.array(target_in_base_list)
    mean_pos = np.mean(target_positions, axis=0)
    errors = np.linalg.norm(target_positions - mean_pos, axis=1)
    
    return {
        'mean_position': mean_pos,
        'max_error': np.max(errors),
        'mean_error': np.mean(errors),
        'std_error': np.std(errors),
        'all_errors': errors
    }


def main():
    # 加载相机内参
    try:
        camera_matrix, dist_coeffs = load_camera_params(CAMERA_PARAMS_FILE)
    except Exception as e:
        print(f"[错误] 无法加载相机内参: {e}")
        return
    
    # 打开相机
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    if not cap.isOpened():
        print(f"[错误] 无法打开相机 (Index {CAMERA_INDEX})")
        return
    
    print("\n" + "="*60)
    print("        手眼标定程序 - Eye-in-Hand (眼在手上)")
    print("="*60)
    print("\n操作指南:")
    print("  1. 将棋盘格固定放置在机械臂工作空间内")
    print("  2. 移动机械臂到不同位姿 (尽量覆盖不同角度和距离)")
    print("  3. 每个位姿下:")
    print("     - 确保相机能看到完整的棋盘格")
    print("     - 按 [S] 键开始采集，然后输入机械臂当前位姿")
    print("  4. 采集至少15组数据")
    print("  5. 按 [Q] 键结束采集并计算结果")
    print("\n机械臂位姿输入格式: x, y, z, rx, ry, rz")
    print("  x, y, z: 末端位置 (毫米)")
    print("  rx, ry, rz: 末端姿态欧拉角 (度)")
    print("-"*60)
    
    # 创建数据保存目录
    timestamp_dir = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_dir = f"calibration_data_{timestamp_dir}"
    os.makedirs(data_dir, exist_ok=True)
    print(f"\n数据将保存至: {data_dir}/")
    
    # 存储采集的数据
    gripper2base_list = []  # 机械臂末端位姿 (4x4矩阵)
    target2cam_list = []    # 标定板相对相机位姿 (4x4矩阵)
    R_gripper2base = []     # 旋转矩阵列表
    t_gripper2base = []     # 平移向量列表
    R_target2cam = []       # 旋转矩阵列表
    t_target2cam = []       # 平移向量列表
    
    # 用于保存的原始数据
    saved_data_list = []    # 保存每次采集的原始数据
    
    sample_count = 0
    waiting_for_input = False
    current_rvec = None
    current_tvec = None
    current_frame = None    # 保存当前帧用于存储
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # 检测棋盘格
        success, corners, rvec, tvec, vis_image = detect_chessboard(
            frame, camera_matrix, dist_coeffs
        )
        
        # 显示状态
        status_color = (0, 255, 0) if success else (0, 0, 255)
        status_text = "棋盘格已检测" if success else "未检测到棋盘格"
        vis_image = cv2_put_chinese_text(vis_image, status_text, (20, 10), 24, status_color)
        vis_image = cv2_put_chinese_text(vis_image, f"已采集: {sample_count} 组", (20, 45), 24, (255, 255, 255))
        vis_image = cv2_put_chinese_text(vis_image, "[S] 采集  [C] 撤销  [Q] 结束计算", (20, FRAME_HEIGHT - 40), 20, (255, 255, 0))
        
        if success:
            # 显示标定板位姿
            t_text = f"T: [{tvec[0][0]:.1f}, {tvec[1][0]:.1f}, {tvec[2][0]:.1f}] mm"
            vis_image = cv2_put_chinese_text(vis_image, t_text, (20, 85), 18, (200, 200, 200))
        
        cv2.imshow('Hand-Eye Calibration', vis_image)
        key = cv2.waitKey(1) & 0xFF
        
        # 按 'S' 采集
        if key == ord('s') and success:
            current_rvec = rvec.copy()
            current_tvec = tvec.copy()
            current_frame = frame.copy()  # 保存当前帧
            
            print(f"\n>>> 第 {sample_count + 1} 组数据采集")
            print("请输入机械臂末端当前位姿 (格式: x, y, z, rx, ry, rz):")
            try:
                pose_str = input(">>> ")
            except Exception as e:
                print(f"    [错误] 输入异常: {e}")
                continue
            
            T_gripper = parse_robot_pose(pose_str)
            if T_gripper is not None:
                # 保存机械臂末端位姿
                gripper2base_list.append(T_gripper)
                R_gripper2base.append(T_gripper[:3, :3])
                t_gripper2base.append(T_gripper[:3, 3].reshape(3, 1))
                
                # 保存标定板相对于相机的位姿
                T_target = rodrigues_to_matrix(current_rvec, current_tvec)
                target2cam_list.append(T_target)
                R_target2cam.append(T_target[:3, :3])
                t_target2cam.append(T_target[:3, 3].reshape(3, 1))
                
                # 保存图像文件
                img_filename = f"{data_dir}/image_{sample_count + 1:03d}.png"
                cv2.imwrite(img_filename, current_frame)
                
                # 解析位姿值用于保存
                pose_values = [float(v.strip()) for v in pose_str.split(',')]
                
                # 记录原始数据
                saved_data_list.append({
                    'index': sample_count + 1,
                    'image_file': f"image_{sample_count + 1:03d}.png",
                    'robot_pose': {
                        'raw_input': pose_str,
                        'x': pose_values[0],
                        'y': pose_values[1],
                        'z': pose_values[2],
                        'rx': pose_values[3],
                        'ry': pose_values[4],
                        'rz': pose_values[5]
                    },
                    'target_pose_in_camera': {
                        'rvec': current_rvec.flatten().tolist(),
                        'tvec': current_tvec.flatten().tolist()
                    }
                })
                
                # 实时保存数据文件（防止中途退出丢失数据）
                data_json_file = f"{data_dir}/calibration_data.json"
                with open(data_json_file, 'w', encoding='utf-8') as f:
                    json.dump({
                        'timestamp': timestamp_dir,
                        'camera_params_file': CAMERA_PARAMS_FILE,
                        'checkerboard': {'rows': CHECKERBOARD[0], 'cols': CHECKERBOARD[1]},
                        'square_size_mm': SQUARE_SIZE,
                        'samples': saved_data_list
                    }, f, indent=2, ensure_ascii=False)
                
                sample_count += 1
                print(f"    已保存! 图像: {img_filename}")
                print(f"    当前共 {sample_count} 组数据")
            else:
                print("    [错误] 位姿格式无效，请重新输入")
        
        # 按 'C' 撤销
        elif key == ord('c'):
            if sample_count > 0:
                # 删除对应的图像文件
                removed_data = saved_data_list.pop()
                img_to_remove = f"{data_dir}/{removed_data['image_file']}"
                if os.path.exists(img_to_remove):
                    os.remove(img_to_remove)
                
                gripper2base_list.pop()
                target2cam_list.pop()
                R_gripper2base.pop()
                t_gripper2base.pop()
                R_target2cam.pop()
                t_target2cam.pop()
                sample_count -= 1
                
                # 更新数据文件
                data_json_file = f"{data_dir}/calibration_data.json"
                with open(data_json_file, 'w', encoding='utf-8') as f:
                    json.dump({
                        'timestamp': timestamp_dir,
                        'camera_params_file': CAMERA_PARAMS_FILE,
                        'checkerboard': {'rows': CHECKERBOARD[0], 'cols': CHECKERBOARD[1]},
                        'square_size_mm': SQUARE_SIZE,
                        'samples': saved_data_list
                    }, f, indent=2, ensure_ascii=False)
                
                print(f"    已撤销! 剩余 {sample_count} 组数据")
        
        # 按 'Q' 退出
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # 检查数据量
    if sample_count < MIN_SAMPLES:
        print(f"\n[错误] 采集数据不足 ({sample_count} < {MIN_SAMPLES})，无法进行标定")
        return
    
    # 执行手眼标定
    print(f"\n正在使用 {sample_count} 组数据进行手眼标定...")
    print("-"*60)
    
    methods = ['TSAI', 'PARK', 'HORAUD', 'ANDREFF', 'DANIILIDIS']
    best_result = None
    best_error = float('inf')
    best_method = None
    
    for method in methods:
        try:
            R_cam2gripper, t_cam2gripper = hand_eye_calibrate(
                R_gripper2base, t_gripper2base,
                R_target2cam, t_target2cam,
                method=method
            )
            
            # 验证结果
            validation = validate_calibration(
                R_cam2gripper, t_cam2gripper,
                gripper2base_list, target2cam_list
            )
            
            print(f"\n方法: {method}")
            print(f"  平均误差: {validation['mean_error']:.2f} mm")
            print(f"  最大误差: {validation['max_error']:.2f} mm")
            print(f"  标准差: {validation['std_error']:.2f} mm")
            
            if validation['mean_error'] < best_error:
                best_error = validation['mean_error']
                best_method = method
                best_result = (R_cam2gripper, t_cam2gripper, validation)
                
        except Exception as e:
            print(f"方法 {method} 失败: {e}")
    
    if best_result is None:
        print("\n[错误] 所有标定方法都失败了，请检查数据质量")
        return
    
    R_cam2gripper, t_cam2gripper, validation = best_result
    
    # 构建完整的变换矩阵
    T_cam2gripper = np.eye(4)
    T_cam2gripper[:3, :3] = R_cam2gripper
    T_cam2gripper[:3, 3] = t_cam2gripper.flatten()
    
    # 转换为欧拉角
    rx, ry, rz = rotation_matrix_to_euler(R_cam2gripper)
    
    # 输出结果
    print("\n" + "="*60)
    print("              手眼标定结果")
    print("="*60)
    print(f"\n最佳方法: {best_method}")
    print(f"验证误差: {validation['mean_error']:.2f} mm (平均)")
    
    print("\n相机到机械臂末端的变换矩阵 T_cam2gripper:")
    print(T_cam2gripper)
    
    print(f"\n平移向量 (mm): [{t_cam2gripper[0][0]:.3f}, {t_cam2gripper[1][0]:.3f}, {t_cam2gripper[2][0]:.3f}]")
    print(f"欧拉角 (度): [{np.rad2deg(rx):.3f}, {np.rad2deg(ry):.3f}, {np.rad2deg(rz):.3f}]")
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"hand_eye_result_{timestamp}.npz"
    
    np.savez(output_file,
             T_cam2gripper=T_cam2gripper,
             R_cam2gripper=R_cam2gripper,
             t_cam2gripper=t_cam2gripper,
             camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs,
             method=best_method,
             mean_error=validation['mean_error'],
             max_error=validation['max_error'])
    
    print(f"\n结果已保存至: {output_file}")
    
    # 同时保存JSON格式便于查看
    json_file = f"hand_eye_result_{timestamp}.json"
    result_dict = {
        'method': best_method,
        'mean_error_mm': float(validation['mean_error']),
        'max_error_mm': float(validation['max_error']),
        'translation_mm': t_cam2gripper.flatten().tolist(),
        'euler_angles_deg': [float(np.rad2deg(rx)), float(np.rad2deg(ry)), float(np.rad2deg(rz))],
        'rotation_matrix': R_cam2gripper.tolist(),
        'transform_matrix_4x4': T_cam2gripper.tolist(),
        'timestamp': timestamp,
        'samples_count': sample_count
    }
    
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)
    
    print(f"JSON格式结果: {json_file}")
    print("="*60)


if __name__ == "__main__":
    main()
