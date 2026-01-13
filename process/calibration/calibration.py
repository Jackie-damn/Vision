import cv2
import numpy as np
import time
import json
from datetime import datetime

# ================= 配置区域 =================
# 1. 棋盘格内角点数量 (行, 列)
CHECKERBOARD = (8, 11)
# 2. 单个方格的真实边长 (毫米) - 务必用卡尺测量!
SQUARE_SIZE = 30.0
# 3. 相机索引 (通常是 0 或 1)
CAMERA_INDEX = 0
# 4. 标定分辨率 (必须与将来 YOLO 推理分辨率一致!)
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
# 5. 焦距
FOCUS_DISTANCE = 68


# ===========================================
def _decode_fourcc(v):
    i = int(v)
    if i == 0:
        return "Unknown"
    return "".join([chr(i & 0xFF), chr((i >> 8) & 0xFF), chr((i >> 16) & 0xFF), chr((i >> 24) & 0xFF)])

def print_camera_info(cap):
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    autofocus = cap.get(cv2.CAP_PROP_AUTOFOCUS)
    focus = cap.get(cv2.CAP_PROP_FOCUS)
    exposure = cap.get(cv2.CAP_PROP_EXPOSURE)
    brightness = cap.get(cv2.CAP_PROP_BRIGHTNESS)
    contrast = cap.get(cv2.CAP_PROP_CONTRAST)
    saturation = cap.get(cv2.CAP_PROP_SATURATION)
    hue = cap.get(cv2.CAP_PROP_HUE)
    gain = cap.get(cv2.CAP_PROP_GAIN)
    wb = cap.get(cv2.CAP_PROP_WHITE_BALANCE_BLUE_U)
    print(f"分辨率: {int(w)}x{int(h)}")
    print(f"帧率: {fps:.2f} fps")
    print(f"自动对焦: {int(autofocus)}")
    print(f"焦距: {focus:.2f}")
    print(f"曝光: {exposure:.2f}")
    print(f"亮度: {brightness:.2f}")
    print(f"对比度: {contrast:.2f}")
    print(f"饱和度: {saturation:.2f}")
    print(f"色调: {hue:.2f}")
    print(f"增益: {gain:.2f}")
    print(f"白平衡(B): {wb:.2f}")

def main():
    # 1. 打开相机
    cap = cv2.VideoCapture(CAMERA_INDEX)

    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # 尝试在代码中关闭自动对焦 (没用)
    # cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    # 设置手动对焦值（范围依设备不同）
    # cap.set(cv2.CAP_PROP_FOCUS, FOCUS_DISTANCE)

    # 检查相机是否打开
    if not cap.isOpened():
        print(f"无法打开相机 (Index {CAMERA_INDEX})")
        return

    # 打印相机参数
    print(f"相机已启动！")
    print_camera_info(cap)
    print("重要提示：请确保'自动对焦'已关闭！焦距变化会导致标定失效。")

    # 2. 准备 3D 世界坐标点
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp = objp * SQUARE_SIZE

    objpoints = []  # 真实世界 3D 点
    imgpoints = []  # 图像平面 2D 点

    print("\n操作指南:")
    print("  [S] 键: 保存当前帧 (必须检测到角点)")
    print("  [C] 键: 删除上一张")
    print("  [Q] 键: 结束采集并开始计算")
    print("------------------------------------------------")

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法获取图像 frame")
            break

        vis_image = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 寻找棋盘格
        found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

        if found:
            # 亚像素精确化
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

            # 绘制角点
            cv2.drawChessboardCorners(vis_image, CHECKERBOARD, corners2, found)

            # 提示文字
            cv2.putText(vis_image, "Ready to Save (Press S)", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 显示状态
        cv2.putText(vis_image, f"Saved Images: {count}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow('Lenovo Camera Calibration', vis_image)
        key = cv2.waitKey(1) & 0xFF

        # 按 's' 保存
        if key == ord('s'):
            if found:
                objpoints.append(objp)
                imgpoints.append(corners2)
                count += 1
                print(f"已保存第 {count} 张 | 当前对焦点清晰吗？务必保持焦距固定。")
                time.sleep(0.3)  # 防抖
            else:
                print("未检测到棋盘格，无法保存！")

        # 按 'c' 撤销
        elif key == ord('c'):
            if objpoints:
                objpoints.pop()
                imgpoints.pop()
                count -= 1
                print(f"已撤销上一张。剩余: {count}")

        # 按 'q' 退出
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if count < 15:
        print("\n[错误] 图片数量太少 (<15)，无法进行高精度标定。请重新运行。")
        return

    # 3. 执行标定计算
    print(f"\n正在使用 {count} 张图片进行标定计算，请稍候...")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

    # 4. 输出结果
    print("\n============== 标定报告 ==============")
    print(f"重投影误差 (RMS): {ret:.4f} pixels")
    if ret < 0.5:
        print(">> 结果评价: 优秀 (Excellent)")
    elif ret < 1.0:
        print(">> 结果评价: 良好 (Good)")
    else:
        print(">> 结果评价: 较差 (Poor) - 建议检查标定板平整度或光线")

    print("\n内参矩阵 K:")
    print(mtx)
    print("\n畸变系数 D:")
    print(dist)
    print("======================================")

    # 5. 保存为 JSON 格式
    # 将所有标定结果转换为可序列化的格式
    calibration_result = {
        "calibration_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image_size": {
            "width": FRAME_WIDTH,
            "height": FRAME_HEIGHT
        },
        "checkerboard": {
            "rows": CHECKERBOARD[0],
            "cols": CHECKERBOARD[1],
            "square_size_mm": SQUARE_SIZE
        },
        "num_images": count,
        "rms_error": ret,
        "camera_matrix": mtx.tolist(),
        "dist_coeffs": dist.tolist(),
        "rvecs": [rvec.tolist() for rvec in rvecs],
        "tvecs": [tvec.tolist() for tvec in tvecs]
    }
    
    # 生成带时间戳的文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_filename = f"camera_calibration_{timestamp}.json"
    
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(calibration_result, f, indent=4, ensure_ascii=False)
    
    print(f"\n参数已保存至 '{json_filename}'")
    print("请在后续 PnP 代码中加载此文件。")


if __name__ == "__main__":
    main()
