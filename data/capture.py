import cv2
import os
import time

# ================= 配置区域 =================
# 1. 保存路径 (自动创建)
SAVE_DIR = "dataset_raw/images"
# 2. 图片命名前缀
PREFIX = "charging_port"
# 3. 相机索引
CAMERA_INDEX = 0
# 4. 分辨率 (必须与标定时的分辨率一致，如 640x480)
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720


# ===========================================

def create_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"文件夹已创建: {path}")


def main():
    create_folder(SAVE_DIR)

    # 自动计算当前已有的图片数量，避免覆盖
    existing_files = [f for f in os.listdir(SAVE_DIR) if f.endswith('.jpg')]
    img_count = len(existing_files)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # 再次提醒关闭自动对焦
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    if not cap.isOpened():
        print("无法打开相机！")
        return

    print(f"\n=== 采集开始 (当前已有 {img_count} 张) ===")
    print("分辨率: {}x{}".format(int(cap.get(3)), int(cap.get(4))))
    print("操作: [S] 保存图片, [Q] 退出")

    while True:
        ret, frame = cap.read()
        if not ret: break

        display_frame = frame.copy()

        # 在画面上显示信息
        cv2.putText(display_frame, f"Count: {img_count}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, "Press 'S' to Save", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # 画一个中心十字，帮助你对准（模拟机械臂中心）
        h, w = display_frame.shape[:2]
        cv2.line(display_frame, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 0, 255), 2)
        cv2.line(display_frame, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 0, 255), 2)

        cv2.imshow("Data Collection", display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            # 保存原图 (不带文字覆盖的 frame)
            filename = f"{SAVE_DIR}/{PREFIX}_{img_count:04d}.jpg"
            cv2.imwrite(filename, frame)
            print(f"已保存: {filename}")
            img_count += 1

            # 视觉反馈：屏幕闪一下
            cv2.imshow("Data Collection", np.full_like(frame, 255))
            cv2.waitKey(50)

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import numpy as np  # 补一个引用

    main()