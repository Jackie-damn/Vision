import argparse
import json
import time
from datetime import datetime
import cv2
import numpy as np
try:
    import pyrealsense2 as rs
    HAS_RS = True
except Exception:
    HAS_RS = False

def make_object_points(rows, cols, square_size):
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    grid *= float(square_size)
    return grid

def calibrate(object_points_list, image_points_list, image_size):
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(object_points_list, image_points_list, image_size, None, None)
    total_err = 0.0
    total_points = 0
    for i in range(len(object_points_list)):
        imgpts2, _ = cv2.projectPoints(object_points_list[i], rvecs[i], tvecs[i], K, dist)
        err = cv2.norm(image_points_list[i], imgpts2, cv2.NORM_L2)
        total_err += err * err
        total_points += len(imgpts2)
    rms = np.sqrt(total_err / max(total_points, 1))
    return ret, rms, K, dist

def run(args):
    rows = args.pattern_rows
    cols = args.pattern_cols
    square_size = args.square_size_mm
    max_frames = args.frames
    device_index = args.device_index
    width = args.width
    height = args.height

    backend_map = {
        "MSMF": cv2.CAP_MSMF,
        "DSHOW": cv2.CAP_DSHOW,
        "ANY": cv2.CAP_ANY,
    }

    class RealSenseCapture:
        def __init__(self, w, h, fps):
            self.pipeline = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, int(w), int(h), rs.format.rgb8, int(fps))
            self.profile = self.pipeline.start(cfg)
            self.dev = self.profile.get_device()
            try:
                self.name = self.dev.get_info(rs.camera_info.name)
            except Exception:
                self.name = "RealSense"
            try:
                self.serial = self.dev.get_info(rs.camera_info.serial_number)
            except Exception:
                self.serial = ""
            self.opened = True
            self.w = w
            self.h = h
        def read(self):
            try:
                frames = self.pipeline.wait_for_frames()
                c = frames.get_color_frame()
                if not c:
                    return False, None
                img = np.asanyarray(c.get_data())
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                return True, bgr
            except Exception:
                return False, None
        def release(self):
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.opened = False

    def try_read(cap, attempts=30):
        for _ in range(attempts):
            ok, frame = cap.read()
            if ok and frame is not None:
                return True
            time.sleep(0.05)
        return False

    def open_capture():
        preferred = args.backend.upper() if args.backend else "MSMF"
        if preferred not in backend_map:
            preferred = "ANY"
        order = [preferred] + [b for b in ["MSMF", "DSHOW", "ANY"] if b != preferred]
        tried = []
        if HAS_RS and (args.use_realsense or (args.device_name and "RealSense" in args.device_name)):
            try:
                rscap = RealSenseCapture(width, height, 30)
                ok = try_read(rscap, attempts=20)
                if ok:
                    return rscap, "RealSense", "rs"
                rscap.release()
            except Exception:
                pass
        if args.device_name:
            name = f"video={args.device_name}"
            cap = cv2.VideoCapture(name, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FPS, 30)
                if try_read(cap, attempts=40):
                    return cap, "DSHOW", name
                cap.release()
            tried.append(("DSHOW", name))
        # Try specified index with ordered backends
        for b in order:
            cap = cv2.VideoCapture(device_index, backend_map[b])
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FPS, 30)
                if try_read(cap, attempts=40):
                    return cap, b, device_index
                cap.release()
            tried.append((b, device_index))
        # Scan indices 0..10 with ordered backends and alternative resolutions
        for b in order:
            for idx in range(0, 11):
                cap = cv2.VideoCapture(idx, backend_map[b])
                if cap.isOpened():
                    for (w, h) in [(width, height), (640, 480), (960, 540), (848, 480)]:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                        cap.set(cv2.CAP_PROP_FPS, 30)
                        if try_read(cap, attempts=40):
                            return cap, b, idx
                    cap.release()
                tried.append((b, idx))
        raise RuntimeError("摄像头未打开")

    cap, backend_used, dev_used = open_capture()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = make_object_points(rows, cols, square_size)
    object_points_list = []
    image_points_list = []
    collected = 0
    if backend_used == "RealSense":
        dev_label = f"{getattr(cap, 'name', 'RealSense')}/{getattr(cap, 'serial', '')}"
    else:
        dev_label = f"{dev_used}"
    info = f"按空格采集，按q结束。目标角点: {rows}x{cols}，方格边长: {square_size}mm 后端:{backend_used} 设备:{dev_label}"
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
        view = frame.copy()
        if ret:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(view, (cols, rows), corners2, ret)
            cv2.putText(view, f"检测到角点", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2, cv2.LINE_AA)
        else:
            cv2.putText(view, f"未检测到棋盘", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(view, f"已采集: {collected}/{max_frames}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(view, info, (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("Calibration", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == 32 and ret:
            object_points_list.append(objp)
            image_points_list.append(corners2)
            collected += 1
            time.sleep(0.1)
            if collected >= max_frames:
                break
    cap.release()
    cv2.destroyAllWindows()
    if collected < max(8, min(15, max_frames//2)):
        raise RuntimeError("采集帧数不足，至少需要8张有效棋盘图像")
    image_size = (width, height)
    ret_init, rms, K, dist = calibrate(object_points_list, image_points_list, image_size)
    out = {
        "camera_model": "Intel RealSense D435i RGB",
        "resolution": [width, height],
        "pattern": {"rows": rows, "cols": cols, "square_size_mm": square_size},
        "rms": float(rms),
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.reshape(-1).tolist(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    path = args.output or f"intrinsics_{width}x{height}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("RMS:", rms)
    print("K:")
    print(np.array(out["camera_matrix"]))
    print("dist:")
    print(np.array(out["dist_coeffs"]))
    print("保存:", path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pattern_rows", type=int, default=6)
    p.add_argument("--pattern_cols", type=int, default=9)
    p.add_argument("--square_size_mm", type=float, default=25.0)
    p.add_argument("--frames", type=int, default=20)
    p.add_argument("--device_index", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--backend", type=str, default="MSMF")
    p.add_argument("--device_name", type=str, default=None)
    p.add_argument("--use_realsense", action="store_true")
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()
    run(args)

if __name__ == "__main__":
    main()

