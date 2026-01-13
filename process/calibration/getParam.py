import argparse
import cv2
import time
import numpy as np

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
    wb_b = cap.get(cv2.CAP_PROP_WHITE_BALANCE_BLUE_U)
    wb_temp = cap.get(getattr(cv2, "CAP_PROP_WB_TEMPERATURE", cv2.CAP_PROP_WHITE_BALANCE_BLUE_U))
    wb_r_id = getattr(cv2, "CAP_PROP_WHITE_BALANCE_RED_V", None)
    wb_r = cap.get(wb_r_id) if wb_r_id is not None else None
    fourcc = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
    print(f"分辨率: {int(w)}x{int(h)}")
    print(f"帧率: {fps:.2f} fps")
    print(f"像素格式: {fourcc}")
    print(f"自动对焦: {int(autofocus)}")
    print(f"焦距: {focus:.2f}")
    print(f"曝光: {exposure:.2f}")
    print(f"亮度: {brightness:.2f}")
    print(f"对比度: {contrast:.2f}")
    print(f"饱和度: {saturation:.2f}")
    print(f"色调: {hue:.2f}")
    print(f"增益: {gain:.2f}")
    print(f"白平衡(B): {wb_b:.2f}")
    print(f"白平衡(色温): {wb_temp:.2f}")
    if wb_r is not None:
        try:
            print(f"白平衡(R): {wb_r:.2f}")
        except Exception:
            print(f"白平衡(R): {wb_r}")

def _try_read(cap, attempts=30):
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and frame is not None:
            return True
        time.sleep(0.05)
    return False

def open_capture(index=0, width=1280, height=720, backend="MSMF", device_name=None, fourcc="MJPG"):
    backend_map = {"MSMF": cv2.CAP_MSMF, "DSHOW": cv2.CAP_DSHOW, "ANY": cv2.CAP_ANY}
    preferred = backend.upper() if backend else "MSMF"
    if preferred not in backend_map:
        preferred = "ANY"
    order = [preferred] + [b for b in ["MSMF", "DSHOW", "ANY"] if b != preferred]
    if device_name:
        name = f"video={device_name}"
        cap = cv2.VideoCapture(name, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fourcc:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            cap.set(cv2.CAP_PROP_FPS, 30)
            if _try_read(cap, attempts=40):
                return cap, "DSHOW", name
            cap.release()
    for b in order:
        cap = cv2.VideoCapture(index, backend_map[b])
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fourcc:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            cap.set(cv2.CAP_PROP_FPS, 30)
            if _try_read(cap, attempts=40):
                return cap, b, index
            cap.release()
    raise RuntimeError("摄像头未打开")

def set_and_check(cap, prop_id, value, name, tol=1.0, delay_ms=120):
    ok = cap.set(prop_id, float(value))
    time.sleep(delay_ms / 1000.0)
    got = cap.get(prop_id)
    success = bool(ok) and got == got and abs(float(got) - float(value)) <= tol
    msg = "成功" if success else "失败"
    try:
        print(f"设置{name}={value} → {msg} | 当前: {got:.2f}")
    except Exception:
        print(f"设置{name}={value} → {msg} | 当前: {got}")
    return success, got

def test_modifications(cap):
    print("初始参数:")
    print_camera_info(cap)
    print("开始测试写入:")
    set_and_check(cap, cv2.CAP_PROP_AUTOFOCUS, 0, "自动对焦")
    for v in [30, 60]:
        set_and_check(cap, cv2.CAP_PROP_FPS, v, "帧率", tol=2.0)
    for v in [20, 60, 100]:
        set_and_check(cap, cv2.CAP_PROP_FOCUS, v, "焦距", tol=2.0)
    ae_vals = [0, 0.25, 1, 0.75]
    for v in ae_vals:
        set_and_check(cap, getattr(cv2, "CAP_PROP_AUTO_EXPOSURE", cv2.CAP_PROP_EXPOSURE), v, "自动曝光", tol=0.5)
    for v in [-6, -4, -2, 0]:
        set_and_check(cap, cv2.CAP_PROP_EXPOSURE, v, "曝光", tol=1.0)
    for v in [64, 128, 192]:
        set_and_check(cap, cv2.CAP_PROP_BRIGHTNESS, v, "亮度", tol=2.0)
    for v in [64, 128, 192]:
        set_and_check(cap, cv2.CAP_PROP_CONTRAST, v, "对比度", tol=2.0)
    for v in [64, 128, 192]:
        set_and_check(cap, cv2.CAP_PROP_SATURATION, v, "饱和度", tol=2.0)
    for v in [-20, 0, 20]:
        set_and_check(cap, cv2.CAP_PROP_HUE, v, "色调", tol=2.0)
    for v in [0, 64, 128]:
        set_and_check(cap, cv2.CAP_PROP_GAIN, v, "增益", tol=2.0)
    set_and_check(cap, getattr(cv2, "CAP_PROP_AUTO_WB", cv2.CAP_PROP_WHITE_BALANCE_BLUE_U), 0, "自动白平衡", tol=0.5)
    for v in [4500, 5500]:
        set_and_check(cap, getattr(cv2, "CAP_PROP_WB_TEMPERATURE", cv2.CAP_PROP_WHITE_BALANCE_BLUE_U), v, "白平衡色温", tol=100.0)
    for v in [4000, 4500, 5000]:
        set_and_check(cap, cv2.CAP_PROP_WHITE_BALANCE_BLUE_U, v, "白平衡B", tol=50.0)
    print("写入后参数:")
    print_camera_info(cap)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--backend", type=str, default="DSHOW")
    p.add_argument("--device_name", type=str, default=None)
    p.add_argument("--fourcc", type=str, default="MJPG")
    args = p.parse_args()
    cap, backend_used, dev_used = open_capture(index=args.index, width=args.width, height=args.height, backend=args.backend, device_name=args.device_name, fourcc=args.fourcc)
    print(f"已打开设备: {dev_used} 后端: {backend_used}")
    test_modifications(cap)
    cap.release()
    print("结束")

if __name__ == "__main__":
    main()
