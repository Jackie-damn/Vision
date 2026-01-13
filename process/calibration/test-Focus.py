import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# 关闭自动对焦 没用
cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

# 设置手动对焦值（范围依设备不同）
# 常见范围：0–255 或 0–1023
cap.set(cv2.CAP_PROP_FOCUS, 68)

print("AutoFocus=", cap.get(cv2.CAP_PROP_AUTOFOCUS))
print("AutoFocus=", cv2.CAP_PROP_AUTOFOCUS)
print("Focus=", cap.get(cv2.CAP_PROP_FOCUS))

while True:
    ret, frame = cap.read()
    cv2.imshow("cam", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
