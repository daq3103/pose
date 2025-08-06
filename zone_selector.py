import cv2
import json

points = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Selected point: ({x}, {y})")
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Select Zone", img)

cap = cv2.VideoCapture("hp_3p30.mp4")
ret, img = cap.read()
cap.release()

if not ret:
    print("Không đọc được frame từ video!")
    exit()

cv2.imshow("Select Zone", img)
cv2.setMouseCallback("Select Zone", click_event)

print("Click chuột trái để chọn các điểm vùng cấm. Nhấn 'q' để kết thúc và lưu.")

while True:
    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cv2.destroyAllWindows()

with open("illegal_zone.json", "w") as f:
    json.dump(points, f)
print("Các điểm vùng cấm đã được lưu vào illegal_zone.json:", points)