from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

# Image detection
results = model("image.jpg")
img = results[0].plot()

cv2.imshow("YOLO Image", img)
cv2.waitKey(0)

# Video detection
cap = cv2.VideoCapture("video.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for r in results:
        frame = r.plot()

    cv2.imshow("YOLO Video", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()