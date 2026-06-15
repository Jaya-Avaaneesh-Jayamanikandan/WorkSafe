from ultralytics import YOLO
import cv2
import time

# Load trained model
model = YOLO("runs/detect/train/weights/best.pt")

# --- Choose input source ---
# 0 = webcam, or provide a path to video file
SOURCE = "testing/video2.mp4"

# Open camera or video
cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    raise IOError("❌ Cannot open video or camera.")

print("✅ Application Running")
time.sleep(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO inference (conf threshold adjusts sensitivity)
    results = model.predict(source=frame, conf=0.25, verbose=False)

    # Visualize results on frame
    annotated_frame = results[0].plot()

    # Display frame
    cv2.imshow("🔥 Fire & Smoke Detection", annotated_frame)

    # Exit on ESC or 'q'
    key = cv2.waitKey(1) & 0xFF
    if key in [27, ord('q')]:
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Detection stopped.")
