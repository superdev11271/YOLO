from ultralytics import YOLO
import cv2

# Load YOLO11n model (nano version)
model = YOLO("models/yolo11n-cls.pt")   # will auto-download if not present

# Run inference
results = model("test_data/bus.jpg")   # path to image

# Draw detections
annotated = results[0].plot()

# Show image
cv2.imshow("YOLO11 Classification", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()