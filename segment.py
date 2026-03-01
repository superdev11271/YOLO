from ultralytics import YOLO
import cv2

# Load segmentation model
model = YOLO("models/yolo11n-seg.pt")

# Run inference
results = model("test_data/bus.jpg")

# Plot results (boxes + masks)
annotated = results[0].plot()

cv2.imshow("YOLO11 Segmentation", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()