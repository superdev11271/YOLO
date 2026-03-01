from ultralytics import YOLO

# Load the YOLO model from local .pt file
model = YOLO("models/yolo11n-seg.pt")  # Replace with your model path

# Export the model to ONNX format
model.export(format="onnx",opset=17)

# You can also specify export directory like:
# model.export(format="onnx", opset=12, path="exported_model.onnx")
