import argparse
import cv2
import numpy as np
import onnxruntime as ort

class YoloDetect:
    def __init__(self, onnx_model: str, confidence_thres: float, iou_thres: float):
        self.onnx_model = onnx_model
        self.confidence_thres = confidence_thres
        self.iou_thres = iou_thres

        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(self.onnx_model, providers=providers or available)
        model_inputs = self.session.get_inputs()
        input_shape = model_inputs[0].shape
        self.input_height = int(input_shape[2])
        self.input_width = int(input_shape[3])
        self._input_name = model_inputs[0].name

        self.classes = (
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
            "truck", "boat", "traffic light", "fire hydrant", "stop sign",
            "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
            "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
            "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
            "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
            "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
            "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
            "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
            "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
            "hair drier", "toothbrush",
        )

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        self.img_height, self.img_width = img.shape[:2]
        shape = img.shape[:2]
        r = min(self.input_width / shape[0], self.input_height / shape[1])
        new_unpad = round(shape[1] * r), round(shape[0] * r)
        dw, dh = (self.input_height - new_unpad[0]) / 2, (self.input_width - new_unpad[1]) / 2
        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        self.pad = (top, left)
        image_data = cv2.dnn.blobFromImage(
            img, 1 / 255.0, (self.input_width, self.input_height), (0, 0, 0), swapRB=True
        )
        return image_data

    def postprocess(self, output: list[np.ndarray]) -> list[dict]:
        preds = np.squeeze(output[0])
        if preds.ndim == 1:
            preds = np.expand_dims(preds, 0)

        # New-version end-to-end output only: [1, N, 6] or [N, 6]
        # Each row is [x1, y1, x2, y2, score, class_id].
        if preds.ndim != 2 or preds.shape[1] != 6:
            raise ValueError(f"Expected end-to-end output shape [N,6], got {preds.shape}")

        rows = preds.shape[0]
        boxes = []
        scores = []
        class_ids = []

        gain = min(self.input_height / self.img_height, self.input_width / self.img_width)

        for i in range(rows):
            row = preds[i]
            score = float(row[4])
            if score < self.confidence_thres:
                continue

            class_id = int(row[5])
            x1 = (float(row[0]) - self.pad[1]) / gain
            y1 = (float(row[1]) - self.pad[0]) / gain
            x2 = (float(row[2]) - self.pad[1]) / gain
            y2 = (float(row[3]) - self.pad[0]) / gain

            left = int(max(0, min(self.img_width - 1, x1)))
            top = int(max(0, min(self.img_height - 1, y1)))
            right = int(max(0, min(self.img_width - 1, x2)))
            bottom = int(max(0, min(self.img_height - 1, y2)))
            width = max(0, right - left)
            height = max(0, bottom - top)
            if width == 0 or height == 0:
                continue

            class_ids.append(class_id)
            scores.append(score)
            boxes.append([left, top, width, height])

        result = []
        for idx in range(len(boxes)):
            result.append({
                "box": boxes[idx],
                "class_id": class_ids[idx],
                "conf": scores[idx],
            })
        return result

    def predict(self, image: np.ndarray) -> list[dict]:
        img_data = self.preprocess(image)
        outputs = self.session.run(None, {self._input_name: img_data})
        return self.postprocess(outputs)

    def draw_detections(self, img: np.ndarray, detections: list[dict]) -> np.ndarray:
        out = img.copy()
        for d in detections:
            box = d["box"]
            score = d["conf"]
            class_id = d["class_id"]
            x1, y1, w, h = box
            cv2.rectangle(out, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), (0, 255, 0), 2)
            label = f"{self.classes[class_id]}: {score:.2f}"
            (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_x1 = max(0, min(x1, img.shape[1] - label_width))
            # Prefer drawing above box; if not enough space, draw below
            top_y0 = y1 - label_height - 4
            if top_y0 >= 0:
                label_y0 = top_y0
                label_y1 = y1
            else:
                label_y0 = min(img.shape[0] - label_height - 4, y1 + 4)
                label_y1 = label_y0 + label_height + 4
            cv2.rectangle(out, (label_x1, label_y0), (label_x1 + label_width, label_y1), (0, 255, 0), -1)
            cv2.putText(out, label, (label_x1, label_y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolo11n.onnx", help="Input your ONNX model.")
    parser.add_argument("--img", type=str, default="bus.jpg", help="Path to input image.")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    args = parser.parse_args()

    detection = YoloDetect(args.model, args.conf_thres, args.iou_thres)
    img = cv2.imread(args.img)
    detections = detection.predict(img)
    img = detection.draw_detections(img, detections)

    cv2.imshow("Output", img)
    cv2.waitKey(0)
