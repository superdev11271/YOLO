import os
import argparse
import time
from typing import Tuple

import cv2
import numpy as np
import onnxruntime as ort


class YoloClassify:
    def __init__(self, model_path: str, device: str = "CPU") -> None:
        assert os.path.isfile(model_path), f"Model not found: {model_path}"
        assert model_path.lower().endswith(".onnx"), "Model path must be an ONNX file (.onnx)"
        assert device in ("CPU", "GPU"), "device must be CPU or GPU"

        self.model_path = model_path
        self.device = device

        providers = ["CPUExecutionProvider"] if device == "CPU" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        shape = self.session.get_inputs()[0].shape
        h, w = shape[2], shape[3]
        self.inputs_shape = (int(h), int(w)) if isinstance(h, int) and isinstance(w, int) else (224, 224)

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

    def pre_process(self, image: np.ndarray) -> np.ndarray:
        size = self.inputs_shape[0]
        h, w = image.shape[:2]
        if w <= h:
            new_w, new_h = size, int(size * h / w)
        else:
            new_w, new_h = int(size * w / h), size
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        left = int(round((new_w - size) / 2.0))
        top = int(round((new_h - size) / 2.0))
        crop = resized[top : top + size, left : left + size]
        blob = cv2.dnn.blobFromImage(
            crop,
            scalefactor=1.0 / 255.0,
            mean=(0, 0, 0),
            swapRB=True,
        )
        return blob.astype(np.float32)

    def post_process(self, output: np.ndarray) -> Tuple[int, float]:
        output = np.squeeze(output).astype(np.float32)
        return np.argmax(output), np.max(output)

    def predict(self, image: np.ndarray) -> Tuple[int, float]:
        inp = self.pre_process(image)
        inputs = {name: inp for name in self.input_names}
        outputs = self.session.run(self.output_names, inputs)
        return self.post_process(outputs[0])

    def plot(
        self,
        image: np.ndarray,
        class_id: int,
        score: float,
        font_scale: float = 0.8,
        thickness: int = 2,
        text_color: Tuple[int, int, int] = (0, 255, 0),
        bg_color: Tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        out = image.copy()
        label = f"{class_id}  {score:.3f}"
        (fw, fh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        x, y = 10, 30
        cv2.rectangle(out, (x, y - fh - baseline), (x + fw, y + baseline), bg_color, -1)
        cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness)
        return out


def main():
    parser = argparse.ArgumentParser(description="YOLO11n classification ONNX inference")
    parser.add_argument("--model", "-m", required=True, help="Path to ONNX model (.onnx)")
    parser.add_argument("--input", "-i", required=True, help="Path to input image")
    parser.add_argument("--device", choices=("CPU", "GPU"), default="GPU", help="Device")
    args = parser.parse_args()

    assert os.path.isfile(args.input), f"Input not found: {args.input}"
    image = cv2.imread(args.input)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {args.input}")

    model = YoloClassify(model_path=args.model, device=args.device)

    start = time.perf_counter()
    class_id, score = model.predict(image)
    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"class: {class_id}  score: {score:.4f}  ({elapsed_ms:.2f} ms)")

    out = model.plot(image, class_id, score)

    cv2.imshow("YOLO11 classification", out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
