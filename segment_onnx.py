from __future__ import annotations

import argparse
from typing import NamedTuple

import cv2
import numpy as np
import onnxruntime as ort


def scale_boxes(boxes: np.ndarray, input_shape: tuple, output_shape: tuple) -> np.ndarray:
    output_shape = output_shape[:2]
    gain = min(input_shape[0] / output_shape[0], input_shape[1] / output_shape[1])
    pad = (input_shape[1] - output_shape[1] * gain) / 2, (input_shape[0] - output_shape[0] * gain) / 2
    boxes = np.copy(boxes)
    boxes[..., [0, 2]] -= pad[0]
    boxes[..., [1, 3]] -= pad[1]
    boxes[..., :4] /= gain
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, output_shape[1])
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, output_shape[0])
    return boxes


def crop_mask(masks: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    n, h, w = masks.shape
    x1, y1, x2, y2 = np.split(boxes[..., :4], 4, axis=1)
    x1 = np.expand_dims(x1, 2)
    y1 = np.expand_dims(y1, 2)
    x2 = np.expand_dims(x2, 2)
    y2 = np.expand_dims(y2, 2)
    r = np.arange(w)[None, None, :]
    c = np.arange(h)[None, :, None]
    cropped_masks = masks * ((r >= x1) & (r < x2) & (c >= y1) & (c < y2))
    return cropped_masks


def scale_mask(mask: np.ndarray, input_shape: tuple, output_shape: tuple) -> np.ndarray:
    output_shape = output_shape[:2]
    gain = min(input_shape[0] / output_shape[0], input_shape[1] / output_shape[1])
    pad = (input_shape[1] - output_shape[1] * gain) / 2, (input_shape[0] - output_shape[0] * gain) / 2
    pad_y, pad_x = int(pad[1]), int(pad[0])
    mask = mask[pad_y : mask.shape[0] - pad_y, pad_x : mask.shape[1] - pad_x]
    return cv2.resize(mask, (output_shape[1], output_shape[0]), interpolation=cv2.INTER_LINEAR)


class SegObject(NamedTuple):
    box: np.ndarray
    mask: np.ndarray
    class_id: int
    conf: float


class YoloSegment:
    def __init__(self, onnx_model: str, conf: float = 0.25, iou: float = 0.7):
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(onnx_model, providers=providers or available)
        inp_shape = self.session.get_inputs()[0].shape
        try:
            self.imgsz = (int(inp_shape[2]), int(inp_shape[3]))
        except (TypeError, ValueError):
            self.imgsz = (640, 640)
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
        self.conf = conf
        self.iou = iou

    def preprocess(self, img: np.ndarray, new_shape: tuple[int, int]) -> np.ndarray:
        shape = img.shape[:2]
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = round(shape[1] * r), round(shape[0] * r)
        dw, dh = (new_shape[1] - new_unpad[0]) / 2, (new_shape[0] - new_unpad[1]) / 2
        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = cv2.dnn.blobFromImage(img, scalefactor=1 / 255.0, swapRB=True, ddepth=cv2.CV_32F)
        return blob

    def predict(self, img: np.ndarray) -> list[SegObject]:
        self._orig_shape = img.shape[:2]
        prep_img = self.preprocess(img, self.imgsz)
        outs = self.session.run(None, {self.session.get_inputs()[0].name: prep_img})
        return self.postprocess(outs)

    def postprocess(self, outs: list) -> list[SegObject]:
        if len(outs) < 2:
            raise ValueError("Expected two outputs: detections and mask proto.")

        det = np.squeeze(outs[0]).astype(np.float32)
        proto = np.squeeze(outs[1]).astype(np.float32)

        # New-version end-to-end segmentation output only:
        # det shape: [N, 6 + mask_dim] -> [x1, y1, x2, y2, score, class_id, ...mask_coeffs]
        if det.ndim == 1:
            det = np.expand_dims(det, 0)
        if det.ndim != 2 or det.shape[1] < 7:
            raise ValueError(f"Expected detection output shape [N, 6+mask_dim], got {det.shape}")

        mask_dim = det.shape[1] - 6
        if proto.ndim != 3:
            raise ValueError(f"Expected proto shape [mask_dim, mh, mw], got {proto.shape}")
        if proto.shape[0] != mask_dim:
            raise ValueError(
                f"Mask coeff dim mismatch: det has {mask_dim}, proto has {proto.shape[0]}"
            )

        input_shape = self.imgsz
        output_shape = self._orig_shape

        keep = det[:, 4] > self.conf
        det = det[keep]
        if det.shape[0] == 0:
            return []

        boxes_input = det[:, :4].copy()  # x1, y1, x2, y2 in letterboxed input coords
        scores = det[:, 4].copy()
        class_ids = det[:, 5].astype(np.int32)
        masks_in = det[:, 6:]

        # Map boxes from letterboxed input scale to original image scale.
        boxes_scaled = np.concatenate([boxes_input, scores[:, None], class_ids[:, None]], axis=1)
        boxes_scaled = scale_boxes(boxes_scaled, input_shape, output_shape)
        boxes_orig = boxes_scaled[:, :4]
        scores = boxes_scaled[:, 4]
        class_ids = boxes_scaled[:, 5].astype(np.int32)

        c, mh, mw = proto.shape
        masks = (masks_in @ proto.reshape(c, -1)).reshape(-1, mh, mw)

        # Crop masks in proto resolution using boxes in input-image scale.
        downsampled_bboxes = boxes_input.copy()
        downsampled_bboxes[:, 0] *= mw / input_shape[1]
        downsampled_bboxes[:, 2] *= mw / input_shape[1]
        downsampled_bboxes[:, 1] *= mh / input_shape[0]
        downsampled_bboxes[:, 3] *= mh / input_shape[0]
        masks = crop_mask(masks, downsampled_bboxes)

        resized_masks = []
        for k in range(len(masks)):
            mask = cv2.resize(masks[k], (input_shape[1], input_shape[0]), interpolation=cv2.INTER_LINEAR)
            mask = scale_mask(mask, input_shape, output_shape)
            resized_masks.append(mask)
        resized_masks = (np.array(resized_masks) > 0).astype(np.uint8)

        results = []
        for k in range(len(boxes_scaled)):
            cls_id = int(class_ids[k])
            if cls_id < 0:
                cls_id = 0
            elif cls_id >= len(self.classes):
                cls_id = len(self.classes) - 1
            results.append(SegObject(
                box=boxes_orig[k, :4],
                mask=resized_masks[k],
                class_id=cls_id,
                conf=float(scores[k]),
            ))
        return results

    def draw_segmentation(
        self,
        results: list[SegObject],
        img: np.ndarray,
        names: dict | list | tuple | None = None,
    ) -> np.ndarray:
        img = img.copy()
        names = names if names is not None else self.classes
        names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else (names or {})
        colors_arr = [
            (56, 189, 255), (255, 56, 96), (56, 255, 204), (255, 204, 56),
            (204, 56, 255), (56, 96, 255), (255, 56, 204), (96, 255, 56),
        ]
        for i, r in enumerate(results):
            m = (r.mask > 0).astype(np.uint8)
            if m.sum() > 0:
                color = colors_arr[i % len(colors_arr)]
                colored = np.zeros((*m.shape, 3), dtype=np.uint8)
                colored[m > 0] = color
                img = cv2.addWeighted(colored, 0.6, img, 1, 0)
        for i, r in enumerate(results):
            x1, y1, x2, y2 = int(r.box[0]), int(r.box[1]), int(r.box[2]), int(r.box[3])
            name = names.get(r.class_id, str(r.class_id))
            label = f"{name} {r.conf:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_x1 = max(0, min(x1, img.shape[1] - tw))
            top_y0 = y1 - th - 4
            if top_y0 >= 0:
                label_y0 = top_y0
                label_y1 = y1
            else:
                label_y0 = min(img.shape[0] - th - 4, y2 + 4)
                label_y1 = label_y0 + th + 4
            cv2.rectangle(img, (label_x1, label_y0), (label_x1 + tw, label_y1), (0, 255, 0), -1)
            cv2.putText(img, label, (label_x1, label_y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return img


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("--source", type=str, default=str("image.jpg"), help="Path to input image")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    args = parser.parse_args()

    model = YoloSegment(args.model, args.conf, args.iou)
    img = cv2.imread(args.source)
    results = model.predict(img)
    cv2.imshow("Segmented Image", model.draw_segmentation(results, img))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
