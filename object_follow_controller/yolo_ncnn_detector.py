import json

import cv2
import ncnn
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String


MODEL_DIR = "/root/best_ncnn_model"
CLASS_NAMES = ("Dog", "Cat")
INPUT_SIZE = 640
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45


def class_aware_nms(boxes, scores, class_ids):
    kept = []

    for class_id in np.unique(class_ids):
        indices = np.flatnonzero(class_ids == class_id)
        indices = indices[np.argsort(scores[indices])[::-1]]

        # Bound NMS work if a frame produces many candidates.
        indices = indices[:300]

        while indices.size:
            current = indices[0]
            kept.append(current)
            rest = indices[1:]
            if not rest.size:
                break

            xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])

            intersection = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            area_current = (
                (boxes[current, 2] - boxes[current, 0])
                * (boxes[current, 3] - boxes[current, 1])
            )
            area_rest = (
                (boxes[rest, 2] - boxes[rest, 0])
                * (boxes[rest, 3] - boxes[rest, 1])
            )
            iou = intersection / (area_current + area_rest - intersection + 1e-6)
            indices = rest[iou <= NMS_THRESHOLD]

    return kept


class YoloNcnnDetector(Node):
    def __init__(self):
        super().__init__("yolo_ncnn_detector")

        self.bridge = CvBridge()
        self.net = ncnn.Net()
        self.net.opt.num_threads = 2

        param_path = f"{MODEL_DIR}/model.ncnn.param"
        weights_path = f"{MODEL_DIR}/model.ncnn.bin"
        if self.net.load_param(param_path) != 0:
            raise RuntimeError(f"Could not load {param_path}")
        if self.net.load_model(weights_path) != 0:
            raise RuntimeError(f"Could not load {weights_path}")

        self.detections_pub = self.create_publisher(String, "/yolo/detections", 10)
        self.image_pub = self.create_publisher(Image, "/yolo/annotated", 1)
        self.frame_count = 0

        self.subscription = self.create_subscription(
            Image, "/image_raw", self.image_callback, QoSProfile(depth=1)
        )
        self.get_logger().info(
            "NCNN detector ready: /image_raw -> /yolo/detections and /yolo/annotated"
        )

    def image_callback(self, msg):
        self.frame_count += 1
        if self.frame_count % 3:
            return

        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            height, width = rgb.shape[:2]

            scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
            resized_w = round(width * scale)
            resized_h = round(height * scale)
            resized = cv2.resize(rgb, (resized_w, resized_h))

            pad_x = (INPUT_SIZE - resized_w) // 2
            pad_y = (INPUT_SIZE - resized_h) // 2
            letterboxed = np.full(
                (INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8
            )
            letterboxed[
                pad_y:pad_y + resized_h,
                pad_x:pad_x + resized_w
            ] = resized

            chw = np.ascontiguousarray(
                letterboxed.transpose(2, 0, 1).astype(np.float32) / 255.0
            )

            with self.net.create_extractor() as extractor:
                extractor.input("in0", ncnn.Mat(chw).clone())
                code, output = extractor.extract("out0")

            if code != 0:
                raise RuntimeError(f"NCNN extract returned {code}")

            prediction = np.asarray(output, dtype=np.float32).copy()
            if prediction.shape[0] == 6:
                prediction = prediction.T
            elif prediction.shape[-1] != 6:
                raise RuntimeError(f"Unexpected model output shape {prediction.shape}")

            class_scores = prediction[:, 4:6]
            class_ids = class_scores.argmax(axis=1)
            scores = class_scores.max(axis=1)
            valid = scores >= CONF_THRESHOLD

            candidates = prediction[valid, :4]
            scores = scores[valid]
            class_ids = class_ids[valid]

            if candidates.size:
                cx, cy, box_w, box_h = candidates.T
                boxes = np.column_stack((
                    cx - box_w / 2,
                    cy - box_h / 2,
                    cx + box_w / 2,
                    cy + box_h / 2,
                ))
                boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, INPUT_SIZE)
                boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, INPUT_SIZE)
                kept = class_aware_nms(boxes, scores, class_ids)
            else:
                boxes = np.empty((0, 4), dtype=np.float32)
                kept = []

            detections = []
            annotated = rgb.copy()

            for index in kept:
                x1, y1, x2, y2 = boxes[index]
                x1 = int(np.clip((x1 - pad_x) / scale, 0, width - 1))
                y1 = int(np.clip((y1 - pad_y) / scale, 0, height - 1))
                x2 = int(np.clip((x2 - pad_x) / scale, 0, width - 1))
                y2 = int(np.clip((y2 - pad_y) / scale, 0, height - 1))

                name = CLASS_NAMES[int(class_ids[index])]
                score = float(scores[index])
                detections.append({
                    "class": name,
                    "confidence": round(score, 4),
                    "box_xyxy": [x1, y1, x2, y2],
                })

                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    annotated, f"{name} {score:.2f}", (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
                )

            detection_msg = String()
            detection_msg.data = json.dumps({"detections": detections})
            self.detections_pub.publish(detection_msg)

            image_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="rgb8")
            image_msg.header = msg.header
            self.image_pub.publish(image_msg)

            if self.frame_count % 90 == 0:
                self.get_logger().info(
                    f"Processed frames; detections in latest frame: {len(detections)}"
                )

        except Exception as exc:
            self.get_logger().error(f"Frame processing failed: {exc}")


def main(args=None):
    rclpy.init(args=args)
    node = YoloNcnnDetector()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
