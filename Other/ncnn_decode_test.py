
import cv2
import numpy as np
import ncnn
from pathlib import Path

MODEL_DIR = Path(
    r"D:\pet_detection\runs\detect\yolo11n_pet_v1\weights\best_ncnn_model"
)

IMAGE_PATH = Path(
    r"D:\pet_detection\dataset\images\val\00129ccb99612727.jpg"
)

OUTPUT_PATH = Path(
    r"D:\pet_detection\ncnn_cat_detection.jpg"
)

INPUT_SIZE = 640
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45

# Load image
image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise FileNotFoundError(IMAGE_PATH)

original_h, original_w = image.shape[:2]

# Letterbox
scale = min(INPUT_SIZE / original_w, INPUT_SIZE / original_h)

new_w = round(original_w * scale)
new_h = round(original_h * scale)

resized = cv2.resize(image, (new_w, new_h))

pad_w = INPUT_SIZE - new_w
pad_h = INPUT_SIZE - new_h

left = pad_w // 2
top = pad_h // 2

letterboxed = cv2.copyMakeBorder(
    resized,
    top,
    pad_h - top,
    left,
    pad_w - left,
    cv2.BORDER_CONSTANT,
    value=(114, 114, 114)
)

# Load NCNN model
net = ncnn.Net()
assert net.load_param(str(MODEL_DIR / "model.ncnn.param")) == 0
assert net.load_model(str(MODEL_DIR / "model.ncnn.bin")) == 0

input_mat = ncnn.Mat.from_pixels(
    letterboxed,
    ncnn.Mat.PixelType.PIXEL_BGR2RGB,
    INPUT_SIZE,
    INPUT_SIZE
)

input_mat.substract_mean_normalize(
    [0, 0, 0],
    [1 / 255, 1 / 255, 1 / 255]
)

extractor = net.create_extractor()
assert extractor.input("in0", input_mat) == 0

ret, output = extractor.extract("out0")
assert ret == 0

predictions = output.numpy()

# Decode detections
class_names = ["Dog", "Cat"]
detections = []

for class_id in range(2):

    scores = predictions[4 + class_id]

    for i in range(scores.size):

        confidence = float(scores[i])

        if confidence < CONF_THRESHOLD:
            continue

        cx, cy, w, h = predictions[:4, i]

        x1 = (cx - w / 2 - left) / scale
        y1 = (cy - h / 2 - top) / scale
        x2 = (cx + w / 2 - left) / scale
        y2 = (cy + h / 2 - top) / scale

        x1 = max(0, min(original_w - 1, int(x1)))
        y1 = max(0, min(original_h - 1, int(y1)))
        x2 = max(0, min(original_w - 1, int(x2)))
        y2 = max(0, min(original_h - 1, int(y2)))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": class_id,
            "confidence": confidence,
            "box": [x1, y1, x2 - x1, y2 - y1]
        })

# Apply NMS separately for each class
final_detections = []

for class_id in range(2):

    class_detections = [
        d for d in detections if d["class_id"] == class_id
    ]

    if not class_detections:
        continue

    boxes = [d["box"] for d in class_detections]
    scores = [d["confidence"] for d in class_detections]

    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        CONF_THRESHOLD,
        NMS_THRESHOLD
    )

    for idx in np.array(indices).flatten():
        final_detections.append(class_detections[int(idx)])

# Draw final detections
for detection in final_detections:

    x, y, w, h = detection["box"]
    confidence = detection["confidence"]
    class_name = class_names[detection["class_id"]]

    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (255, 255, 0),
        2
    )

    label = f"{class_name} {confidence:.3f}"

    cv2.putText(
        image,
        label,
        (x, max(20, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    print(label, "Box:", x, y, w, h)

cv2.imwrite(str(OUTPUT_PATH), image)

print("\nTotal detections after NMS:", len(final_detections))
print("Saved:", OUTPUT_PATH)

del predictions
del output
del extractor
del input_mat
net.clear()
