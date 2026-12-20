
import cv2
import numpy as np
import ncnn
import time
from pathlib import Path

MODEL_DIR = Path(
    r"D:\pet_detection\runs\detect\yolo11n_pet_v1\weights\best_ncnn_model"
)

IMAGE_PATH = Path(
    r"D:\pet_detection\dataset\images\val\00129ccb99612727.jpg"

)

INPUT_SIZE = 640

# 1. Load model
net = ncnn.Net()

print("Loading NCNN model...")
print("Parameter:", net.load_param(str(MODEL_DIR / "model.ncnn.param")))
print("Weights:", net.load_model(str(MODEL_DIR / "model.ncnn.bin")))

# 2. Read image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Cannot read image: {IMAGE_PATH}")

original_h, original_w = image.shape[:2]
print("Original image:", image.shape)

# 3. Letterbox preprocessing
scale = min(INPUT_SIZE / original_w, INPUT_SIZE / original_h)

new_w = round(original_w * scale)
new_h = round(original_h * scale)

resized = cv2.resize(image, (new_w, new_h))

pad_w = INPUT_SIZE - new_w
pad_h = INPUT_SIZE - new_h

left = pad_w // 2
right = pad_w - left
top = pad_h // 2
bottom = pad_h - top

letterboxed = cv2.copyMakeBorder(
    resized,
    top,
    bottom,
    left,
    right,
    cv2.BORDER_CONSTANT,
    value=(114, 114, 114)
)

print("Letterboxed image:", letterboxed.shape)
print("Padding:", left, top, right, bottom)

# 4. Convert BGR pixels to RGB NCNN Mat
input_mat = ncnn.Mat.from_pixels(
    letterboxed,
    ncnn.Mat.PixelType.PIXEL_BGR2RGB,
    INPUT_SIZE,
    INPUT_SIZE
)

print("NCNN input dimensions:", input_mat.dims)
print("NCNN input width:", input_mat.w)
print("NCNN input height:", input_mat.h)
print("NCNN input channels:", input_mat.c)

# 5. Normalise
input_mat.substract_mean_normalize(
    [0.0, 0.0, 0.0],
    [1 / 255.0, 1 / 255.0, 1 / 255.0]
)

# 6. Run one inference
extractor = net.create_extractor()

ret = extractor.input("in0", input_mat)
print("Input return code:", ret)

start = time.perf_counter()
ret, output = extractor.extract("out0")
latency_ms = (time.perf_counter() - start) * 1000

print("Extraction return code:", ret)
print("Inference latency:", round(latency_ms, 3), "ms")

# 7. Inspect output
if ret != 0:
    raise RuntimeError(f"NCNN inference failed: {ret}")

output_array = output.numpy()

print("Output shape:", output_array.shape)
print("Output dtype:", output_array.dtype)
print("All output values finite:", np.isfinite(output_array).all())
print("Output minimum:", np.nanmin(output_array))
print("Output maximum:", np.nanmax(output_array))
print("\n--- OUTPUT TENSOR ANALYSIS ---")

for i in range(output_array.shape[0]):
    row = output_array[i]
    print(
        f"Row {i}: "
        f"min={row.min():.6f}, "
        f"max={row.max():.6f}, "
        f"mean={row.mean():.6f}"
    )

# Inspect the highest values in the final two rows
for class_index in range(2):
    scores = output_array[4 + class_index]
    top_indices = np.argsort(scores)[-5:][::-1]

    print(f"\nClass {class_index} top candidates:")

    for idx in top_indices:
        print(
            f"Candidate={idx}, "
            f"score={scores[idx]:.6f}, "
            f"values={output_array[:, idx]}"
        )

# 8. Release resources
del output_array
del output
del extractor
del input_mat
net.clear()

print("Inference test completed.")


