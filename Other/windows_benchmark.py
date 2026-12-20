
import cv2
import numpy as np
import ncnn
import time
from pathlib import Path

BASE = Path(
    r"D:\pet_detection\runs\detect\yolo11n_pet_v1\weights\best_ncnn_model"
)

IMAGE = Path(
    r"D:\pet_detection\dataset\images\val\00129ccb99612727.jpg"
)

SIZE = 640

net = ncnn.Net()
assert net.load_param(str(BASE / "model.ncnn.param")) == 0
assert net.load_model(str(BASE / "model.ncnn.bin")) == 0

image = cv2.imread(str(IMAGE))
h, w = image.shape[:2]

scale = min(SIZE / w, SIZE / h)
nw, nh = round(w * scale), round(h * scale)

resized = cv2.resize(image, (nw, nh))

pad_w, pad_h = SIZE - nw, SIZE - nh
left, top = pad_w // 2, pad_h // 2

letterbox = cv2.copyMakeBorder(
    resized, top, pad_h-top, left, pad_w-left,
    cv2.BORDER_CONSTANT, value=(114, 114, 114)
)

mat = ncnn.Mat.from_pixels(
    letterbox,
    ncnn.Mat.PixelType.PIXEL_BGR2RGB,
    SIZE,
    SIZE
)

mat.substract_mean_normalize(
    [0, 0, 0], [1/255, 1/255, 1/255]
)

def inference():
    ex = net.create_extractor()

    assert ex.input("in0", mat) == 0

    ret, output = ex.extract("out0")
    assert ret == 0

    result = output.numpy()
    assert np.isfinite(result).all()

    del result, output, ex

print("Running 10 warm-up inferences...")
for _ in range(10):
    inference()

print("Running 100 measured inferences...")

times = []

for _ in range(100):
    start = time.perf_counter()
    inference()
    times.append((time.perf_counter() - start) * 1000)

times = np.array(times)

print("\n===== WINDOWS NCNN BENCHMARK =====")
print("Iterations:", len(times))
print("Mean latency:", round(float(np.mean(times)), 3), "ms")
print("Median latency:", round(float(np.median(times)), 3), "ms")
print("P95 latency:", round(float(np.percentile(times, 95)), 3), "ms")
print("Minimum latency:", round(float(np.min(times)), 3), "ms")
print("Maximum latency:", round(float(np.max(times)), 3), "ms")
print("Inference-only FPS:", round(1000 / float(np.mean(times)), 2))

np.savetxt(
    r"D:\pet_detection\windows_benchmark_times_ms.csv",
    times,
    delimiter=","
)

print("Raw timings saved to windows_benchmark_times_ms.csv")

del mat
net.clear()
