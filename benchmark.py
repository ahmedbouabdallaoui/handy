import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import RunningMode
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker, HandLandmarkerOptions,
)
from predict import Predictor

predictor = Predictor()
hand_landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.IMAGE, num_hands=2,
    min_hand_detection_confidence=0.3, min_tracking_confidence=0.3,
))

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open webcam, using a blank test frame...")
    test_img = np.zeros((480, 640, 3), dtype=np.uint8)
else:
    ret, test_img = cap.read()
    cap.release()
    if not ret:
        test_img = np.zeros((480, 640, 3), dtype=np.uint8)

print(f"Test frame shape: {test_img.shape}")

# Benchmark MediaPipe inference
times = []
rgb = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
for _ in range(100):
    t0 = time.perf_counter()
    result = hand_landmarker.detect(mp_image)
    times.append(time.perf_counter() - t0)

print(f"MediaPipe inference: {np.mean(times)*1000:.1f}ms avg ({1000/np.mean(times):.0f} FPS)")

# Benchmark model prediction
if result.hand_landmarks:
    coords = []
    for pt in result.hand_landmarks[0]:
        coords.extend([pt.x, pt.y, pt.z])
    if len(result.hand_landmarks) > 1:
        for pt in result.hand_landmarks[1]:
            coords.extend([pt.x, pt.y, pt.z])
    else:
        coords.extend([0.0] * 63)

    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        pred = predictor.predict(coords)
        times.append(time.perf_counter() - t0)
    print(f"Model prediction: {np.mean(times)*1000:.3f}ms avg ({1000/np.mean(times):.0f} predictions/s)")
else:
    print("No hand detected in test frame, skipping prediction benchmark")
    print("Run again with webcam and a hand visible for full benchmark")

hand_landmarker.close()
