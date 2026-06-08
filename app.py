import time
import cv2
import numpy as np
from flask import Flask, Response
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import RunningMode
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker, HandLandmarkerOptions,
)
from predict import Predictor

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

hand_landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.IMAGE, num_hands=2,
    min_hand_detection_confidence=0.2, min_tracking_confidence=0.2,
))
predictor = Predictor()

sentence: list[str] = []
buffer: list[str] = []
last_word: str | None = None
last_sign_time = time.time()
CLEAR_DELAY = 5.0

app = Flask(__name__)

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
if cap.isOpened():
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
else:
    print("WARNING: Could not open webcam (index 0)")


def process_frame(frame: np.ndarray) -> np.ndarray:
    global sentence, buffer, last_word, last_sign_time

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame.shape[:2]

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hand_landmarker.detect(mp_image)

    if result.hand_landmarks:
        for lm in result.hand_landmarks:
            for i, j in HAND_EDGES:
                cv2.line(rgb, (int(lm[i].x * w), int(lm[i].y * h)),
                         (int(lm[j].x * w), int(lm[j].y * h)), (0, 255, 0), 2)
            for p in lm:
                cv2.circle(rgb, (int(p.x * w), int(p.y * h)), 4, (255, 0, 0), -1)

        lm = result.hand_landmarks[0]
        coords = []
        for pt in lm:
            coords.extend([pt.x, pt.y, pt.z])
        wrist = lm[0]
        for tip_idx in [4, 8, 12, 16, 20]:
            coords.extend([lm[tip_idx].x - wrist.x, lm[tip_idx].y - wrist.y, lm[tip_idx].z - wrist.z])
        if len(result.hand_landmarks) > 1:
            lm2 = result.hand_landmarks[1]
            for pt in lm2:
                coords.extend([pt.x, pt.y, pt.z])
            wrist2 = lm2[0]
            for tip_idx in [4, 8, 12, 16, 20]:
                coords.extend([lm2[tip_idx].x - wrist2.x, lm2[tip_idx].y - wrist2.y, lm2[tip_idx].z - wrist2.z])
        else:
            coords.extend([0.0] * 78)
        try:
            pred = predictor.predict(coords)
        except Exception:
            pred = None
        if pred is not None:
            last_sign_time = time.time()
            buffer.append(pred.label)
            if len(buffer) > 3:
                buffer.pop(0)
            if len(buffer) == 3 and all(x == buffer[0] for x in buffer):
                if last_word != pred.label:
                    sentence.append(pred.label)
                    last_word = pred.label
    else:
        cv2.putText(rgb, "No hand detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    if time.time() - last_sign_time > CLEAR_DELAY:
        sentence.clear()
        buffer.clear()
        last_word = None

    text = " ".join(sentence)
    if text:
        overlay = rgb.copy()
        cv2.rectangle(overlay, (0, h - 65), (w, h), (0, 0, 0), -1)
        rgb = cv2.addWeighted(overlay, 0.6, rgb, 0.4, 0)
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        cv2.putText(rgb, text, ((w - size[0]) // 2, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    ret, jpeg = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                             [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes()


@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + process_frame(frame) + b'\r\n'
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/')
def index():
    return '''<!DOCTYPE html>
<html>
<head><title>HandSign</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#111;display:flex;justify-content:center;align-items:center;height:100vh;font-family:system-ui,sans-serif}
img{max-width:100%;max-height:100vh;display:block}
</style>
</head>
<body>
<img src="/video_feed">
</body>
</html>'''


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, threaded=True)
