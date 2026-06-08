# HandSign

Real-time ASL (American Sign Language) finger spelling recognition using MediaPipe and a trained SVM classifier.

## Overview

Captures webcam video, detects hand landmarks via MediaPipe HandLandmarker, and predicts the signed letter in real time. The predicted letters form a sentence displayed on the video feed, which auto-clears after 5 seconds of no detection.

## Features

- Real-time hand landmark detection (supports 1 or 2 hands)
- ASL letter recognition via SVM classifier
- Flask web UI streaming the annotated video feed
- Data collection from Kaggle ASL Alphabet dataset and WLASL
- Data augmentation and model training pipeline

## Project Structure

| Path            | Description                              |
|-----------------|------------------------------------------|
| `app.py`        | Flask web app with live video feed       |
| `predict.py`    | Predictor wrapping the trained model     |
| `train.py`      | Model training pipeline (SVM/RF)         |
| `collect.py`    | Data collection from Kaggle & WLASL      |
| `models/`       | Trained model files (`.pkl`)             |
| `data/`         | Landmark CSV datasets                    |

## Setup

```bash
pip install -r requirements.txt
```

Download the MediaPipe hand landmarker model:

```bash
wget -O hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Train the model:

```bash
python train.py
```

Run the app:

```bash
python app.py
```

Open `http://localhost:7860` in a browser.

## Data Collection

```bash
# Collect ASL letter landmarks from Kaggle
python collect.py --letters-only

# Collect word landmarks from WLASL
python collect.py --words=hello,thank_you --wlasl-json=/path/to/WLASL_v0.3.json
```

## License

MIT
