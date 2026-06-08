import csv
import json
import os
import subprocess
import tempfile
import urllib.request

import cv2
import kagglehub
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import RunningMode
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker, HandLandmarkerOptions,
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


def _create_landmarker() -> HandLandmarker:
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
    )
    return HandLandmarker.create_from_options(options)


def _extract_two_hand_landmarks(landmarker: HandLandmarker, rgb: np.ndarray) -> list[float] | None:
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.hand_landmarks:
        return None

    # First hand landmarks (always present if we get here)
    coords = []
    for pt in result.hand_landmarks[0]:
        coords.extend([pt.x, pt.y, pt.z])

    # Second hand landmarks or 63 zeros
    if len(result.hand_landmarks) > 1:
        for pt in result.hand_landmarks[1]:
            coords.extend([pt.x, pt.y, pt.z])
    else:
        coords.extend([0.0] * 63)

    return coords


def process_kaggle_asl(output_dir: str = "data/letters", max_per_class: int = 2000):
    print("Downloading Kaggle ASL Alphabet dataset...")
    path = kagglehub.dataset_download("grassknoted/asl-alphabet")
    asl_path = os.path.join(path, "asl_alphabet_train", "asl_alphabet_train")

    letters = [chr(i) for i in range(ord('A'), ord('Z') + 1) if chr(i) not in ('J', 'Z')]
    landmarker = _create_landmarker()

    for letter in letters:
        letter_dir = os.path.join(asl_path, letter)
        if not os.path.isdir(letter_dir):
            letter_dir = os.path.join(asl_path, letter.lower())
        if not os.path.isdir(letter_dir):
            print(f"  Skipping {letter}: directory not found")
            continue

        rows = []
        files = sorted(os.listdir(letter_dir))[:max_per_class]
        for fname in files:
            fpath = os.path.join(letter_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            coords = _extract_two_hand_landmarks(landmarker, rgb)
            if coords is not None:
                rows.append(coords + [letter])

        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"{letter}.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)
        print(f"  {letter}: {len(rows)} samples -> {out_path}")

    landmarker.close()
    print(f"Done. Files saved to {output_dir}/")


def extract_word_landmarks(wlasl_json_path: str, word_list: list[str],
                           output_dir: str = "data/words", max_videos_per_word: int = 5):
    print(f"Loading WLASL metadata from {wlasl_json_path}...")
    with open(wlasl_json_path) as f:
        wlasl_data = json.load(f)

    word_to_entries = {}
    for entry in wlasl_data:
        gloss = entry["gloss"].lower()
        if gloss in word_list:
            word_to_entries.setdefault(gloss, []).extend(entry.get("instances", []))

    landmarker = _create_landmarker()

    for word in word_list:
        instances = word_to_entries.get(word, [])[:max_videos_per_word]
        if not instances:
            print(f"  {word}: no instances found, skipping")
            continue

        all_landmarks = []
        print(f"  {word}: {len(instances)} video(s) to process...")

        for inst in instances:
            url = inst.get("url", "")
            if not url:
                continue
            with tempfile.TemporaryDirectory() as tmpdir:
                video_path = os.path.join(tmpdir, "video.mp4")
                try:
                    if "youtube" in url or "youtu.be" in url:
                        subprocess.run(
                            ["yt-dlp", "-f", "best[height<=480]", "-o", video_path, url],
                            capture_output=True, timeout=120, check=True,
                        )
                    else:
                        urllib.request.urlretrieve(url, video_path)
                except Exception as e:
                    print(f"    Failed to download {url}: {e}")
                    continue

                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_interval = max(1, int(fps / 5))
                frame_idx = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % frame_interval == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        coords = _extract_two_hand_landmarks(landmarker, rgb)
                        if coords is not None:
                            all_landmarks.append(coords)
                    frame_idx += 1
                cap.release()

        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"{word}.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            for row in all_landmarks:
                writer.writerow(row + [word])
        print(f"  {word}: {len(all_landmarks)} samples -> {out_path}")

    landmarker.close()
    print(f"Done. Files saved to {output_dir}/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--letters-only", action="store_true")
    parser.add_argument("--words", type=str, default="",
                        help="Comma-separated list of words to extract")
    parser.add_argument("--max-per-class", type=int, default=2000)
    parser.add_argument("--wlasl-json", type=str,
                        default="/tmp/wlasl/start_kit/WLASL_v0.3.json")
    args = parser.parse_args()

    if args.letters_only:
        process_kaggle_asl(max_per_class=args.max_per_class)

    if args.words:
        word_list = [w.strip().lower() for w in args.words.split(",")]
        extract_word_landmarks(args.wlasl_json, word_list)
