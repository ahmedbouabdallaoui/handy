import csv
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import mediapipe as mp
import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import RunningMode
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker, HandLandmarkerOptions,
)

REPO = "ZahidYasinMittha/American-Sign-Language-Dataset"
CSV_PATH = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--ZahidYasinMittha--American-Sign-Language-Dataset"
    "/snapshots/3a6226f9c8de394a07b6c2e01158f6291897f97b/Aslense Dataset.csv"
)
MAX_SAMPLES_PER_WORD = 500
MAX_WORKERS = 8

OUR_WORDS = {
    "angry", "ask", "bad", "beautiful", "believe", "big", "book", "brave",
    "calm", "close", "cold", "come", "day", "excited", "family", "fast", "food",
    "forget", "friend", "funny", "go", "good", "goodbye", "happy", "hear", "hello",
    "help", "hot", "know", "learn", "loud", "love", "more", "music", "name", "need",
    "night", "no", "open", "peace", "play", "please", "quiet", "read", "remember",
    "sad", "scared", "school", "see", "sing", "slow", "small", "smart", "sorry",
    "speak", "stop", "strong", "tell", "think", "time", "want", "water", "write",
    "yes", "you",
}

landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.3,
))


def build_filename_map():
    print("Building filename -> path map from repo...")
    files = list_repo_files(REPO, repo_type="dataset")
    fn_map = {}
    for f in files:
        if f.startswith("part_") and f.endswith(".mp4"):
            fname = f.split("/", 1)[1]
            fn_map[fname] = f
    print(f"  Mapped {len(fn_map)} video files")
    return fn_map


def get_word_videos():
    word_videos = {}
    with open(CSV_PATH) as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = row.get("word", "").strip().lower()
            video = row.get("videos", "").strip()
            if word in OUR_WORDS and video:
                word_videos.setdefault(word, []).append(video)
    return word_videos


def extract_landmarks_from_video(video_path: str, max_frames: int = 30) -> list[list[float]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = max(1, int(fps / 4))
    landmarks = []
    frame_idx = 0
    while len(landmarks) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)
            if result.hand_landmarks:
                def hand_features(lm):
                    feats = []
                    for pt in lm:
                        feats.extend([pt.x, pt.y, pt.z])
                    w = lm[0]
                    for tip_idx in [4, 8, 12, 16, 20]:
                        feats.extend([lm[tip_idx].x - w.x, lm[tip_idx].y - w.y, lm[tip_idx].z - w.z])
                    return feats

                coords = hand_features(result.hand_landmarks[0])
                if len(result.hand_landmarks) > 1:
                    coords += hand_features(result.hand_landmarks[1])
                else:
                    coords += [0.0] * 78
                landmarks.append(coords)
        frame_idx += 1
    cap.release()
    return landmarks


def download_video(full_path):
    try:
        local_path = hf_hub_download(REPO, full_path, repo_type="dataset")
        return full_path, local_path, None
    except Exception as e:
        return full_path, None, str(e)


def main():
    fn_map = build_filename_map()
    word_videos = get_word_videos()

    total_videos = sum(len(v) for v in word_videos.values())
    missing = sorted(OUR_WORDS - set(word_videos.keys()))
    print(f"\nNeed to process {len(word_videos)} words ({total_videos} videos), capped at {MAX_SAMPLES_PER_WORD} each")
    if missing:
        print(f"Words with 0 matches: {missing}")

    os.makedirs("data/words", exist_ok=True)
    all_tasks = []
    for word, videos in word_videos.items():
        random.shuffle(videos)
        needed_videos = min(len(videos), MAX_SAMPLES_PER_WORD * 2 // 15 + 1)
        for v in videos[:needed_videos]:
            full_path = fn_map.get(v)
            if full_path:
                all_tasks.append((word, full_path))

    random.shuffle(all_tasks)
    print(f"\nDownloading {len(all_tasks)} videos with {MAX_WORKERS} concurrent workers...")

    word_landmarks = {w: [] for w in word_videos}
    downloaded = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        fut_to_task = {executor.submit(download_video, fp): (w, fp) for w, fp in all_tasks}
        for future in as_completed(fut_to_task):
            word, full_path = fut_to_task[future]
            _, local_path, err = future.result()
            if err or not local_path:
                failed += 1
                continue

            remaining = MAX_SAMPLES_PER_WORD - len(word_landmarks[word])
            if remaining <= 0:
                downloaded += 1
                try: os.remove(local_path)
                except: pass
                continue

            lm = extract_landmarks_from_video(local_path, max_frames=min(30, remaining))
            word_landmarks[word].extend(lm)
            downloaded += 1

            try: os.remove(local_path)
            except: pass

            if downloaded % 100 == 0:
                print(f"  {downloaded}/{len(all_tasks)} processed, {failed} failed")

    print(f"\nDownload complete: {downloaded} ok, {failed} failed")
    print(f"Saving balanced datasets ({MAX_SAMPLES_PER_WORD} per word)...")

    for word, landmarks in word_landmarks.items():
        random.shuffle(landmarks)
        landmarks = landmarks[:MAX_SAMPLES_PER_WORD]
        if landmarks:
            out_path = os.path.join("data/words", f"{word}.csv")
            with open(out_path, "w", newline="") as f:
                writer = csv.writer(f)
                for row in landmarks:
                    writer.writerow(row + [word])
            print(f"  {word}: {len(landmarks)} samples")

    landmarker.close()

    print(f"\n{'='*60}")
    print(f"Done! Final per-word counts:")
    counts = []
    for f in sorted(os.listdir("data/words")):
        if f.endswith(".csv"):
            with open(os.path.join("data/words", f)) as fh:
                count = sum(1 for _ in fh)
            counts.append(count)
            print(f"  {f.replace('.csv','')}: {count}")
    if counts:
        print(f"\n  Min: {min(counts)}, Max: {max(counts)}, Avg: {sum(counts)//len(counts)}")


if __name__ == "__main__":
    main()
