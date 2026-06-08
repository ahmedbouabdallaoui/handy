import csv
import glob
import os
import pickle

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


def load_landmark_csvs(data_dir: str, n_features: int = 126) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for csv_path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        label = os.path.splitext(os.path.basename(csv_path))[0]
        with open(csv_path) as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) == n_features + 1:
                    X.append([float(v) for v in row[:n_features]])
                    y.append(label)
    return np.array(X), np.array(y)


def augment_landmarks(X: np.ndarray, y: np.ndarray, multiplier: int = 5) -> tuple[np.ndarray, np.ndarray]:
    X_aug = [X]
    y_aug = [y]
    rng = np.random.RandomState(42)
    for _ in range(multiplier):
        n_features = X.shape[1]
        n_landmarks = n_features // 3
        X_3d = X.reshape(-1, n_landmarks, 3)
        angle = rng.uniform(-30, 30, size=(len(X),)) * np.pi / 180
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        rot = np.empty_like(X_3d)
        rot[:, :, 0] = X_3d[:, :, 0] * cos_a[:, None] - X_3d[:, :, 1] * sin_a[:, None]
        rot[:, :, 1] = X_3d[:, :, 0] * sin_a[:, None] + X_3d[:, :, 1] * cos_a[:, None]
        rot[:, :, 2] = X_3d[:, :, 2]
        scale = rng.uniform(0.8, 1.2, size=(len(X), 1, 3))
        rot *= scale
        shift = rng.uniform(-0.1, 0.1, size=(len(X), 1, 3))
        rot += shift
        noise = rng.normal(0, 0.03, size=rot.shape)
        rot += noise
        X_aug.append(rot.reshape(X.shape))
        y_aug.append(y)
    return np.vstack(X_aug), np.concatenate(y_aug)


def train_classifier(X: np.ndarray, y: np.ndarray, output_path: str,
                     class_weight: str | None = None):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    kwargs = {}
    if class_weight is not None:
        kwargs["class_weight"] = class_weight
    clf = SVC(C=10, kernel="rbf", gamma="scale", probability=True, random_state=42, **kwargs)
    clf.fit(X_train_scaled, y_train)

    accuracy = clf.score(X_test_scaled, y_test)
    print(f"  Test accuracy: {accuracy:.3f}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump({"classifier": clf, "scaler": scaler, "classes": clf.classes_}, f)
    return accuracy


def train_word_classifier(X: np.ndarray, y: np.ndarray, output_path: str):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=42)
    clf.fit(X_train_scaled, y_train)
    accuracy = clf.score(X_test_scaled, y_test)
    print(f"  Test accuracy: {accuracy:.3f}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump({"classifier": clf, "scaler": scaler, "classes": clf.classes_}, f)
    return accuracy


def main():
    print("Training letter classifier (126-feature, 2-hand format)...")
    X_letters, y_letters = load_landmark_csvs("data/letters")
    print(f"  Loaded {len(X_letters)} letter samples")
    train_classifier(X_letters, y_letters, "models/model_letters.pkl")

    print("\nDone. Model saved to models/model_letters.pkl")


if __name__ == "__main__":
    main()
