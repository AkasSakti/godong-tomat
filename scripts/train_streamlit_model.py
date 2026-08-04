import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageStat
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = (32, 32)
HIST_BINS = 16


def extract_features(image: Image.Image) -> np.ndarray:
    rgb = image.convert("RGB")
    small = rgb.resize(IMAGE_SIZE)
    pixels = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0

    rgb_arr = np.asarray(rgb.resize((64, 64)), dtype=np.uint8)
    hsv_arr = np.asarray(rgb.convert("HSV").resize((64, 64)), dtype=np.uint8)

    hist_features = []
    for arr in (rgb_arr, hsv_arr):
        for channel in range(3):
            hist, _ = np.histogram(
                arr[:, :, channel],
                bins=HIST_BINS,
                range=(0, 256),
                density=True,
            )
            hist_features.extend(hist.astype(np.float32))

    stat = ImageStat.Stat(rgb)
    means = np.asarray(stat.mean, dtype=np.float32) / 255.0
    stddev = np.asarray(stat.stddev, dtype=np.float32) / 255.0

    return np.concatenate(
        [
            pixels,
            np.asarray(hist_features, dtype=np.float32),
            means,
            stddev,
        ]
    )


def collect_images(data_dir: Path):
    classes = sorted([p.name for p in data_dir.iterdir() if p.is_dir()])
    paths = []
    labels = []

    for label, class_name in enumerate(classes):
        class_dir = data_dir / class_name
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(path)
                labels.append(label)

    return classes, paths, np.asarray(labels, dtype=np.int64)


def build_feature_matrix(paths):
    features = []
    valid_indexes = []

    for index, path in enumerate(paths, start=1):
        try:
            with Image.open(path) as image:
                features.append(extract_features(image))
                valid_indexes.append(index - 1)
        except Exception as exc:
            print(f"Skipping unreadable image: {path} ({exc})")

        if index % 500 == 0:
            print(f"Processed {index}/{len(paths)} images")

    return np.vstack(features).astype(np.float32), np.asarray(valid_indexes, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description="Train lightweight Streamlit tomato model.")
    parser.add_argument("--data-dir", default="Tomato_Leaf_Dataset")
    parser.add_argument("--model-out", default="models/tomato_leaf_model.pkl")
    parser.add_argument("--metrics-out", default="outputs/streamlit_model_metrics.json")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    classes, paths, labels = collect_images(data_dir)
    if not paths:
        raise RuntimeError(f"No images found in {data_dir}")

    print(f"Classes: {classes}")
    print(f"Images: {len(paths)}")

    x, valid_indexes = build_feature_matrix(paths)
    y = labels[valid_indexes]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                SGDClassifier(
                    loss="log_loss",
                    penalty="elasticnet",
                    alpha=0.0001,
                    l1_ratio=0.15,
                    max_iter=2000,
                    tol=1e-4,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=10,
                    random_state=args.seed,
                ),
            ),
        ]
    )

    print("Training classifier...")
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=classes, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred).tolist()

    payload = {
        "model": model,
        "classes": classes,
        "image_size": IMAGE_SIZE,
        "hist_bins": HIST_BINS,
    }

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    with model_out.open("wb") as file:
        pickle.dump(payload, file)

    metrics = {
        "accuracy": accuracy,
        "classes": classes,
        "num_images": int(len(y)),
        "num_train": int(len(y_train)),
        "num_test": int(len(y_test)),
        "classification_report": report,
        "confusion_matrix": matrix,
    }

    metrics_out = Path(args.metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Saved model: {model_out}")
    print(f"Saved metrics: {metrics_out}")


if __name__ == "__main__":
    main()
