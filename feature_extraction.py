import os
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from sklearn.model_selection import train_test_split

IMG_SIZE = (128, 32)            # (width, height) every crop is resized to
CLASSES = ["non_text", "text"]  # label 0 = non_text, label 1 = text
USE_LBP = True


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read {path}")
    img = cv2.resize(img, IMG_SIZE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return clahe.apply(img)     # contrast normalization


def hog_features(img):
    return hog(img, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def spm_hog(img):

    features = []

    # Level 1: 1x1
    features.extend(
        hog(img, orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys")
    )

    # Level 2: 2x2
    for i in range(2):
        for j in range(2):
            patch = img[
                i * 16:(i + 1) * 16,
                j * 64:(j + 1) * 64
            ]

            features.extend(
                hog(patch, orientations=9,
                    pixels_per_cell=(4, 4),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys")
            )

    # Level 3: 4x4
    for i in range(4):
        for j in range(4):
            patch = img[
                i * 8:(i + 1) * 8,
                j * 32:(j + 1) * 32
            ]

            features.extend(
                hog(patch, orientations=9,
                    pixels_per_cell=(4, 4),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys")
            )

    return np.array(features)


def lbp_features(img):
    lbp = local_binary_pattern(img, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp, bins=np.arange(0, 11), range=(0, 10))
    return hist / (hist.sum() + 1e-7)


def extract(img, use_lbp=USE_LBP):

    feats = spm_hog(img)

    if use_lbp:
        feats = np.concatenate(
            [feats, lbp_features(img)]
        )

    return feats.astype(np.float32)


def build_dataset(data_dir, use_lbp=USE_LBP):
    X, y = [], []
    for label, cls in enumerate(CLASSES):
        folder = os.path.join(data_dir, cls)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Missing class folder: {folder}")
        names = [n for n in os.listdir(folder) if os.path.isfile(os.path.join(folder, n))]
        total = len(names)
        print(f"Extracting [{cls}]: {total} files...", flush=True)
        for idx, name in enumerate(names, 1):
            path = os.path.join(folder, name)
            try:
                X.append(extract(load_image(path), use_lbp))
                y.append(label)
            except ValueError as e:
                print("skipped:", e)
            if idx % 250 == 0 or idx == total:
                print(f"  [{cls}] {idx}/{total}", flush=True)
    return np.array(X, dtype=np.float32), np.array(y)


if __name__ == "__main__":
    os.makedirs("features", exist_ok=True)
    X, y = build_dataset("dataset", use_lbp=USE_LBP)

    class_counts = np.bincount(y, minlength=len(CLASSES)) if len(y) else np.zeros(len(CLASSES), dtype=int)
    if np.any(class_counts < 2):
        raise SystemExit(
            f"Need at least 2 images per class in dataset/ to split train/test "
            f"(found non_text={class_counts[0]}, text={class_counts[1]}). "
            f"Add more images (ideally 50+ per class) and re-run."
        )

    test_count = max(len(CLASSES), int(round(0.2 * len(y))))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_count, random_state=42, stratify=y
    )

    for split, X_s, y_s in [("train", X_train, y_train), ("test", X_test, y_test)]:
        np.save(f"features/X_{split}.npy", X_s)
        np.save(f"features/y_{split}.npy", y_s)
        print(split, X_s.shape, "text:", int(y_s.sum()), "non_text:", int((y_s == 0).sum()))