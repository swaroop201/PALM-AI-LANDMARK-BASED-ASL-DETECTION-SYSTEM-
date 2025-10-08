# Train an ASL classifier from image folders using MediaPipe landmarks.
# Saves: asl_landmarks_model.h5, labels.json, prototypes.npz, thresholds.json

import os, glob, json, math, random, argparse
import numpy as np
import cv2
from typing import List
from collections import Counter

# ML stack
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity

# MediaPipe (IMAGE mode)
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import requests

# ---------------------- utils ----------------------
def download_mp_task_if_needed(path="hand_landmarker.task"):
    if not os.path.exists(path):
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        r = requests.get(url); r.raise_for_status()
        with open(path, "wb") as f: f.write(r.content)
        print("Downloaded:", path)
    return path

def create_mp_image_detector(task_path):
    base = mp_python.BaseOptions(model_asset_path=task_path)
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base,
        num_hands=1,
        running_mode=mp_vision.RunningMode.IMAGE,  # <— IMAGE mode for photos
    )
    return mp_vision.HandLandmarker.create_from_options(opts)

def normalize_landmarks(landmarks_21x3: np.ndarray) -> np.ndarray:
    lm = np.array(landmarks_21x3, dtype=np.float32).reshape(21,3)
    wrist = lm[0].copy()
    lm[:, :2] -= wrist[:2]
    scale = np.linalg.norm(lm[9, :2]) or 1.0
    lm[:, :2] /= scale
    lm[:, 2]  /= max(scale, 1e-6)
    return lm.flatten().astype(np.float32)  # (63,)

def rotate_landmarks_xy(flat63: np.ndarray, deg: float) -> np.ndarray:
    th = math.radians(deg); c,s = math.cos(th), math.sin(th)
    lm = flat63.reshape(21,3).copy()
    x,y = lm[:,0], lm[:,1]
    lm[:,0] = c*x - s*y
    lm[:,1] = s*x + c*y
    return lm.flatten()

def jitter_landmarks(flat63: np.ndarray, sx=0.03, sy=0.03, sz=0.01) -> np.ndarray:
    lm = flat63.reshape(21,3).copy()
    lm[:,0] += np.random.uniform(-sx, sx)
    lm[:,1] += np.random.uniform(-sy, sy)
    lm[:,2] += np.random.uniform(-sz, sz)
    return lm.flatten()

def augment(flat63: np.ndarray) -> np.ndarray:
    x = flat63
    if random.random() < 0.8:
        x = rotate_landmarks_xy(x, random.uniform(-12, 12))
    if random.random() < 0.8:
        x = jitter_landmarks(x, 0.03, 0.03, 0.01)
    return x.astype(np.float32)

def extract_feature(detector, img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = detector.detect(mp_img)
    if not res.hand_landmarks:
        return None
    pts = [[p.x, p.y, p.z] for p in res.hand_landmarks[0]]
    return normalize_landmarks(np.array(pts))

# ---------------------- training ----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True,
                    help="Folder with class subfolders (e.g., .../A, .../B, ...)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--max_per_class", type=int, default=None, help="cap images per class")
    ap.add_argument("--softmax_min_conf", type=float, default=0.65)
    ap.add_argument("--cosine_min_sim", type=float, default=0.80)
    ap.add_argument("--margin_min", type=float, default=0.15, help="top1 - top2 min margin")
    args = ap.parse_args()

    # Prepare detector
    task_path = download_mp_task_if_needed()
    detector = create_mp_image_detector(task_path)

    # Discover classes
    classes = sorted([d for d in os.listdir(args.dataset_root)
                      if os.path.isdir(os.path.join(args.dataset_root, d))])
    if not classes:
        raise SystemExit("No class folders found.")
    print("Classes:", classes)

    # Extract features
    X, y = [], []
    for idx, cls in enumerate(classes):
        img_dir = os.path.join(args.dataset_root, cls)
        imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) +
                      glob.glob(os.path.join(img_dir, "*.jpeg")) +
                      glob.glob(os.path.join(img_dir, "*.png")))
        if args.max_per_class:
            imgs = imgs[:args.max_per_class]
        kept = 0
        for p in imgs:
            im = cv2.imread(p)
            if im is None: continue
            feat = extract_feature(detector, im)
            if feat is None: continue
            # original + one augmented copy
            X.append(feat); y.append(idx)
            X.append(augment(feat)); y.append(idx)
            kept += 1
        print(f"[{cls}] kept {kept} (×2 with aug)")

    X = np.asarray(X, np.float32); y = np.asarray(y, np.int64)
    if len(X) == 0: raise SystemExit("No usable images.")
    print("Feature matrix:", X.shape)

    # Train/val split
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=args.val, stratify=y, random_state=42
    )

    # Class weights for imbalance
    uniq = np.unique(ytr)
    cw = compute_class_weight("balanced", classes=uniq, y=ytr)
    class_weight = {int(k): float(v) for k, v in zip(uniq, cw)}
    print("Class weights:", class_weight)

    # Model
    tf.random.set_seed(42)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(63,)),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(len(classes), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    cb = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy")
    ]
    hist = model.fit(Xtr, ytr, validation_data=(Xte, yte),
                     epochs=args.epochs, batch_size=args.batch, verbose=2,
                     class_weight=class_weight, callbacks=cb)

    # Eval
    loss, acc = model.evaluate(Xte, yte, verbose=0)
    print(f"\nFinal val acc: {acc:.3f}")
    yprobs = model.predict(Xte, verbose=0)
    ypred = yprobs.argmax(1)
    print("\nClassification report:")
    print(classification_report(yte, ypred, target_names=classes, digits=3))

    # Prototypes (mean features per class from TRAIN)
    protos = []
    for k in range(len(classes)):
        if np.any(ytr == k):
            protos.append(Xtr[ytr == k].mean(axis=0))
        else:
            protos.append(np.zeros((63,), np.float32))
    protos = np.stack(protos, axis=0).astype(np.float32)

    # Save artifacts
    model.save("asl_landmarks_model.h5")
    with open("labels.json", "w") as f: json.dump(classes, f)
    np.savez("prototypes.npz", prototypes=protos)

    # Thresholds (for app gating)
    thresholds = {
        "softmax_min_conf": args.softmax_min_conf,
        "cosine_min_sim": args.cosine_min_sim,
        "margin_min": args.margin_min,
        "vote_window": 7,
        "seq_len": 32
    }
    with open("thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)

    print("\nSaved files: asl_landmarks_model.h5, labels.json, prototypes.npz, thresholds.json")

if __name__ == "__main__":
    main()
