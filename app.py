import os, time, json, math, argparse
from collections import deque, Counter
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

try:
    import tensorflow as tf
except Exception:
    tf = None

DEFAULT_SEQ_LEN = 32
DRAW_RADIUS = 3

# ---------- thresholds with defaults (overridden by thresholds.json if present) ----------
GATES = {
    "softmax_min_conf": 0.65,   # must be >= this
    "cosine_min_sim":  0.80,    # cosine to prototype must be >= this
    "margin_min":      0.15,    # (top1 - top2) must be >= this
    "vote_window":     7,
    "seq_len":         32
}

def load_thresholds(path="thresholds.json"):
    if os.path.exists(path):
        with open(path, "r") as f:
            try:
                data = json.load(f)
                GATES.update({k: data[k] for k in GATES if k in data})
            except Exception:
                pass

def normalize_landmarks(landmarks_21x3: np.ndarray) -> np.ndarray:
    lm = np.array(landmarks_21x3, dtype=np.float32).reshape(21,3)
    wrist = lm[0].copy()
    lm[:, :2] -= wrist[:2]
    scale = np.linalg.norm(lm[9, :2]) or 1.0
    lm[:, :2] /= scale
    lm[:, 2]  /= max(scale, 1e-6)
    return lm.flatten().astype(np.float32)

def put_label(img, text, color=(50,225,50)):
    out = img.copy()
    pad = 10; box_h = 44; w = out.shape[1]
    cv2.rectangle(out, (pad,pad), (w-pad, pad+box_h), (0,0,0), -1)
    cv2.putText(out, text, (pad+10, pad+30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return out

def moving_vote(buffer, unknown="Unknown"):
    vals = [v for v in buffer if v != unknown]
    return Counter(vals).most_common(1)[0][0] if vals else unknown

def download_task_if_needed(dest="hand_landmarker.task"):
    if not os.path.exists(dest):
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, dest)
    return dest

def create_detector(task_path):
    base = mp_python.BaseOptions(model_asset_path=task_path)
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base,
        num_hands=1,
        running_mode=mp_vision.RunningMode.VIDEO,  # VIDEO mode for streaming
    )
    return mp_vision.HandLandmarker.create_from_options(opts)

class RealTimeASL:
    def __init__(self, labels_path, model_path, proto_path, thresholds_path):
        load_thresholds(thresholds_path)
        self.seq_len = int(GATES["seq_len"])
        self.vote_window = int(GATES["vote_window"])
        self.softmax_min = float(GATES["softmax_min_conf"])
        self.cosine_min  = float(GATES["cosine_min_sim"])
        self.margin_min  = float(GATES["margin_min"])

        self.classes = []
        if os.path.exists(labels_path):
            with open(labels_path, "r") as f: self.classes = json.load(f)

        self.model = None
        self.mode = "single"
        if tf is not None and os.path.exists(model_path):
            self.model = tf.keras.models.load_model(model_path)
            print(f"✅ Loaded model: {model_path}")
        else:
            print("❌ No model found. Landmarks only; no predictions.")

        self.protos = None
        if os.path.exists(proto_path):
            self.protos = np.load(proto_path)["prototypes"].astype(np.float32)  # (C,63)

        self.task_path = download_task_if_needed()
        self.detector = create_detector(self.task_path)

        self.feat_buf = deque(maxlen=self.seq_len)
        self.vote_buf = deque(maxlen=max(1, self.vote_window))
        self._fake_ts = 0
        self.t_last = time.time(); self.frames = 0; self.fps = 0.0

    def step(self, frame_bgr):
        h,w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._fake_ts += 33
        res = self.detector.detect_for_video(mp_img, self._fake_ts)

        annotated = frame_bgr.copy()
        feat63 = None
        if res.hand_landmarks:
            pts = [[p.x, p.y, p.z] for p in res.hand_landmarks[0]]
            for p in res.hand_landmarks[0]:
                cx, cy = int(p.x*w), int(p.y*h)
                cv2.circle(annotated, (cx,cy), DRAW_RADIUS, (0,255,255), -1)
            feat63 = normalize_landmarks(np.array(pts))

        label_str = "No hand detected"
        color = (0,0,255)

        if feat63 is not None and self.model is not None:
            probs = self.model.predict(feat63[None,:], verbose=0)[0]
            k1 = int(np.argmax(probs)); c1 = float(probs[k1])
            # Top-2 margin
            sorted_idx = np.argsort(probs)[::-1]
            c2 = float(probs[sorted_idx[1]]) if len(sorted_idx) > 1 else 0.0
            margin = c1 - c2

            # Prototype cosine similarity (if available)
            cos_ok = True
            cos_val = 1.0
            if self.protos is not None:
                cos = (np.dot(self.protos, feat63) /
                      (np.linalg.norm(self.protos, axis=1)*np.linalg.norm(feat63)+1e-8))
                k_cos = int(np.argmax(cos))
                cos_val = float(cos[k_cos])
                cos_ok = cos_val >= self.cosine_min and k_cos == k1

            accept = (c1 >= self.softmax_min) and (margin >= self.margin_min) and cos_ok
            if accept:
                name = self.classes[k1] if 0 <= k1 < len(self.classes) else f"#{k1}"
                self.vote_buf.append(name)
                smoothed = moving_vote(list(self.vote_buf))
                label_str = f"{smoothed} (conf={c1:.2f}, cos={cos_val:.2f}, m={margin:.2f})"
                color = (50,225,50)
            else:
                self.vote_buf.append("Unknown")
                label_str = f"Unknown (conf={c1:.2f}, cos={cos_val:.2f}, m={margin:.2f})"
                color = (0,165,255)

        # FPS
        self.frames += 1
        now = time.time()
        if now - self.t_last >= 1.0:
            self.fps = self.frames/(now-self.t_last); self.frames=0; self.t_last=now
        label_str += f"  |  {self.fps:.1f} FPS"
        return put_label(annotated, label_str, color=color)

# -------- camera helpers --------
BACKEND = {"any": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
def open_capture(index, backend_order, width, height):
    for b in backend_order:
        cap = cv2.VideoCapture(index, BACKEND[b])
        if cap.isOpened():
            print(f"✅ Opened camera index {index} with backend {b}")
            if width>0 and height>0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap
        else:
            print(f"❌ Failed backend {b} on index {index}")
    for idx in range(0,4):
        if idx==index: continue
        for b in backend_order:
            cap = cv2.VideoCapture(idx, BACKEND[b])
            if cap.isOpened():
                print(f"✅ Auto-selected camera index {idx} with backend {b}")
                if width>0 and height>0:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                return cap
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="labels.json")
    ap.add_argument("--model",  default="asl_landmarks_model.h5")
    ap.add_argument("--protos", default="prototypes.npz")
    ap.add_argument("--thr",    default="thresholds.json")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", default="msmf", choices=["any","dshow","msmf"])
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    args = ap.parse_args()

    app = RealTimeASL(args.labels, args.model, args.protos, args.thr)
    order = [args.backend] + [b for b in ["msmf","dshow","any"] if b != args.backend]
    cap = open_capture(args.camera, order, args.width, args.height)
    if cap is None:
        print("❌ Cannot open camera. Check privacy settings or try other indices.")
        return

    print("✅ Press 'q' to quit, 's' to save a frame.")
    os.makedirs("captures", exist_ok=True); n=0
    while True:
        ok, frame = cap.read()
        if not ok: break
        annotated = app.step(frame)
        cv2.imshow("SignSense — ASL (Unknown-safe)", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('s'):
            p = f"captures/frame_{n:04d}.jpg"; cv2.imwrite(p, annotated); print("Saved:", p); n+=1
    cap.release(); cv2.destroyAllWindows()

if __name__=="__main__":
    main()
