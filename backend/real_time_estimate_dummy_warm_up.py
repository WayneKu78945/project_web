import argparse
import os
import sys
import time
import warnings
from pathlib import Path

# Avoid OpenMP duplicate runtime crashes on some Windows Python setups.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
from ultralytics import YOLO

warnings.filterwarnings("ignore", category=UserWarning)

# Make older MMAction checkpoints load correctly with newer PyTorch.
_old_torch_load = torch.load


def _torch_load_patch(*args, **kwargs):
    try:
        kwargs.setdefault("weights_only", False)
    except Exception:
        pass
    return _old_torch_load(*args, **kwargs)


torch.load = _torch_load_patch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MMACTION_CANDIDATES = [
    SCRIPT_DIR / "mmaction2",
    PROJECT_ROOT / "mmaction2",
    PROJECT_ROOT / "project_2" / "mmaction2",
]
for mmaction_root in MMACTION_CANDIDATES:
    if mmaction_root.exists():
        sys.path.insert(0, str(mmaction_root))
        break

from mmaction.apis import init_recognizer, inference_recognizer


DEFAULT_VIDEO_PATH = SCRIPT_DIR / "squat.mp4"
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "motion_config.py"
DEFAULT_CHECKPOINT_PATH = SCRIPT_DIR / "motion_detect_model.pth"
DEFAULT_POSE_MODEL_PATH = SCRIPT_DIR / "yolo26x-pose.pt"
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_EVAL_INTERVAL = 100
DEFAULT_POSE_CONF = 0.35
DEFAULT_KEYPOINT_CONF = 0.30
INVALID_KEYPOINTS = [0, 1, 2, 3, 4]
LABEL_NAMES = ["low", "mid", "high"]
CLASS_TO_TS = np.array([22.80, 35.67, 45.58], dtype=np.float32)

SKELETON_CONNECTIONS = [
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (11, 12),
    (5, 11),
    (6, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


class OneEuroFilter:
    def __init__(
        self,
        min_cutoff=1.4,
        beta=0.04,
        d_cutoff=1.0,
        num_keypoints=17,
        conf_threshold=0.3,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.num_keypoints = num_keypoints
        self.conf_threshold = conf_threshold
        self.x_prev = None
        self.dx_prev = None
        self.initialized = False

    def _smoothing_factor(self, elapsed, cutoff):
        value = 2 * np.pi * cutoff * elapsed
        return value / (value + 1)

    @staticmethod
    def _smooth(alpha, current, previous):
        return alpha * current + (1 - alpha) * previous

    def update(self, keypoints, conf_scores=None, dt=1 / 30):
        keypoints = keypoints.astype(np.float32)

        if not self.initialized:
            self.x_prev = keypoints.copy()
            self.dx_prev = np.zeros_like(keypoints)
            self.initialized = True
            return self.x_prev.copy()

        if conf_scores is None:
            update_mask = np.ones(self.num_keypoints, dtype=bool)
        else:
            update_mask = conf_scores >= self.conf_threshold

        for idx in range(self.num_keypoints):
            if not update_mask[idx]:
                continue

            dx = (keypoints[idx] - self.x_prev[idx]) / dt
            alpha_d = self._smoothing_factor(dt, self.d_cutoff)
            dx_hat = self._smooth(alpha_d, dx, self.dx_prev[idx])
            cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx_hat)
            alpha = self._smoothing_factor(dt, cutoff)

            self.x_prev[idx] = self._smooth(alpha, keypoints[idx], self.x_prev[idx])
            self.dx_prev[idx] = dx_hat

        return self.x_prev.copy()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Show squat.mp4 with pose skeleton and evaluate every 100 frames."
    )
    parser.add_argument(
        "--video",
        default=str(DEFAULT_VIDEO_PATH),
        help="Input video path. Default: ./squat.mp4",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="MMAction config path. Default: ./motion_config.py",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT_PATH),
        help="MMAction checkpoint path. Default: ./motion_detect_model.pth",
    )
    parser.add_argument(
        "--pose-model",
        default=str(DEFAULT_POSE_MODEL_PATH),
        help="YOLO pose model path. Default: ./yolo11n-pose.pt",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_EVAL_INTERVAL,
        help="Evaluate once every N frames.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_POSE_CONF,
        help="YOLO pose confidence threshold.",
    )
    parser.add_argument(
        "--keypoint-conf",
        type=float,
        default=DEFAULT_KEYPOINT_CONF,
        help="Keypoint confidence threshold for drawing/filtering.",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="Device for YOLO and MMAction. Default: cuda if available else cpu.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Run without cv2.imshow, useful for headless testing.",
    )
    parser.add_argument(
        "--no-warm-up",
        action="store_true",
        help="Skip the dummy inference warm-up before playback.",
    )
    parser.add_argument(
        "--warm-up-runs",
        type=int,
        default=1,
        help="Number of dummy inference warm-up runs before playback.",
    )
    return parser.parse_args()


def require_file(path, name):
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing {name}: {path}")


def get_center_person(results, frame_width, frame_height, keypoint_conf):
    if not results or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return None, None

    all_keypoints = results[0].keypoints.xy
    all_confs = results[0].keypoints.conf
    frame_center = np.array([frame_width / 2, frame_height / 2], dtype=np.float32)

    best_idx = 0
    best_distance = float("inf")

    for idx, keypoints_tensor in enumerate(all_keypoints):
        keypoints = keypoints_tensor.detach().cpu().numpy()
        conf = (
            all_confs[idx].detach().cpu().numpy()
            if all_confs is not None
            else np.ones(17, dtype=np.float32)
        )

        hip_center = (keypoints[11] + keypoints[12]) / 2
        if np.allclose(hip_center, 0):
            visible = keypoints[conf > keypoint_conf]
            if len(visible) == 0:
                continue
            person_center = visible.mean(axis=0)
        else:
            person_center = hip_center

        distance = float(np.linalg.norm(person_center - frame_center))
        if distance < best_distance:
            best_distance = distance
            best_idx = idx

    keypoints = all_keypoints[best_idx].detach().cpu().numpy().astype(np.float32)
    if all_confs is None:
        scores = np.ones(17, dtype=np.float32)
    else:
        scores = all_confs[best_idx].detach().cpu().numpy().astype(np.float32)

    return keypoints, scores


def clean_scores(scores):
    scores = scores.astype(np.float32).copy()
    for idx in INVALID_KEYPOINTS:
        scores[idx] = 0.0
    return scores


def make_inference_data(keypoints_window, scores_window, img_shape):
    keypoints = np.asarray(keypoints_window, dtype=np.float32)[np.newaxis, ...]
    scores = np.asarray(scores_window, dtype=np.float32)[np.newaxis, ...]
    return {
        "keypoint": keypoints,
        "keypoint_score": scores,
        "img_shape": img_shape,
        "total_frames": int(keypoints.shape[1]),
        "label": -1,
    }


def get_probs(result):
    if hasattr(result, "pred_score"):
        scores = result.pred_score
    elif hasattr(result, "pred_scores"):
        scores = result.pred_scores
    else:
        raise AttributeError("MMAction result has no pred_score or pred_scores.")

    if isinstance(scores, torch.Tensor):
        probs = scores.detach().float().cpu().numpy()
    else:
        probs = np.asarray(scores, dtype=np.float32)

    probs = np.squeeze(probs).astype(np.float32)
    if probs.ndim != 1:
        raise ValueError(f"Unexpected prediction score shape: {probs.shape}")
    return probs


def evaluate_window(recognizer, keypoints_window, scores_window, img_shape):
    data = make_inference_data(keypoints_window, scores_window, img_shape)
    result = inference_recognizer(recognizer, data)
    probs = get_probs(result)
    score = float(np.dot(probs, CLASS_TO_TS))
    label = int(np.argmax(probs))
    return score, label, probs


def make_dummy_pose_window(num_frames, img_shape):
    h, w = img_shape
    cx = w * 0.5
    cy = h * 0.48
    shoulder_w = w * 0.12
    hip_w = w * 0.08
    arm_w = w * 0.08
    leg_w = w * 0.06
    head_y = cy - h * 0.23
    shoulder_y = cy - h * 0.12
    elbow_y = cy - h * 0.02
    wrist_y = cy + h * 0.08
    hip_y = cy + h * 0.08
    knee_y = cy + h * 0.25
    ankle_y = cy + h * 0.42

    pose = np.array(
        [
            [cx, head_y],
            [cx - shoulder_w * 0.25, head_y - h * 0.02],
            [cx + shoulder_w * 0.25, head_y - h * 0.02],
            [cx - shoulder_w * 0.45, head_y],
            [cx + shoulder_w * 0.45, head_y],
            [cx - shoulder_w, shoulder_y],
            [cx + shoulder_w, shoulder_y],
            [cx - shoulder_w - arm_w, elbow_y],
            [cx + shoulder_w + arm_w, elbow_y],
            [cx - shoulder_w - arm_w * 1.2, wrist_y],
            [cx + shoulder_w + arm_w * 1.2, wrist_y],
            [cx - hip_w, hip_y],
            [cx + hip_w, hip_y],
            [cx - hip_w - leg_w, knee_y],
            [cx + hip_w + leg_w, knee_y],
            [cx - hip_w - leg_w, ankle_y],
            [cx + hip_w + leg_w, ankle_y],
        ],
        dtype=np.float32,
    )
    pose[:, 0] = np.clip(pose[:, 0], 0, w - 1)
    pose[:, 1] = np.clip(pose[:, 1], 0, h - 1)

    keypoints_window = np.tile(pose[None, :, :], (num_frames, 1, 1)).astype(np.float32)
    scores_window = np.ones((num_frames, 17), dtype=np.float32)
    for idx in INVALID_KEYPOINTS:
        scores_window[:, idx] = 0.0
    return keypoints_window, scores_window


def dummy_warm_up(recognizer, num_frames, img_shape, device, runs=1):
    if runs <= 0:
        return

    keypoints_window, scores_window = make_dummy_pose_window(num_frames, img_shape)
    print(f"Dummy warm-up: {runs} run(s), {num_frames} frames")

    for run_idx in range(1, runs + 1):
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.no_grad():
            score, label, probs = evaluate_window(
                recognizer, keypoints_window, scores_window, img_shape
            )

        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        print(
            f"  warm-up {run_idx}/{runs}: {elapsed_ms:.1f} ms, "
            f"dummy_score={score:.2f}, label={LABEL_NAMES[label]}, "
            f"probs={np.round(probs, 4).tolist()}"
        )


def draw_skeleton(frame, keypoints, scores, keypoint_conf):
    if keypoints is None or scores is None:
        return

    for start_idx, end_idx in SKELETON_CONNECTIONS:
        if scores[start_idx] < keypoint_conf or scores[end_idx] < keypoint_conf:
            continue
        x1, y1 = keypoints[start_idx].astype(int)
        x2, y2 = keypoints[end_idx].astype(int)
        cv2.line(frame, (x1, y1), (x2, y2), (70, 230, 255), 2)

    for idx, (x, y) in enumerate(keypoints.astype(int)):
        if scores[idx] < keypoint_conf:
            continue
        color = (0, 255, 0) if idx not in INVALID_KEYPOINTS else (160, 160, 160)
        cv2.circle(frame, (x, y), 4, color, -1)


def draw_panel(frame, frame_idx, interval, latest_score, latest_label, latest_probs, scores):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (520, 165), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    if scores:
        avg_score = float(np.mean(scores))
        score_text = f"Score: {latest_score:.2f} ({LABEL_NAMES[latest_label]})"
        avg_text = f"Average: {avg_score:.2f}"
    else:
        score_text = f"Score: waiting {frame_idx % interval}/{interval}"
        avg_text = "Average: --"

    cv2.putText(frame, f"Frame: {frame_idx}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, score_text, (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
    cv2.putText(frame, avg_text, (18, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 255, 120), 2)

    if latest_probs is not None:
        prob_text = "P low/mid/high: " + " / ".join(f"{p:.2f}" for p in latest_probs)
        cv2.putText(frame, prob_text, (18, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)


def main():
    args = parse_args()
    require_file(args.video, "video")
    require_file(args.config, "config")
    require_file(args.checkpoint, "checkpoint")
    require_file(args.pose_model, "pose model")

    if args.interval <= 0:
        raise ValueError("--interval must be greater than 0.")

    device = args.device
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"Using device: {device}")
    print(f"Video: {args.video}")
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Pose model: {args.pose_model}")
    print(f"Evaluate every {args.interval} frames")
    print(f"Pose conf: {args.conf}")
    print(f"Keypoint conf: {args.keypoint_conf}")
    print(f"Class TS values: {CLASS_TO_TS.tolist()}")

    pose_model = YOLO(args.pose_model)
    pose_model.to(device)
    recognizer = init_recognizer(args.config, args.checkpoint, device=device)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    dt = 1.0 / fps
    img_shape = (frame_height, frame_width)

    if not args.no_warm_up:
        dummy_warm_up(
            recognizer,
            num_frames=args.interval,
            img_shape=img_shape,
            device=device,
            runs=args.warm_up_runs,
        )

    pose_filter = OneEuroFilter(conf_threshold=args.keypoint_conf)
    keypoints_window = []
    scores_window = []
    all_scores = []
    latest_score = None
    latest_label = 0
    latest_probs = None
    frame_idx = 0

    if not args.no_window:
        cv2.namedWindow("Real-time Squat Estimate", cv2.WINDOW_NORMAL)

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            results = pose_model.predict(
                frame,
                conf=args.conf,
                verbose=False,
                device=device,
            )
            keypoints, scores = get_center_person(
                results, frame_width, frame_height, args.keypoint_conf
            )

            if keypoints is None:
                keypoints = np.zeros((17, 2), dtype=np.float32)
                scores = np.zeros(17, dtype=np.float32)
            else:
                scores = clean_scores(scores)
                keypoints = pose_filter.update(keypoints, conf_scores=scores, dt=dt)

            keypoints_window.append(keypoints.copy())
            scores_window.append(scores.copy())
            if len(keypoints_window) > args.interval:
                keypoints_window.pop(0)
                scores_window.pop(0)

            if frame_idx % args.interval == 0 and len(keypoints_window) == args.interval:
                latest_score, latest_label, latest_probs = evaluate_window(
                    recognizer, keypoints_window, scores_window, img_shape
                )
                all_scores.append(latest_score)
                print(
                    f"[frame {frame_idx}] score={latest_score:.2f}, "
                    f"label={LABEL_NAMES[latest_label]}, "
                    f"probs={np.round(latest_probs, 4).tolist()}"
                )

            draw_skeleton(frame, keypoints, scores, args.keypoint_conf)
            draw_panel(
                frame,
                frame_idx,
                args.interval,
                latest_score if latest_score is not None else 0.0,
                latest_label,
                latest_probs,
                all_scores,
            )

            if not args.no_window:
                cv2.imshow("Real-time Squat Estimate", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    if all_scores:
        print(f"Average score: {float(np.mean(all_scores)):.2f}")
    else:
        print("Average score: no evaluation was produced.")


if __name__ == "__main__":
    main()
