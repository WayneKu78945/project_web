import os
import sys
import threading
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    from .exercise_config import EXERCISES, normalize_exercise
except ImportError:
    from exercise_config import EXERCISES, normalize_exercise

warnings.filterwarnings(
    "ignore",
    message=r"Fail to import ``MultiScaleDeformableAttention``.*",
    category=UserWarning,
    module=r"mmcv\.cnn\.bricks\.transformer",
)

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent

CONFIG_PATH = BACKEND_DIR / "motion_config.py"
POSE_MODEL_FILES = {
    "small": ("yolo26n-pose.pt", "yolo26n.pt"),
    "middle": ("yolo26m-pose.pt", "yolo26m.pt"),
    "large": ("yolo26x-pose.pt", "yolo26x.pt"),
}
POSE_MODEL_ENV = {
    "small": "YOLO_POSE_SMALL_PATH",
    "middle": "YOLO_POSE_MIDDLE_PATH",
    "large": "YOLO_POSE_LARGE_PATH",
}

POSE_CONFIDENCE_THRESHOLD = 0.5
INVALID_KEYPOINTS = (0, 1, 2, 3, 4)

ONE_EURO_MIN_CUTOFF = 1.4
ONE_EURO_BETA = 0.04
ONE_EURO_D_CUTOFF = 1.0
CONF_GATING_THRESHOLD = 0.3
POSE_ANIMATION_FPS = 15.0

_lock = threading.Lock()
_pose_models = {}
_recognizers = {}
_device = None


_old_torch_load = torch.load


def _torch_load_patch(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _old_torch_load(*args, **kwargs)


torch.load = _torch_load_patch


class OneEuroFilter:
    def __init__(
        self,
        min_cutoff=ONE_EURO_MIN_CUTOFF,
        beta=ONE_EURO_BETA,
        d_cutoff=ONE_EURO_D_CUTOFF,
        num_keypoints=17,
        conf_threshold=CONF_GATING_THRESHOLD,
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
        r = 2 * np.pi * cutoff * elapsed
        return r / (r + 1)

    def _exponential_smoothing(self, alpha, value, previous):
        return alpha * value + (1 - alpha) * previous

    def update(self, keypoints, conf_scores=None, dt=1 / 30):
        keypoints = keypoints.astype(np.float32)

        if not self.initialized:
            self.x_prev = keypoints.copy()
            self.dx_prev = np.zeros_like(keypoints)
            self.initialized = True
            return self.x_prev

        update_mask = (
            conf_scores >= self.conf_threshold
            if conf_scores is not None
            else np.ones(self.num_keypoints, dtype=bool)
        )

        for i in range(self.num_keypoints):
            if not update_mask[i]:
                continue

            dx = (keypoints[i] - self.x_prev[i]) / dt
            alpha_d = self._smoothing_factor(dt, self.d_cutoff)
            dx_hat = self._exponential_smoothing(alpha_d, dx, self.dx_prev[i])

            speed = np.linalg.norm(dx_hat)
            cutoff = self.min_cutoff + self.beta * speed
            alpha = self._smoothing_factor(dt, cutoff)
            x_hat = self._exponential_smoothing(alpha, keypoints[i], self.x_prev[i])

            self.x_prev[i] = x_hat
            self.dx_prev[i] = dx_hat

        return self.x_prev.copy()


def _add_mmaction_candidates_to_path():
    candidates = [
        BACKEND_DIR / "mmaction2",
        BASE_DIR / "mmaction2",
        Path(r"C:\Users\Ku\Desktop\project_2\mmaction2"),
    ]
    for candidate in candidates:
        if candidate.exists():
            sys.path.insert(0, str(candidate))
            break


def _normalize_model_size(model_size):
    aliases = {
        "s": "small",
        "small": "small",
        "n": "small",
        "yolo26n": "small",
        "m": "middle",
        "mid": "middle",
        "middle": "middle",
        "medium": "middle",
        "yolo26m": "middle",
        "l": "large",
        "large": "large",
        "x": "large",
        "yolo26x": "large",
    }
    normalized = aliases.get(str(model_size or "large").strip().lower())
    if normalized is None:
        allowed = ", ".join(POSE_MODEL_FILES.keys())
        raise ValueError(f"Unknown pose model size '{model_size}'. Use one of: {allowed}.")
    return normalized


def _resolve_pose_model_path(model_size):
    model_size = _normalize_model_size(model_size)
    env_paths = [
        os.environ.get(POSE_MODEL_ENV[model_size]),
        os.environ.get("YOLO_POSE_MODEL_PATH") if model_size == "large" else None,
    ]
    candidates = [Path(path) for path in env_paths if path]

    for filename in POSE_MODEL_FILES[model_size]:
        candidates.extend(
            [
                BACKEND_DIR / filename,
                BASE_DIR / filename,
                Path(r"C:\Users\Ku\Desktop\project_2") / filename,
            ]
        )

    for candidate in candidates:
        if candidate and candidate.exists():
            return str(candidate), model_size

    expected = " or ".join(POSE_MODEL_FILES[model_size])
    raise FileNotFoundError(
        f"Missing YOLO pose model for '{model_size}'. Put {expected} in backend/ "
        f"or set {POSE_MODEL_ENV[model_size]}."
    )


def _load_models(model_size="large", exercise="squat"):
    global _device

    exercise = normalize_exercise(exercise)
    model_size = _normalize_model_size(model_size)
    checkpoint = EXERCISES[exercise]["checkpoint"]
    if model_size in _pose_models and (checkpoint is None or exercise in _recognizers):
        return _pose_models[model_size], _recognizers.get(exercise), _device, model_size

    with _lock:
        if model_size in _pose_models and (checkpoint is None or exercise in _recognizers):
            return _pose_models[model_size], _recognizers.get(exercise), _device, model_size

        if checkpoint is not None:
            model_path = BACKEND_DIR / checkpoint
            if not model_path.exists():
                raise FileNotFoundError(f"Missing model checkpoint: {model_path}")
            if not CONFIG_PATH.exists():
                raise FileNotFoundError(f"Missing model config: {CONFIG_PATH}")

            _add_mmaction_candidates_to_path()
            from mmaction.apis import init_recognizer

        _device = "cuda" if torch.cuda.is_available() else "cpu"
        if model_size not in _pose_models:
            pose_model_path, model_size = _resolve_pose_model_path(model_size)
            pose_model = YOLO(pose_model_path)
            pose_model.to(_device)
            _pose_models[model_size] = pose_model

        if checkpoint is not None and exercise not in _recognizers:
            _recognizers[exercise] = init_recognizer(
                str(CONFIG_PATH), str(model_path), device=_device
            )

        return _pose_models[model_size], _recognizers.get(exercise), _device, model_size


def _get_center_person(results, frame_width, frame_height):
    if not results or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return None, None

    frame_center_x = frame_width / 2
    frame_center_y = frame_height / 2

    all_keypoints = results[0].keypoints.xy
    all_confs = results[0].keypoints.conf

    min_distance = float("inf")
    center_person_idx = 0

    for i, keypoints in enumerate(all_keypoints):
        kpts_np = keypoints.cpu().numpy()
        left_hip = kpts_np[11]
        right_hip = kpts_np[12]
        person_center_x = (left_hip[0] + right_hip[0]) / 2
        person_center_y = (left_hip[1] + right_hip[1]) / 2
        distance = np.sqrt(
            (person_center_x - frame_center_x) ** 2
            + (person_center_y - frame_center_y) ** 2
        )

        if distance < min_distance:
            min_distance = distance
            center_person_idx = i

    keypoints = all_keypoints[center_person_idx].cpu().numpy()
    conf = (
        all_confs[center_person_idx].cpu().numpy()
        if all_confs is not None
        else np.ones(17, dtype=np.float32)
    )
    return keypoints, conf


def _extract_skeleton(video_path, pose_model, device, exercise="squat"):
    exercise = normalize_exercise(exercise)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    dt = 1.0 / fps
    smoother = OneEuroFilter()
    raw_keypoints = []
    all_keypoints = []
    all_scores = []

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            results = pose_model.predict(
                frame,
                conf=POSE_CONFIDENCE_THRESHOLD,
                verbose=False,
                device=device,
            )
            keypoints, scores = _get_center_person(results, width, height)

            if keypoints is None:
                keypoints = np.zeros((17, 2), dtype=np.float32)
                scores = np.zeros(17, dtype=np.float32)
            else:
                keypoints = keypoints.astype(np.float32)
                scores = scores.astype(np.float32)

            if exercise == "squat":
                scores[list(INVALID_KEYPOINTS)] = 0.0

            raw_keypoints.append(keypoints.copy())
            keypoints = smoother.update(keypoints, conf_scores=scores, dt=dt)
            all_keypoints.append(keypoints)
            all_scores.append(scores)
    finally:
        cap.release()

    if not all_keypoints:
        raise RuntimeError("No readable frames found in uploaded video.")

    keypoint = np.array(all_keypoints, dtype=np.float32)[np.newaxis, ...]
    raw_keypoint = np.array(raw_keypoints, dtype=np.float32)[np.newaxis, ...]
    keypoint_score = np.array(all_scores, dtype=np.float32)[np.newaxis, ...]

    return keypoint, raw_keypoint, keypoint_score, (height, width), keypoint.shape[1], fps


def _get_pred_scores(result):
    if hasattr(result, "pred_score"):
        scores = result.pred_score
    elif hasattr(result, "pred_scores"):
        scores = result.pred_scores
    else:
        raise AttributeError("MMACTION result has no pred_score or pred_scores.")

    if isinstance(scores, torch.Tensor):
        scores = scores.detach().float().cpu().numpy()
    else:
        scores = np.asarray(scores, dtype=np.float32)

    scores = np.squeeze(scores).astype(np.float32)
    if scores.shape != (3,):
        raise ValueError(f"Unexpected score shape: {scores.shape}")
    return scores


def _score_to_label(score):
    if score <= 30:
        return 0
    if score < 42:
        return 1
    return 2


def _classifier_input(keypoint, raw_keypoint, keypoint_score, fps, exercise):
    if exercise == "squat":
        return keypoint, keypoint_score
    # Match the shared training extractor (backend/test.py), which masks the
    # facial joints before confidence-gated smoothing. Assessment keeps them.
    scores = keypoint_score.copy()
    scores[..., list(INVALID_KEYPOINTS)] = 0.0
    smoother = OneEuroFilter()
    points = np.array([
        smoother.update(frame, conf_scores=confidence, dt=1.0 / fps)
        for frame, confidence in zip(raw_keypoint[0], scores[0])
    ], dtype=np.float32)[np.newaxis, ...]
    return points, scores


def _assessment_functions(exercise):
    if exercise == "plank":
        if str(BASE_DIR) not in sys.path:
            sys.path.insert(0, str(BASE_DIR))
        from estimate_Forearm_Plank import (
            PlankAssessmentConfig, analyze_plank, correct_plank_pose_from_user,
        )
        return PlankAssessmentConfig, analyze_plank, correct_plank_pose_from_user
    if exercise == "side_bend":
        # Allow both `python backend/server.py` and package imports.
        if str(BASE_DIR) not in sys.path:
            sys.path.insert(0, str(BASE_DIR))
        from estimate_Standing_Overhead_Side_Bend import (
            SideBendAssessmentConfig, analyze_side_bend, correct_side_bend_pose_from_user,
        )
        return SideBendAssessmentConfig, analyze_side_bend, correct_side_bend_pose_from_user
    if __package__:
        from .estimate_algorithm import (
            SquatAssessmentConfig, analyze_squat, correct_squat_pose_from_user,
        )
    else:
        from estimate_algorithm import (
            SquatAssessmentConfig, analyze_squat, correct_squat_pose_from_user,
        )
    return SquatAssessmentConfig, analyze_squat, correct_squat_pose_from_user


def predict_video_score(video_path, model_size="large", exercise="squat"):
    exercise = normalize_exercise(exercise)
    spec = EXERCISES[exercise]
    pose_model, recognizer, device, model_size = _load_models(model_size, exercise)

    keypoint, raw_keypoint, keypoint_score, img_shape, total_frames, fps = _extract_skeleton(
        video_path, pose_model, device, exercise=exercise
    )
    config_class, analyze, correct = _assessment_functions(exercise)

    assessment_config = config_class(keypoint_conf=CONF_GATING_THRESHOLD)

    assessment = analyze(
        raw_keypoint if exercise == "plank" else keypoint,
        keypoint_score,
        fps=fps,
        config=assessment_config,
    )

    probs = None
    predicted_score = None
    predicted_label = None
    if spec["checkpoint"] is not None:
        _add_mmaction_candidates_to_path()
        from mmaction.apis import inference_recognizer

        classifier_points, classifier_scores = _classifier_input(
            keypoint, raw_keypoint, keypoint_score, fps, exercise
        )
        data = dict(
            keypoint=classifier_points,
            keypoint_score=classifier_scores,
            img_shape=img_shape,
            original_shape=img_shape,
            total_frames=total_frames,
            label=-1,
        )

        result = inference_recognizer(recognizer, data)
        probs = _get_pred_scores(result)
        predicted_score = (
            float((probs * np.asarray(spec["class_to_ts"], dtype=np.float32)).sum())
            if spec["class_to_ts"] is not None else None
        )
        predicted_label = int(np.argmax(probs))
    assessment_score = assessment["summary"].get("total_score")
    if exercise == "plank" and assessment_score is not None:
        predicted_score = float(assessment_score) / 2
    label_names = spec["label_names"]
    label_from_score = (
        _score_to_label(predicted_score)
        if predicted_score is not None and label_names else None
    )

    # Sample the animation along the original timeline at 15 FPS. Videos with
    # a lower source frame rate keep every frame instead of duplicating poses.
    sample_step = max(float(fps) / POSE_ANIMATION_FPS, 1.0)
    frame_indices = np.rint(
        np.arange(0, total_frames, sample_step, dtype=np.float64)
    ).astype(int)
    frame_indices = np.unique(np.clip(frame_indices, 0, total_frames - 1))
    pose_animation = {
        "frames": frame_indices.tolist(),
        "raw": np.round(raw_keypoint[0, frame_indices], 1).tolist(),
        "analyzed": np.round(keypoint[0, frame_indices], 1).tolist(),
        "confidence": np.round(keypoint_score[0, frame_indices], 3).tolist(),
        "fps": round(float(fps), 3),
        "sampling_fps": round(min(float(fps), POSE_ANIMATION_FPS), 3),
    }
    corrected_full = correct(
        raw_keypoint,
        keypoint_score,
        assessment=assessment,
        config=assessment_config,
    )
    if exercise == "squat":
        _check_corrected_squat(corrected_full, assessment, assessment_config, fps, analyze)
    corrected_pose = {
        **{key: value for key, value in corrected_full.items()
           if key not in {"keypoints", "confidence"}},
        "keypoints": np.asarray(corrected_full["keypoints"])[frame_indices].tolist(),
        "confidence": np.asarray(corrected_full["confidence"])[frame_indices].tolist(),
    }

    return {
        "exercise": exercise,
        "score": round(predicted_score, 2) if predicted_score is not None else None,
        "score_status": "available" if predicted_score is not None else "unconfigured",
        "assessment_score": assessment_score,
        "predicted_label": predicted_label,
        "predicted_label_name": label_names[predicted_label] if label_names else None,
        "label_mapping_status": "available" if label_names else "unconfigured",
        "predicted_label_from_score": label_from_score,
        "predicted_label_from_score_name": (
            label_names[label_from_score] if label_names and label_from_score is not None else None
        ),
        "confidence": round(float(np.max(probs)), 4) if probs is not None else None,
        "class_probabilities": [round(float(prob), 4) for prob in probs] if probs is not None else [],
        "probabilities": {
            name: round(float(probs[index]), 4)
            for index, name in enumerate(label_names or ("class_0", "class_1", "class_2"))
        } if probs is not None else {},
        "total_frames": int(total_frames),
        "fps": round(float(fps), 3),
        "img_shape": [int(img_shape[0]), int(img_shape[1])],
        "device": device,
        "pose_model_size": model_size,
        "assessment": assessment,
        "pose_animation": pose_animation,
        "corrected_pose": corrected_pose,
    }


def _check_corrected_squat(corrected_full, assessment, assessment_config, fps, analyze):
    corrected_assessment = analyze(
        np.asarray(corrected_full["keypoints"], dtype=np.float32),
        np.asarray(corrected_full["confidence"], dtype=np.float32),
        fps=fps,
        config=assessment_config,
    )
    remaining_violations = []
    if assessment["repetitions"] and not corrected_assessment["repetitions"]:
        remaining_violations.append("Corrected pose has no complete repetition")
    for rep in corrected_assessment["repetitions"]:
        if rep["po"]["classification"] != "target":
            remaining_violations.append(f"Rep {rep['index']}: {rep['po']['classification']}")
        remaining_violations.extend(
            f"Rep {rep['index']}: {note}" for note in rep["cf"]["violations"]
        )
    corrected_full["remaining_violations"] = remaining_violations
