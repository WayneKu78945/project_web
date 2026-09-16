
from __future__ import annotations

import argparse
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


COCO = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}


@dataclass(frozen=True)
class SquatAssessmentConfig:
    """Thresholds for the 2D proxy implementation described in spec.docx."""

    keypoint_conf: float = 0.30
    smooth_window_sec: float = 0.15
    standing_sample_ratio: float = 0.10
    standing_margin_deg: float = 12.0
    min_rep_duration_sec: float = 0.55
    min_peak_prominence_deg: float = 8.0
    min_depth_deg: float = 55.0
    max_target_depth_deg: float = 80.0
    po_score_center_deg: float = 68.0  # Kept for old callers; PO no longer uses a single full-score center.
    po_bottom_window_sec: float = 0.16
    po_shallow_penalty_per_deg: float = 3.0
    po_deep_penalty_per_deg: float = 0.75
    enable_lr_asymmetry_check: bool = False
    lr_asymmetry_deg: float = 18.0
    cf_min_violation_duration_sec: float = 0.30
    cf_min_violation_rep_ratio: float = 0.20
    trunk_tilt_limit_deg: float = 15.0
    trunk_tilt_penalty_per_deg: float = 3.0
    wrist_shoulder_level_limit: float = 0.2
    arm_level_penalty_per_norm: float = 120.0
    elbow_extension_min_deg: float = 170.0
    elbow_penalty_per_deg: float = 2.0
    fv_delta_sec: float = 0.30
    fv_score_exponent: float = 4.0
    rhythm_tolerance_ratio: float = 0.20


def correct_squat_pose_from_user(
    keypoints: np.ndarray,
    keypoint_scores: np.ndarray | None = None,
    assessment: dict[str, Any] | None = None,
    config: SquatAssessmentConfig | None = None,
) -> dict[str, Any]:
    """Apply filtered corrections only to PO/CF violations.

    The returned motion starts with the user's own coordinates. Left and right
    legs are evaluated independently and rotated around their fixed ankles;
    left and right arms are also evaluated and corrected independently. The
    assessment's repetition timing is retained.
    """
    cfg = config or SquatAssessmentConfig()
    source, scores = _coerce_keypoints(keypoints, keypoint_scores)
    if not len(source):
        raise ValueError("No user frames were provided")
    if scores is None:
        scores = np.ones((len(source), 17), dtype=np.float32)
    scores = scores.copy()
    scores[:, :5] = 0.0
    fps = float(assessment.get("metadata", {}).get("fps", 30.0)) if assessment else 30.0
    if assessment is None:
        assessment = analyze_squat(source, scores, fps=fps, config=cfg)
    filled = _interpolate_missing(_mask_low_confidence(source, scores, cfg.keypoint_conf))

    safe_depth_low = cfg.min_depth_deg + 3.0
    safe_depth_high = cfg.max_target_depth_deg - 3.0
    target_depth_center = float(np.clip(68.0, safe_depth_low, safe_depth_high))
    target_depth_deep = float(np.clip(72.0, safe_depth_low, safe_depth_high))
    safe_trunk = cfg.trunk_tilt_limit_deg - 2.0
    safe_wrist = cfg.wrist_shoulder_level_limit - 0.02
    safe_elbow = cfg.elbow_extension_min_deg + 2.0

    shoulder_center = (filled[:, COCO["left_shoulder"]] + filled[:, COCO["right_shoulder"]]) / 2.0
    hip_center = (filled[:, COCO["left_hip"]] + filled[:, COCO["right_hip"]]) / 2.0
    trunk_lengths = np.linalg.norm(shoulder_center - hip_center, axis=1)
    trunk_valid = np.all(scores[:, [5, 6, 11, 12]] >= cfg.keypoint_conf, axis=1)
    torso_length = float(np.median(trunk_lengths[trunk_valid])) if np.any(trunk_valid) else 80.0
    torso_length = max(torso_length, 10.0)

    def rotate(vector: np.ndarray, angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]])

    def ease(value: float) -> float:
        value = float(np.clip(value, 0.0, 1.0))
        return value * value * (3.0 - 2.0 * value)

    standing = list(range(max(3, int(round(len(source) * cfg.standing_sample_ratio)))))
    for rep in assessment.get("repetitions", []):
        standing.extend([rep["start_frame"], rep["end_frame"]])
    standing = [index for index in standing if index < len(source)]
    trunk_vectors = shoulder_center - hip_center
    signed_trunk = _signed_trunk_angle_series(filled)
    standing_signed = float(np.median(signed_trunk[standing]))

    flexion_by_side: dict[str, np.ndarray] = {}
    forward_by_side: dict[str, float] = {}
    for side in ("left", "right"):
        knee, ankle = COCO[f"{side}_knee"], COCO[f"{side}_ankle"]
        raw_flex = _knee_flexion_series(filled, side)
        baseline = _standing_flexion_baseline(raw_flex, cfg)
        flexion_by_side[side] = _correct_by_standing_baseline(raw_flex, baseline)
        knee_forward = filled[:, knee, 0] - filled[:, ankle, 0]
        forward_valid = (
            (scores[:, knee] >= cfg.keypoint_conf)
            & (scores[:, ankle] >= cfg.keypoint_conf)
            & (np.abs(knee_forward) >= 5.0)
        )
        forward = float(np.median(knee_forward[forward_valid])) if np.any(forward_valid) else 1.0
        forward_by_side[side] = -1.0 if forward < 0 else 1.0

    candidate = source.copy()
    applied: set[str] = set()

    for rep in assessment.get("repetitions", []):
        start = max(0, rep["start_frame"])
        bottom = rep["bottom_frame"]
        end = min(len(source) - 1, rep["end_frame"])
        bottom_window = _bottom_window_slice(bottom, len(source), fps, cfg)
        depth_corrections: dict[str, tuple[float, float]] = {}
        for side in ("left", "right"):
            hip, knee, ankle = (COCO[f"{side}_{name}"] for name in ("hip", "knee", "ankle"))
            valid = np.all(
                scores[bottom_window][:, [hip, knee, ankle]] >= cfg.keypoint_conf,
                axis=1,
            )
            actual_depth = _nanmedian_or_none(flexion_by_side[side][bottom_window], valid)
            if actual_depth is None:
                continue
            depth_class = _po_depth_classification(actual_depth, cfg)[0]
            if depth_class == "too_shallow":
                depth_corrections[side] = (actual_depth, target_depth_center)
            elif depth_class == "too_deep":
                depth_corrections[side] = (actual_depth, target_depth_deep)
        cf_labels = " ".join(rep.get("cf", {}).get("violations", [])).lower()
        trunk_flag = "trunk forward tilt" in cf_labels
        wrist_flags = {
            side: f"{side} wrist is not held near shoulder level" in cf_labels
            for side in ("left", "right")
        }
        elbow_flags = {
            side: f"{side} elbow is not extended" in cf_labels
            for side in ("left", "right")
        }

        for frame in range(start, end + 1):
            original = filled[frame]
            if depth_corrections:
                weight = (ease((frame - start) / max(1, bottom - start)) if frame <= bottom
                          else ease((end - frame) / max(1, end - bottom)))
                original_hip_center = (original[COCO["left_hip"]] + original[COCO["right_hip"]]) / 2.0
                corrected_any_leg = False
                for side, (actual_depth, depth_target) in depth_corrections.items():
                    angle_delta = np.deg2rad((depth_target - actual_depth) * weight)
                    ankle, knee, hip = (
                        COCO[f"{side}_{name}"] for name in ("ankle", "knee", "hip")
                    )
                    if abs(angle_delta) <= 1e-6 or np.any(
                        scores[frame, [ankle, knee, hip]] < cfg.keypoint_conf
                    ):
                        continue
                    shin = original[knee] - original[ankle]
                    thigh = original[hip] - original[knee]
                    cross = shin[0] * thigh[1] - shin[1] * thigh[0]
                    turn = -np.sign(cross) if abs(cross) > 1e-5 else forward_by_side[side]
                    shin_rotation = turn * angle_delta * 0.55
                    thigh_rotation = -turn * angle_delta * 0.45
                    new_knee = original[ankle] + rotate(shin, shin_rotation)
                    new_hip = new_knee + rotate(thigh, thigh_rotation)
                    candidate[frame, knee] = new_knee
                    candidate[frame, hip] = new_hip
                    corrected_any_leg = True
                if corrected_any_leg:
                    corrected_hip_center = (
                        candidate[frame, COCO["left_hip"]]
                        + candidate[frame, COCO["right_hip"]]
                    ) / 2.0
                    upper_shift = corrected_hip_center - original_hip_center
                    for side in ("left", "right"):
                        for upper_joint in ("shoulder", "elbow", "wrist"):
                            joint = COCO[f"{side}_{upper_joint}"]
                            candidate[frame, joint] = source[frame, joint] + upper_shift
                    applied.add("depth")

            if trunk_flag and np.all(scores[frame, [5, 6, 11, 12]] >= cfg.keypoint_conf):
                current = signed_trunk[frame]
                trunk_delta = (current - standing_signed + 180.0) % 360.0 - 180.0
                if abs(trunk_delta) > cfg.trunk_tilt_limit_deg:
                    target_delta = np.sign(trunk_delta) * safe_trunk
                    angle_delta = np.deg2rad(target_delta - trunk_delta)
                    corrected_trunk = rotate(trunk_vectors[frame], angle_delta)
                    current_hip_center = (candidate[frame, 11] + candidate[frame, 12]) / 2.0
                    new_shoulder_center = current_hip_center + corrected_trunk
                    current_shoulder_center = (candidate[frame, 5] + candidate[frame, 6]) / 2.0
                    shift = new_shoulder_center - current_shoulder_center
                    for side in ("left", "right"):
                        for upper_joint in ("shoulder", "elbow", "wrist"):
                            joint = COCO[f"{side}_{upper_joint}"]
                            candidate[frame, joint] += shift
                    applied.add("trunk")

            for side in ("left", "right"):
                shoulder_idx, elbow_idx, wrist_idx = _side_joint_indices(side)
                arm_joints = [shoulder_idx, elbow_idx, wrist_idx]
                if np.any(scores[frame, arm_joints] < cfg.keypoint_conf):
                    continue
                shoulder = candidate[frame, shoulder_idx]
                elbow = candidate[frame, elbow_idx]
                wrist = candidate[frame, wrist_idx]
                if elbow_flags[side]:
                    upper = elbow - shoulder
                    lower = wrist - elbow
                    turn = np.arctan2(
                        upper[0] * lower[1] - upper[1] * lower[0], np.dot(upper, lower)
                    )
                    inner = 180.0 - abs(np.degrees(turn))
                    if inner < cfg.elbow_extension_min_deg:
                        turn_sign = np.sign(turn) if abs(turn) > 1e-6 else 1.0
                        desired_turn = turn_sign * np.deg2rad(180.0 - safe_elbow)
                        candidate[frame, wrist_idx] = elbow + rotate(lower, desired_turn - turn)
                        wrist = candidate[frame, wrist_idx]
                        applied.add("elbow")

                if wrist_flags[side]:
                    shoulder_width = max(float(np.linalg.norm(original[6] - original[5])), 1.0)
                    original_level = abs(original[wrist_idx, 1] - original[shoulder_idx, 1]) / shoulder_width
                    if original_level > cfg.wrist_shoulder_level_limit:
                        upper = elbow - shoulder
                        whole = wrist - shoulder
                        length = float(np.linalg.norm(whole))
                        if length > 1.0:
                            target_y = np.sign(original[wrist_idx, 1] - original[shoulder_idx, 1])
                            target_y *= min(safe_wrist * shoulder_width, length * 0.95)
                            target_x = np.sign(whole[0]) * np.sqrt(
                                max(length * length - target_y * target_y, 0.0)
                            )
                            delta = np.arctan2(target_y, target_x) - np.arctan2(whole[1], whole[0])
                            delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
                            candidate[frame, elbow_idx] = shoulder + rotate(upper, delta)
                            candidate[frame, wrist_idx] = shoulder + rotate(whole, delta)
                            applied.add("wrist")

    offsets = candidate - source
    dt = 1.0 / max(fps, 1.0)
    previous_input = np.zeros((17, 2), dtype=np.float32)
    previous_derivative = np.zeros((17, 2), dtype=np.float32)
    previous_filtered = np.zeros((17, 2), dtype=np.float32)
    limited = np.zeros_like(offsets)
    max_step = 0.05 * torso_length

    # One Euro Filter: adapt the offset cutoff to its filtered derivative.
    for frame, value in enumerate(offsets):
        derivative = (value - previous_input) / dt
        alpha_derivative = (2.0 * np.pi * dt) / (1.0 + 2.0 * np.pi * dt)
        smooth_derivative = alpha_derivative * derivative + (1.0 - alpha_derivative) * previous_derivative
        cutoff = 3.0 + 0.05 * np.linalg.norm(smooth_derivative, axis=1)
        alpha = (2.0 * np.pi * cutoff * dt) / (1.0 + 2.0 * np.pi * cutoff * dt)
        filtered = alpha[:, None] * value + (1.0 - alpha[:, None]) * previous_filtered
        limited[frame] = filtered
        previous_input = value
        previous_derivative = smooth_derivative
        previous_filtered = filtered

    # Keep frames and joints with no violation exactly at the user's input
    # coordinates. Project the remaining offsets onto the per-frame step limit
    # from both directions so the return to zero is smooth as well.
    allowed = np.linalg.norm(offsets, axis=2) > 1e-6
    limited[~allowed] = 0.0
    projection_passes = 0
    for _ in range(2):
        projection_passes += 1
        previous = np.zeros((17, 2), dtype=np.float32)
        for frame in range(len(limited)):
            step = limited[frame] - previous
            length = np.linalg.norm(step, axis=1)
            scale = np.minimum(1.0, max_step / np.maximum(length, 1e-6))
            limited[frame] = np.where(allowed[frame, :, None],
                                      previous + step * scale[:, None], 0.0)
            previous = limited[frame]
        following = np.zeros((17, 2), dtype=np.float32)
        for frame in range(len(limited) - 1, -1, -1):
            step = limited[frame] - following
            length = np.linalg.norm(step, axis=1)
            scale = np.minimum(1.0, max_step / np.maximum(length, 1e-6))
            limited[frame] = np.where(allowed[frame, :, None],
                                      following + step * scale[:, None], 0.0)
            following = limited[frame]
        changes = np.diff(np.concatenate([np.zeros_like(limited[:1]), limited], axis=0), axis=0)
        if np.max(np.linalg.norm(changes, axis=2)) <= max_step + 1e-5:
            break

    # Keep the clipped path even if a very brief correction cannot reach the
    # requested target; never discard a joint's whole-video correction.
    joint_groups = {
        "depth": [11, 12, 13, 14],
        "trunk": [5, 6],
        "wrist": [7, 8, 9, 10],
        "elbow": [9, 10],
    }
    applied = {
        label for label in applied
        if np.any(np.linalg.norm(limited[:, joint_groups[label]], axis=2) > 1e-6)
    }

    corrected = source.astype(np.float64) + limited.astype(np.float64)
    return {
        "keypoints": corrected.tolist(),
        "confidence": np.round(scores, 3).tolist(),
        "safe_depth_range_deg": [round(safe_depth_low, 2), round(safe_depth_high, 2)],
        "reference_depth_targets_deg": {
            "too_shallow": round(target_depth_center, 2),
            "too_deep": round(target_depth_deep, 2),
        },
        "safe_trunk_delta_deg": round(safe_trunk, 2),
        "safe_wrist_distance_norm": round(safe_wrist, 3),
        "safe_elbow_deg": round(safe_elbow, 2),
        "corrections_applied": sorted(applied),
        "max_step_px": round(max_step, 3),
        "limiter_projection_passes": projection_passes,
        "method": "bilateral_selective_one_euro_pose_correction",
    }

def analyze_squat(
    keypoints: np.ndarray,
    keypoint_scores: np.ndarray | None = None,
    fps: float = 30.0,
    config: SquatAssessmentConfig | None = None,
) -> dict[str, Any]:
    """
    Analyze squat keypoints using the PO/CF/FV standard from spec.docx.

    Args:
        keypoints: COCO-17 pose data. Accepts (T, 17, 2), (T, 17, 3),
            (1, T, 17, 2/3), or MMAaction-style (M, T, V, C). The first
            person is used when M > 1.
        keypoint_scores: Optional confidence array with shape (T, 17) or
            (1, T, 17). If omitted and keypoints has C >= 3, the third channel
            is treated as confidence.
        fps: Video frame rate.
        config: Optional threshold configuration.

    Returns:
        JSON-serializable dict containing per-repetition PO/CF/FV details and
        an overall summary. The PO values are 2D proxy angles; for true KIMORE
        equivalence use 3D skeleton data.
    """
    cfg = config or SquatAssessmentConfig()
    fps = float(fps) if fps and fps > 0 else 30.0

    points, scores = _coerce_keypoints(keypoints, keypoint_scores)
    if len(points) == 0:
        return _empty_result(fps, "No frames were provided.")

    points = _mask_low_confidence(points, scores, cfg.keypoint_conf)
    points = _interpolate_missing(points)

    raw_left_flex = _knee_flexion_series(points, side="left")
    raw_right_flex = _knee_flexion_series(points, side="right")
    reliable_flexion = np.isfinite(raw_left_flex).any() or np.isfinite(raw_right_flex).any()
    if not reliable_flexion:
        return _empty_result(
            fps,
            "No reliable hip, knee, and ankle keypoints were detected.",
            frame_count=len(points),
        )
    left_baseline = _standing_flexion_baseline(raw_left_flex, cfg)
    right_baseline = _standing_flexion_baseline(raw_right_flex, cfg)
    left_flex = _correct_by_standing_baseline(raw_left_flex, left_baseline)
    right_flex = _correct_by_standing_baseline(raw_right_flex, right_baseline)
    flexions = np.stack([left_flex, right_flex])
    valid_flexions = np.isfinite(flexions)
    flexion_counts = valid_flexions.sum(axis=0)
    flexion = np.divide(
        np.where(valid_flexions, flexions, 0.0).sum(axis=0),
        flexion_counts,
        out=np.full(len(points), np.nan, dtype=np.float32),
        where=flexion_counts > 0,
    )
    flexion = _smooth_series(flexion, _window_frames(cfg.smooth_window_sec, fps))

    reps = _segment_repetitions(flexion, fps, cfg)
    baselines = _standing_baselines(points, flexion, reps, cfg)

    repetition_results = []
    for rep_index, rep in enumerate(reps, start=1):
        po = _evaluate_po(rep, left_flex, right_flex, scores, fps, cfg)
        cf = _evaluate_cf(rep, points, scores, baselines, fps, cfg)
        repetition_results.append(
            {
                "index": rep_index,
                "start_frame": int(rep["start"]),
                "bottom_frame": int(rep["bottom"]),
                "end_frame": int(rep["end"]),
                "duration_sec": _round((rep["end"] - rep["start"]) / fps),
                "po": po,
                "cf": cf,
            }
        )

    _attach_fv(repetition_results, reps, fps, cfg)
    summary = _summarize(repetition_results, fps)

    return {
        "metadata": {
            "fps": _round(fps),
            "frame_count": int(len(points)),
            "keypoint_layout": "coco17",
            "method": "2D proxy PO/CF/FV based on spec.docx",
            "warning": (
                "PO/CF/FV here are image-plane proxy metrics. A single 2D RGB "
                "front view should not be treated as true sagittal-plane knee "
                "flexion or a direct KIMORE clinical score."
            ),
            "po_standing_baseline_deg": {
                "left": _round(left_baseline),
                "right": _round(right_baseline),
            },
            "body_sides_evaluated": ["left", "right"],
            "low_confidence_policy": {
                "threshold": _round(cfg.keypoint_conf),
                "po_score": "includes interpolated low-confidence bottom-window frames",
                "po_score_excluding_low_confidence_frames": "uses only bottom-window frames whose hip/knee/ankle keypoints meet threshold",
                "cf_score": "includes interpolated low-confidence frames",
                "cf_score_excluding_low_confidence_frames": "averages only frames whose required CF keypoints meet threshold",
                "camera_issue_rule": (
                    "reported when low-confidence required keypoints persist for "
                    f"{_round(cfg.cf_min_violation_duration_sec)} sec or "
                    f"{_round(cfg.cf_min_violation_rep_ratio * 100)}% of the repetition"
                ),
            },
        },
        "repetitions": repetition_results,
        "summary": summary,
    }


def estimate_squat(
    keypoints: np.ndarray,
    keypoint_scores: np.ndarray | None = None,
    fps: float = 30.0,
    config: SquatAssessmentConfig | None = None,
) -> dict[str, Any]:
    """Backward-friendly alias for analyze_squat()."""
    return analyze_squat(keypoints, keypoint_scores=keypoint_scores, fps=fps, config=config)


def analyze_video(
    video_path: str | Path,
    pose_model_path: str | Path = "yolo26x-pose.pt",
    device: str | None = None,
    pose_conf: float = 0.35,
    keypoint_conf: float = 0.30,
    config: SquatAssessmentConfig | None = None,
    include_corrected_pose: bool = False,
) -> dict[str, Any]:
    """
    Run YOLO pose on a video, then analyze the extracted skeleton with PO/CF/FV.

    This is the convenient entry point when you want to pass a raw video path
    instead of a prebuilt skeleton_data.pkl annotation.
    """
    keypoints, scores, fps, frame_count = extract_video_keypoints(
        video_path,
        pose_model_path=pose_model_path,
        device=device,
        pose_conf=pose_conf,
        keypoint_conf=keypoint_conf,
    )
    cfg = config or SquatAssessmentConfig(
        keypoint_conf=keypoint_conf,
    )
    result = analyze_squat(keypoints, scores, fps=fps, config=cfg)
    result["metadata"]["video_path"] = str(Path(video_path))
    result["metadata"]["pose_model_path"] = str(Path(pose_model_path))
    result["metadata"]["source_frame_count"] = int(frame_count)
    if include_corrected_pose:
        result["corrected_pose"] = correct_squat_pose_from_user(
            keypoints, scores, assessment=result, config=cfg
        )
    return result


def extract_video_keypoints(
    video_path: str | Path,
    pose_model_path: str | Path = "yolo26x-pose.pt",
    device: str | None = None,
    pose_conf: float = 0.35,
    keypoint_conf: float = 0.30,
    max_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Extract center-person COCO-17 keypoints from a video with Ultralytics YOLO."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Direct video analysis requires opencv-python and ultralytics. "
            "Install requirements.txt or run from the project virtual environment."
        ) from exc

    video_path = Path(video_path)
    pose_model_path = Path(pose_model_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not pose_model_path.exists():
        raise FileNotFoundError(f"Pose model not found: {pose_model_path}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")

    if device is None:
        device = _default_device()

    pose_model = YOLO(str(pose_model_path))
    try:
        pose_model.to(device)
    except Exception:
        pass

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0

    keypoints_list = []
    scores_list = []
    frame_count = 0
    try:
        while True:
            if max_frames is not None and frame_count >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            frame_count += 1

            results = pose_model.predict(
                frame,
                conf=pose_conf,
                verbose=False,
                device=device,
            )
            keypoints, scores = _get_center_person_from_yolo(
                results,
                frame_width,
                frame_height,
                keypoint_conf,
            )
            if keypoints is None:
                keypoints = np.zeros((17, 2), dtype=np.float32)
                scores = np.zeros(17, dtype=np.float32)

            scores = scores.astype(np.float32)
            scores[:5] = 0.0
            keypoints_list.append(keypoints.astype(np.float32))
            scores_list.append(scores)
    finally:
        cap.release()

    if not keypoints_list:
        raise RuntimeError(f"No frames were read from video: {video_path}")

    return (
        np.asarray(keypoints_list, dtype=np.float32),
        np.asarray(scores_list, dtype=np.float32),
        fps,
        frame_count,
    )


def _coerce_keypoints(
    keypoints: np.ndarray,
    keypoint_scores: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[1] < 17 or arr.shape[2] < 2:
        raise ValueError(
            "keypoints must have shape (T, 17, 2/3) or (M, T, 17, 2/3)."
        )

    scores = None
    if keypoint_scores is not None:
        scores = np.asarray(keypoint_scores, dtype=np.float32)
        if scores.ndim == 3:
            scores = scores[0]
        if scores.shape[0] != arr.shape[0] or scores.shape[1] < 17:
            raise ValueError("keypoint_scores must match keypoints frames and joints.")
        scores = scores[:, :17]
    elif arr.shape[2] >= 3:
        scores = arr[:, :17, 2]

    return arr[:, :17, :2].copy(), scores


def _default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _get_center_person_from_yolo(
    results: Any,
    frame_width: int,
    frame_height: int,
    keypoint_conf: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not results or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return None, None

    all_keypoints = results[0].keypoints.xy
    all_scores = results[0].keypoints.conf
    frame_center = np.array([frame_width / 2.0, frame_height / 2.0], dtype=np.float32)
    best_idx = None
    best_distance = float("inf")

    for idx, keypoint_tensor in enumerate(all_keypoints):
        keypoints = keypoint_tensor.detach().cpu().numpy().astype(np.float32)
        if all_scores is None:
            scores = np.ones(17, dtype=np.float32)
        else:
            scores = all_scores[idx].detach().cpu().numpy().astype(np.float32)

        hip_center = (keypoints[COCO["left_hip"]] + keypoints[COCO["right_hip"]]) / 2.0
        if np.allclose(hip_center, 0.0):
            visible = keypoints[scores >= keypoint_conf]
            if len(visible) == 0:
                continue
            person_center = visible.mean(axis=0)
        else:
            person_center = hip_center

        distance = float(np.linalg.norm(person_center - frame_center))
        if distance < best_distance:
            best_distance = distance
            best_idx = idx

    if best_idx is None:
        return None, None

    keypoints = all_keypoints[best_idx].detach().cpu().numpy().astype(np.float32)
    if all_scores is None:
        scores = np.ones(17, dtype=np.float32)
    else:
        scores = all_scores[best_idx].detach().cpu().numpy().astype(np.float32)
    return keypoints, scores


def _mask_low_confidence(
    points: np.ndarray,
    scores: np.ndarray | None,
    keypoint_conf: float,
) -> np.ndarray:
    if scores is None:
        return points
    masked = points.copy()
    invalid = scores < keypoint_conf
    masked[invalid] = np.nan
    return masked


def _interpolate_missing(points: np.ndarray) -> np.ndarray:
    filled = points.copy()
    frames = np.arange(filled.shape[0], dtype=np.float32)
    for joint in range(filled.shape[1]):
        for coord in range(filled.shape[2]):
            values = filled[:, joint, coord]
            valid = np.isfinite(values)
            if valid.sum() == 0:
                filled[:, joint, coord] = 0.0
            elif valid.sum() == 1:
                filled[:, joint, coord] = values[valid][0]
            else:
                filled[:, joint, coord] = np.interp(frames, frames[valid], values[valid])
    return filled


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    denom = np.where(denom <= 1e-6, np.nan, denom)
    cosine = np.sum(ba * bc, axis=-1) / denom
    cosine = np.clip(cosine, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def _point_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float(_angle(a[None, :], b[None, :], c[None, :])[0])


def _knee_flexion_series(points: np.ndarray, side: str) -> np.ndarray:
    if side == "left":
        hip, knee, ankle = COCO["left_hip"], COCO["left_knee"], COCO["left_ankle"]
    elif side == "right":
        hip, knee, ankle = COCO["right_hip"], COCO["right_knee"], COCO["right_ankle"]
    else:
        raise ValueError("side must be 'left' or 'right'.")
    inner = _angle(points[:, hip], points[:, knee], points[:, ankle])
    return 180.0 - inner


def _window_frames(seconds: float, fps: float) -> int:
    frames = max(1, int(round(seconds * fps)))
    return frames + 1 if frames % 2 == 0 else frames


def _smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if window <= 1 or len(values) < 3:
        return values
    valid = np.isfinite(values).astype(np.float32)
    safe = np.where(np.isfinite(values), values, 0.0)
    kernel = np.ones(window, dtype=np.float32)
    weighted = np.convolve(safe, kernel, mode="same")
    counts = np.convolve(valid, kernel, mode="same")
    return weighted / np.maximum(counts, 1.0)


def _correct_by_standing_baseline(values: np.ndarray, baseline: float) -> np.ndarray:
    corrected = np.asarray(values, dtype=np.float32) - float(baseline)
    return np.maximum(corrected, 0.0)


def _segment_repetitions(
    flexion: np.ndarray,
    fps: float,
    cfg: SquatAssessmentConfig,
) -> list[dict[str, int]]:
    if len(flexion) < 3 or not np.isfinite(flexion).any():
        return []

    baseline = _standing_flexion_baseline(flexion, cfg)
    start_threshold = baseline + cfg.standing_margin_deg
    min_gap = max(1, int(round(cfg.min_rep_duration_sec * fps)))
    candidates = _find_local_maxima(flexion, min_gap, cfg.min_peak_prominence_deg)

    reps: list[dict[str, int]] = []
    for peak in candidates:
        if flexion[peak] < max(start_threshold + cfg.min_peak_prominence_deg, 20.0):
            continue

        start = peak
        while start > 0 and flexion[start] > start_threshold:
            start -= 1

        end = peak
        last = len(flexion) - 1
        while end < last and flexion[end] > start_threshold:
            end += 1

        if end - start < min_gap:
            continue
        if reps and start <= reps[-1]["end"]:
            if flexion[peak] > flexion[reps[-1]["bottom"]]:
                reps[-1] = {"start": reps[-1]["start"], "bottom": int(peak), "end": int(end)}
            continue
        reps.append({"start": int(start), "bottom": int(peak), "end": int(end)})

    return reps


def _standing_flexion_baseline(
    flexion: np.ndarray,
    cfg: SquatAssessmentConfig,
) -> float:
    n = max(3, int(round(len(flexion) * cfg.standing_sample_ratio)))
    head = flexion[:n]
    if np.isfinite(head).any():
        return float(np.nanmedian(head))
    finite_flexion = flexion[np.isfinite(flexion)]
    if len(finite_flexion) == 0:
        return 0.0
    return float(np.percentile(finite_flexion, 15))


def _find_local_maxima(values: np.ndarray, min_gap: int, min_prominence: float) -> list[int]:
    candidates = []
    for idx in range(1, len(values) - 1):
        if values[idx] >= values[idx - 1] and values[idx] > values[idx + 1]:
            left = max(0, idx - min_gap)
            right = min(len(values), idx + min_gap + 1)
            local_floor = min(float(np.nanmin(values[left : idx + 1])), float(np.nanmin(values[idx:right])))
            if values[idx] - local_floor >= min_prominence:
                candidates.append(idx)

    selected: list[int] = []
    for idx in candidates:
        if not selected or idx - selected[-1] >= min_gap:
            selected.append(idx)
        elif values[idx] > values[selected[-1]]:
            selected[-1] = idx
    return selected


def _standing_baselines(
    points: np.ndarray,
    flexion: np.ndarray,
    reps: list[dict[str, int]],
    cfg: SquatAssessmentConfig,
) -> dict[str, float]:
    n = max(3, int(round(len(points) * cfg.standing_sample_ratio)))
    standing_indices = list(range(n))
    for rep in reps:
        standing_indices.extend([rep["start"], rep["end"]])
    standing_indices = [idx for idx in standing_indices if 0 <= idx < len(points)]
    standing_points = points[standing_indices]

    shoulder_width = _distance_series(standing_points, COCO["left_shoulder"], COCO["right_shoulder"])
    ankle_width = _distance_series(standing_points, COCO["left_ankle"], COCO["right_ankle"])
    knee_width = _distance_series(standing_points, COCO["left_knee"], COCO["right_knee"])
    hip_width = _distance_series(standing_points, COCO["left_hip"], COCO["right_hip"])

    return {
        "flexion": _safe_nanmedian(flexion[standing_indices]),
        "shoulder_width": max(_safe_nanmedian(shoulder_width), 1.0),
        "ankle_width": _safe_nanmedian(ankle_width),
        "knee_width": _safe_nanmedian(knee_width),
        "hip_width": _safe_nanmedian(hip_width),
        "knee_ankle_ratio": _safe_ratio(_safe_nanmedian(knee_width), _safe_nanmedian(ankle_width)),
        "trunk_angle": _safe_nanmedian(_trunk_angle_series(standing_points)),
        "trunk_signed_angle": _safe_nanmedian(_signed_trunk_angle_series(standing_points)),
    }


def _evaluate_po(
    rep: dict[str, int],
    left_flex: np.ndarray,
    right_flex: np.ndarray,
    scores: np.ndarray | None,
    fps: float,
    cfg: SquatAssessmentConfig,
) -> dict[str, Any]:
    bottom_window = _bottom_window_slice(rep["bottom"], len(left_flex), fps, cfg)
    s = scores[bottom_window] if scores is not None else np.ones((len(left_flex[bottom_window]), 17), dtype=np.float32)
    left_depth = _safe_nanmedian(left_flex[bottom_window])
    right_depth = _safe_nanmedian(right_flex[bottom_window])
    depth = float(np.mean([left_depth, right_depth]))
    asymmetry = abs(left_depth - right_depth)

    left_valid = _component_confidence_mask(
        s,
        [COCO["left_hip"], COCO["left_knee"], COCO["left_ankle"]],
        cfg.keypoint_conf,
    )
    right_valid = _component_confidence_mask(
        s,
        [COCO["right_hip"], COCO["right_knee"], COCO["right_ankle"]],
        cfg.keypoint_conf,
    )
    left_depth_excluding_low_conf = _nanmedian_or_none(left_flex[bottom_window], left_valid)
    right_depth_excluding_low_conf = _nanmedian_or_none(right_flex[bottom_window], right_valid)
    depth_excluding_low_conf = _mean_available(
        [left_depth_excluding_low_conf, right_depth_excluding_low_conf]
    )
    depth_class, depth_note = _po_depth_classification(depth, cfg)
    left_depth_class, left_depth_note = _po_depth_classification(left_depth, cfg)
    right_depth_class, right_depth_note = _po_depth_classification(right_depth, cfg)
    side_classes = {left_depth_class, right_depth_class}
    if side_classes != {"target"}:
        if "too_shallow" in side_classes and "too_deep" not in side_classes:
            depth_class, depth_note = "too_shallow", "one or both legs are below target depth"
        elif "too_deep" in side_classes and "too_shallow" not in side_classes:
            depth_class, depth_note = "too_deep", "one or both legs exceed target depth"
        elif "too_shallow" in side_classes and "too_deep" in side_classes:
            shallow_error = max(cfg.min_depth_deg - left_depth, cfg.min_depth_deg - right_depth, 0.0)
            deep_error = max(
                left_depth - cfg.max_target_depth_deg,
                right_depth - cfg.max_target_depth_deg,
                0.0,
            )
            depth_class = "too_shallow" if shallow_error >= deep_error else "too_deep"
            depth_note = "left and right legs fall on opposite sides of the target range"
    reliable_side_depths = [
        value for value in (left_depth_excluding_low_conf, right_depth_excluding_low_conf)
        if value is not None
    ]
    if depth_excluding_low_conf is None:
        depth_class_excluding_low_conf = None
    else:
        reliable_classes = [_po_depth_classification(value, cfg)[0] for value in reliable_side_depths]
        if all(label == "target" for label in reliable_classes):
            depth_class_excluding_low_conf = "target"
        elif "too_shallow" in reliable_classes:
            depth_class_excluding_low_conf = "too_shallow"
        else:
            depth_class_excluding_low_conf = "too_deep"

    notes = [depth_note]
    if left_depth_class != "target":
        notes.append(f"left leg: {left_depth_note}")
    if right_depth_class != "target":
        notes.append(f"right leg: {right_depth_note}")
    if cfg.enable_lr_asymmetry_check and asymmetry > cfg.lr_asymmetry_deg:
        notes.append("left/right knee flexion is asymmetric")

    camera_issues = _camera_issue_notes(
        {
            "left hip/knee/ankle at squat bottom": ~left_valid,
            "right hip/knee/ankle at squat bottom": ~right_valid,
        },
        fps,
        cfg,
    )

    return {
        "left_bottom_median_flexion_deg": _round(left_depth),
        "right_bottom_median_flexion_deg": _round(right_depth),
        "left_classification": left_depth_class,
        "right_classification": right_depth_class,
        "average_depth_deg": _round(depth),
        "left_bottom_median_flexion_excluding_low_confidence_deg": _round_or_none(left_depth_excluding_low_conf),
        "right_bottom_median_flexion_excluding_low_confidence_deg": _round_or_none(right_depth_excluding_low_conf),
        "average_depth_excluding_low_confidence_deg": _round_or_none(depth_excluding_low_conf),
        "asymmetry_deg": _round(asymmetry) if cfg.enable_lr_asymmetry_check else None,
        "asymmetry_check_enabled": bool(cfg.enable_lr_asymmetry_check),
        "classification": depth_class,
        "classification_excluding_low_confidence_frames": depth_class_excluding_low_conf,
        "score": _round(float(np.mean([
            _po_depth_score(left_depth, cfg), _po_depth_score(right_depth, cfg)
        ]))),
        "score_including_low_confidence_frames": _round(float(np.mean([
            _po_depth_score(left_depth, cfg), _po_depth_score(right_depth, cfg)
        ]))),
        "score_excluding_low_confidence_frames": (
            _round_or_none(float(np.mean([
                _po_depth_score(value, cfg) for value in reliable_side_depths
            ])))
            if reliable_side_depths
            else None
        ),
        "low_confidence_frame_ratio": {
            "left_hip_knee_ankle_bottom": _round(float(np.mean(~left_valid))) if len(left_valid) else 0.0,
            "right_hip_knee_ankle_bottom": _round(float(np.mean(~right_valid))) if len(right_valid) else 0.0,
        },
        "camera_issues": camera_issues,
        "notes": notes,
    }


def _evaluate_cf(
    rep: dict[str, int],
    points: np.ndarray,
    scores: np.ndarray | None,
    baselines: dict[str, float],
    fps: float,
    cfg: SquatAssessmentConfig,
) -> dict[str, Any]:
    sl = slice(rep["start"], rep["end"] + 1)
    p = points[sl]
    s = scores[sl] if scores is not None else np.ones((len(p), 17), dtype=np.float32)
    shoulder_width = max(float(baselines["shoulder_width"]), 1.0)
    signed_trunk = _signed_trunk_angle_series(p)
    trunk_delta = np.abs(
        (signed_trunk - baselines["trunk_signed_angle"] + 180.0) % 360.0 - 180.0
    )
    trunk_frames = trunk_delta > cfg.trunk_tilt_limit_deg
    trunk_scores = _upper_limit_score(
        trunk_delta,
        cfg.trunk_tilt_limit_deg,
        cfg.trunk_tilt_penalty_per_deg,
    )

    trunk_valid = _component_confidence_mask(
        s,
        [
            COCO["left_shoulder"],
            COCO["right_shoulder"],
            COCO["left_hip"],
            COCO["right_hip"],
        ],
        cfg.keypoint_conf,
    )
    component_scores = {
        "trunk_forward_tilt": _round(_nanmean_score(trunk_scores)),
    }
    component_scores_excluding_low_confidence = {
        "trunk_forward_tilt": _round_or_none(_nanmean_score(trunk_scores, trunk_valid)),
    }
    violation_checks = {
        "trunk forward tilt exceeds side-view tolerance": trunk_frames,
    }
    confidence_issues = {"trunk keypoints": ~trunk_valid}
    low_confidence_ratios = {
        "trunk_forward_tilt": _round(float(np.mean(~trunk_valid))) if len(trunk_valid) else 0.0,
    }
    metrics = {"max_trunk_delta_deg": _round(float(np.nanmax(trunk_delta)))}

    for side in ("left", "right"):
        shoulder_idx, elbow_idx, wrist_idx = _side_joint_indices(side)
        arm_level = np.abs(p[:, wrist_idx, 1] - p[:, shoulder_idx, 1]) / shoulder_width
        arm_level_frames = arm_level > cfg.wrist_shoulder_level_limit
        arm_level_scores = _upper_limit_score(
            arm_level, cfg.wrist_shoulder_level_limit, cfg.arm_level_penalty_per_norm
        )
        elbow_angle = _angle(p[:, shoulder_idx], p[:, elbow_idx], p[:, wrist_idx])
        elbow_frames = elbow_angle < cfg.elbow_extension_min_deg
        elbow_scores = _lower_limit_score(
            elbow_angle, cfg.elbow_extension_min_deg, cfg.elbow_penalty_per_deg
        )
        arm_valid = _component_confidence_mask(
            s, [shoulder_idx, wrist_idx], cfg.keypoint_conf
        )
        elbow_valid = _component_confidence_mask(
            s, [shoulder_idx, elbow_idx, wrist_idx], cfg.keypoint_conf
        )
        component_scores[f"{side}_arm_level"] = _round(_nanmean_score(arm_level_scores))
        component_scores[f"{side}_elbow_extension"] = _round(_nanmean_score(elbow_scores))
        component_scores_excluding_low_confidence[f"{side}_arm_level"] = _round_or_none(
            _nanmean_score(arm_level_scores, arm_valid)
        )
        component_scores_excluding_low_confidence[f"{side}_elbow_extension"] = _round_or_none(
            _nanmean_score(elbow_scores, elbow_valid)
        )
        violation_checks[f"{side} wrist is not held near shoulder level"] = arm_level_frames
        violation_checks[f"{side} elbow is not extended"] = elbow_frames
        confidence_issues[f"{side} arm keypoints"] = ~arm_valid
        confidence_issues[f"{side} elbow keypoints"] = ~elbow_valid
        low_confidence_ratios[f"{side}_arm_level"] = (
            _round(float(np.mean(~arm_valid))) if len(arm_valid) else 0.0
        )
        low_confidence_ratios[f"{side}_elbow_extension"] = (
            _round(float(np.mean(~elbow_valid))) if len(elbow_valid) else 0.0
        )
        metrics[f"max_{side}_wrist_shoulder_distance_norm"] = _round(
            float(np.nanmax(arm_level))
        )
        metrics[f"min_{side}_elbow_deg"] = _round(float(np.nanmin(elbow_angle)))

    violations = []
    for label, frames in violation_checks.items():
        if _is_sustained_violation(frames, fps, cfg):
            duration = _longest_true_run(frames) / fps
            ratio = float(np.mean(frames)) if len(frames) else 0.0
            violations.append(f"{label} for {_round(duration)} sec ({_round(ratio * 100)}% of rep)")

    camera_issues = _camera_issue_notes(confidence_issues, fps, cfg)

    return {
        "score": _round(float(np.mean(list(component_scores.values())))),
        "score_including_low_confidence_frames": _round(float(np.mean(list(component_scores.values())))),
        "score_excluding_low_confidence_frames": _round_or_none(
            _mean_available(component_scores_excluding_low_confidence.values())
        ),
        "component_scores": component_scores,
        "component_scores_excluding_low_confidence_frames": component_scores_excluding_low_confidence,
        "reliable_components": list(component_scores.keys()),
        "disabled_components": {
            "knee_valgus": "disabled for single side-view camera",
            "stance_width_unstable": "disabled for single side-view camera",
        },
        "body_sides": ["left", "right"],
        "violations": violations,
        "camera_issues": camera_issues,
        "low_confidence_frame_ratio": low_confidence_ratios,
        "metrics": metrics,
    }


def _attach_fv(
    repetition_results: list[dict[str, Any]],
    reps: list[dict[str, int]],
    fps: float,
    cfg: SquatAssessmentConfig,
) -> None:
    bottom_times = np.array([rep["bottom"] / fps for rep in reps], dtype=np.float32)
    periods = np.diff(bottom_times)
    avg_period = float(np.mean(periods)) if len(periods) else None
    delta = cfg.fv_delta_sec
    if avg_period is not None:
        delta = max(cfg.fv_delta_sec, avg_period * cfg.rhythm_tolerance_ratio)

    for idx, result in enumerate(repetition_results):
        rep = reps[idx]
        down_time = (rep["bottom"] - rep["start"]) / fps
        up_time = (rep["end"] - rep["bottom"]) / fps

        if idx < len(periods) and avg_period is not None:
            period = float(periods[idx])
            score = _bell_score(period, avg_period, delta, cfg.fv_score_exponent)
            if period < avg_period - delta:
                label = "too_fast"
            elif period > avg_period + delta:
                label = "too_slow"
            else:
                label = "normal"
        else:
            period = None
            score = None
            label = "not_available"

        result["fv"] = {
            "period_to_next_bottom_sec": _round_or_none(period),
            "down_time_sec": _round(down_time),
            "up_time_sec": _round(up_time),
            "rhythm_label": label,
            "score": _round_or_none(score),
        }


def _summarize(repetition_results: list[dict[str, Any]], fps: float) -> dict[str, Any]:
    po_scores = [rep["po"]["score"] for rep in repetition_results]
    po_scores_excluding_low_confidence = [
        rep["po"]["score_excluding_low_confidence_frames"]
        for rep in repetition_results
        if rep["po"]["score_excluding_low_confidence_frames"] is not None
    ]
    cf_scores = [rep["cf"]["score"] for rep in repetition_results]
    cf_scores_excluding_low_confidence = [
        rep["cf"]["score_excluding_low_confidence_frames"]
        for rep in repetition_results
        if rep["cf"]["score_excluding_low_confidence_frames"] is not None
    ]
    fv_scores = [rep["fv"]["score"] for rep in repetition_results if rep["fv"]["score"] is not None]
    periods = [
        rep["fv"]["period_to_next_bottom_sec"]
        for rep in repetition_results
        if rep["fv"]["period_to_next_bottom_sec"] is not None
    ]

    po_total = _mean_or_none(po_scores)
    po_total_excluding_low_confidence = _mean_or_none(po_scores_excluding_low_confidence)
    cf_total = _mean_or_none(cf_scores)
    cf_total_excluding_low_confidence = _mean_or_none(cf_scores_excluding_low_confidence)
    fv_total = _mean_or_none(fv_scores)
    available_totals = [value for value in [po_total, cf_total, fv_total] if value is not None]
    available_totals_excluding_low_confidence = [
        value
        for value in [po_total_excluding_low_confidence, cf_total_excluding_low_confidence, fv_total]
        if value is not None
    ]

    depth_counts: dict[str, int] = {}
    depth_issue_reps: dict[str, list[int]] = {
        "below_target_depth": [],
        "exceeded_target_depth": [],
    }
    cf_violations: dict[str, int] = {}
    cf_violation_reps: dict[str, list[int]] = {}
    rhythm_counts: dict[str, int] = {}
    rhythm_issue_reps: dict[str, list[int]] = {
        "too_fast": [],
        "too_slow": [],
    }
    camera_issue_reps: list[int] = []
    problem_rep_indices: set[int] = set()
    for rep in repetition_results:
        rep_index = rep["index"]
        depth_class = rep["po"]["classification"]
        depth_counts[depth_class] = depth_counts.get(depth_class, 0) + 1
        if depth_class == "too_shallow":
            depth_issue_reps["below_target_depth"].append(rep_index)
            problem_rep_indices.add(rep_index)
        elif depth_class == "too_deep":
            depth_issue_reps["exceeded_target_depth"].append(rep_index)
            problem_rep_indices.add(rep_index)

        rhythm = rep["fv"]["rhythm_label"]
        rhythm_counts[rhythm] = rhythm_counts.get(rhythm, 0) + 1
        if rhythm in rhythm_issue_reps:
            rhythm_issue_reps[rhythm].append(rep_index)
            problem_rep_indices.add(rep_index)

        for violation in rep["cf"]["violations"]:
            key = violation.split(" for ")[0]
            cf_violations[key] = cf_violations.get(key, 0) + 1
            cf_violation_reps.setdefault(key, []).append(rep_index)
            problem_rep_indices.add(rep_index)
        if rep["po"].get("camera_issues") or rep["cf"].get("camera_issues"):
            camera_issue_reps.append(rep_index)
            problem_rep_indices.add(rep_index)

    return {
        "repetition_count": len(repetition_results),
        "po_total": _round_or_none(po_total),
        "po_total_including_low_confidence_frames": _round_or_none(po_total),
        "po_total_excluding_low_confidence_frames": _round_or_none(po_total_excluding_low_confidence),
        "cf_total": _round_or_none(cf_total),
        "cf_total_including_low_confidence_frames": _round_or_none(cf_total),
        "cf_total_excluding_low_confidence_frames": _round_or_none(cf_total_excluding_low_confidence),
        "fv_total": _round_or_none(fv_total),
        "total_score": _round_or_none(_mean_or_none(available_totals)),
        "total_score_excluding_low_confidence_pose": _round_or_none(
            _mean_or_none(available_totals_excluding_low_confidence)
        ),
        "depth_counts": depth_counts,
        "cf_violation_counts": cf_violations,
        "camera_issue_repetitions": camera_issue_reps,
        "rhythm_counts": rhythm_counts,
        "problem_repetitions": {
            "all": sorted(problem_rep_indices),
            "below_target_depth": depth_issue_reps["below_target_depth"],
            "exceeded_target_depth": depth_issue_reps["exceeded_target_depth"],
            "cf_violations": cf_violation_reps,
            "camera_issues": camera_issue_reps,
            "rhythm": rhythm_issue_reps,
        },
        "average_period_sec": _round_or_none(_mean_or_none(periods)),
        "period_cv": _round_or_none(_coefficient_of_variation(periods)),
        "notes": _summary_notes(repetition_results, periods),
    }


def _summary_notes(
    repetition_results: list[dict[str, Any]],
    periods: list[float],
) -> list[str]:
    notes = []
    if not repetition_results:
        return ["No complete squat repetitions were detected."]

    shallow_reps = [
        rep["index"]
        for rep in repetition_results
        if rep["po"]["classification"] == "too_shallow"
    ]
    deep_reps = [
        rep["index"]
        for rep in repetition_results
        if rep["po"]["classification"] == "too_deep"
    ]
    if shallow_reps:
        notes.append(f"{_format_rep_indices(shallow_reps)}: below target depth.")
    if deep_reps:
        notes.append(f"{_format_rep_indices(deep_reps)}: exceeded target depth.")

    for rep in repetition_results:
        for camera_issue in rep["po"].get("camera_issues", []):
            notes.append(f"Rep {rep['index']}: {camera_issue}.")
        for violation in rep["cf"]["violations"]:
            notes.append(f"Rep {rep['index']}: {violation}.")
        for camera_issue in rep["cf"].get("camera_issues", []):
            notes.append(f"Rep {rep['index']}: {camera_issue}.")
        rhythm = rep["fv"].get("rhythm_label")
        if rhythm == "too_fast":
            notes.append(f"Rep {rep['index']}: rhythm variability is high (too fast).")
        elif rhythm == "too_slow":
            notes.append(f"Rep {rep['index']}: rhythm variability is high (too slow).")

    cv = _coefficient_of_variation(periods)
    if cv is not None and cv > 0.20:
        notes.append("Overall rhythm variability is high.")
    return notes


def _format_rep_indices(indices: list[int]) -> str:
    label = "Rep" if len(indices) == 1 else "Reps"
    return f"{label} {', '.join(str(index) for index in indices)}"


def _side_joint_indices(side: str) -> tuple[int, int, int]:
    side = str(side).strip().lower()
    if side not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")
    if side == "right":
        return COCO["right_shoulder"], COCO["right_elbow"], COCO["right_wrist"]
    return COCO["left_shoulder"], COCO["left_elbow"], COCO["left_wrist"]


def _upper_limit_score(values: np.ndarray, limit: float, penalty_per_unit: float) -> np.ndarray:
    excess = np.maximum(np.asarray(values, dtype=np.float32) - float(limit), 0.0)
    return np.maximum(0.0, 100.0 - excess * float(penalty_per_unit))


def _lower_limit_score(values: np.ndarray, limit: float, penalty_per_unit: float) -> np.ndarray:
    shortfall = np.maximum(float(limit) - np.asarray(values, dtype=np.float32), 0.0)
    return np.maximum(0.0, 100.0 - shortfall * float(penalty_per_unit))


def _nanmean_score(values: np.ndarray, valid_mask: np.ndarray | None = None) -> float | None:
    arr = np.asarray(values, dtype=np.float32)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        arr = arr[mask]
    if arr.size == 0 or not np.isfinite(arr).any():
        return None
    return float(np.nanmean(arr))


def _mean_available(values: Any) -> float | None:
    available = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not available:
        return None
    return float(np.mean(available))


def _component_confidence_mask(
    scores: np.ndarray | None,
    joint_indices: list[int],
    keypoint_conf: float,
) -> np.ndarray:
    if scores is None:
        return np.ones(0, dtype=bool)
    if scores.size == 0:
        return np.zeros(0, dtype=bool)
    return np.all(scores[:, joint_indices] >= keypoint_conf, axis=1)


def _camera_issue_notes(
    low_confidence_masks: dict[str, np.ndarray],
    fps: float,
    cfg: SquatAssessmentConfig,
) -> list[str]:
    issues = []
    for label, frames in low_confidence_masks.items():
        if _is_sustained_violation(frames, fps, cfg):
            duration = _longest_true_run(frames) / max(float(fps), 1e-6)
            ratio = float(np.mean(frames)) if len(frames) else 0.0
            issues.append(
                f"possible camera/occlusion issue: low confidence {label} "
                f"for {_round(duration)} sec ({_round(ratio * 100)}% of rep)"
            )
    return issues


def _is_sustained_violation(
    frames: np.ndarray,
    fps: float,
    cfg: SquatAssessmentConfig,
) -> bool:
    if len(frames) == 0:
        return False
    duration = _longest_true_run(frames) / max(float(fps), 1e-6)
    ratio = float(np.mean(frames))
    return (
        duration >= cfg.cf_min_violation_duration_sec
        or ratio >= cfg.cf_min_violation_rep_ratio
    )


def _distance_series(points: np.ndarray, a: int, b: int) -> np.ndarray:
    return np.linalg.norm(points[:, a] - points[:, b], axis=1)


def _trunk_angle_series(points: np.ndarray) -> np.ndarray:
    shoulder_center = (points[:, COCO["left_shoulder"]] + points[:, COCO["right_shoulder"]]) / 2.0
    hip_center = (points[:, COCO["left_hip"]] + points[:, COCO["right_hip"]]) / 2.0
    trunk = shoulder_center - hip_center
    vertical = np.zeros_like(trunk)
    vertical[:, 1] = -1.0
    denom = np.linalg.norm(trunk, axis=1) * np.linalg.norm(vertical, axis=1)
    denom = np.where(denom <= 1e-6, np.nan, denom)
    cosine = np.sum(trunk * vertical, axis=1) / denom
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _signed_trunk_angle_series(points: np.ndarray) -> np.ndarray:
    shoulder_center = (points[:, COCO["left_shoulder"]] + points[:, COCO["right_shoulder"]]) / 2.0
    hip_center = (points[:, COCO["left_hip"]] + points[:, COCO["right_hip"]]) / 2.0
    trunk = shoulder_center - hip_center
    return np.degrees(np.arctan2(trunk[:, 0], -trunk[:, 1]))


def _bell_score(value: float, obj: float, delta: float, exponent: float) -> float:
    delta = max(float(delta), 1e-6)
    return float(100.0 / (1.0 + abs((value - obj) / delta) ** (2.0 * exponent)))


def _po_depth_score(depth: float, cfg: SquatAssessmentConfig) -> float:
    if cfg.min_depth_deg <= depth <= cfg.max_target_depth_deg:
        return 100.0
    if depth < cfg.min_depth_deg:
        penalty = (cfg.min_depth_deg - depth) * cfg.po_shallow_penalty_per_deg
    else:
        penalty = (depth - cfg.max_target_depth_deg) * cfg.po_deep_penalty_per_deg
    return max(0.0, 100.0 - penalty)


def _po_depth_classification(depth: float, cfg: SquatAssessmentConfig) -> tuple[str, str]:
    if depth < cfg.min_depth_deg:
        return "too_shallow", "depth below target"
    if depth <= cfg.max_target_depth_deg:
        return "target", "depth matches target"
    return "too_deep", "depth exceeds target"


def _bottom_window_slice(
    bottom_frame: int,
    frame_count: int,
    fps: float,
    cfg: SquatAssessmentConfig,
) -> slice:
    radius = max(1, int(round(cfg.po_bottom_window_sec * fps)))
    start = max(0, int(bottom_frame) - radius)
    end = min(frame_count, int(bottom_frame) + radius + 1)
    return slice(start, end)


def _longest_true_run(values: np.ndarray) -> int:
    longest = 0
    current = 0
    for value in values:
        if bool(value):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _safe_nanmedian(values: np.ndarray | list[float]) -> float:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0 or not np.isfinite(arr).any():
        return 0.0
    return float(np.nanmedian(arr))


def _nanmedian_or_none(
    values: np.ndarray | list[float],
    valid_mask: np.ndarray | None = None,
) -> float | None:
    arr = np.asarray(values, dtype=np.float32)
    if valid_mask is not None:
        arr = arr[np.asarray(valid_mask, dtype=bool)]
    if arr.size == 0 or not np.isfinite(arr).any():
        return None
    return float(np.nanmedian(arr))


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / max(denominator, 1.0))


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float32)
    if not np.isfinite(arr).any():
        return None
    return float(np.nanmean(arr))


def _coefficient_of_variation(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=np.float32)
    mean = float(np.nanmean(arr))
    if abs(mean) <= 1e-6:
        return None
    return float(np.nanstd(arr) / mean)


def _round(value: float, digits: int = 3) -> float:
    if value is None or not np.isfinite(value):
        return 0.0
    return round(float(value), digits)


def _round_or_none(value: float | None, digits: int = 3) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def _empty_result(fps: float, reason: str, frame_count: int = 0) -> dict[str, Any]:
    return {
        "metadata": {
            "fps": _round(fps),
            "frame_count": int(frame_count),
            "keypoint_layout": "coco17",
            "method": "2D proxy PO/CF/FV based on spec.docx",
            "warning": reason,
        },
        "repetitions": [],
        "summary": {
            "repetition_count": 0,
            "po_total": None,
            "cf_total": None,
            "fv_total": None,
            "total_score": None,
            "depth_counts": {},
            "cf_violation_counts": {},
            "rhythm_counts": {},
            "average_period_sec": None,
            "period_cv": None,
            "notes": [reason],
        },
    }


def _load_annotation(path: str | Path, video_name: str | None) -> dict[str, Any]:
    with Path(path).open("rb") as f:
        data = pickle.load(f)

    if isinstance(data, dict) and "annotations" in data:
        annotations = data["annotations"]
        if not annotations:
            raise ValueError("PKL contains no annotations.")
        if video_name is None:
            return annotations[0]
        for anno in annotations:
            path_name = str(anno.get("path_name", ""))
            frame_dir = str(anno.get("frame_dir", ""))
            if video_name in {frame_dir, Path(path_name).stem, path_name}:
                return anno
        raise ValueError(f"Video not found in PKL: {video_name}")

    if isinstance(data, dict) and "keypoint" in data:
        return data
    raise ValueError("Unsupported PKL format. Expected an annotation or annotations dict.")


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze squat PO/CF/FV metrics from a video or skeleton PKL annotation."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Video path such as squat.mp4, or a skeleton PKL such as skeleton_data.pkl.",
    )
    parser.add_argument(
        "--corrected-pose",
        action="store_true",
        help="Also output the user-coordinate-based corrected COCO-17 stick figure.",
    )
    parser.add_argument("--video-name", default=None)
    parser.add_argument("--pose-model", default="yolo26x-pose.pt")
    parser.add_argument("--device", default=None, help="cpu, cuda, or leave empty for auto.")
    parser.add_argument("--pose-conf", type=float, default=0.35)
    parser.add_argument("--keypoint-conf", type=float, default=0.30)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--indent", type=int, default=2)
    args = parser.parse_args()

    if args.input is None:
        parser.error(
            "Provide a video or PKL path. For the website, run backend/server.py; "
            "this script does not need skeleton_data.pkl to generate the corrected pose."
        )

    input_path = Path(args.input)
    if not input_path.exists():
        parser.error(f"Input file not found: {input_path}")
    if input_path.suffix.lower() in {".pkl", ".pickle"}:
        annotation = _load_annotation(input_path, args.video_name)
        cfg = SquatAssessmentConfig(
            keypoint_conf=args.keypoint_conf,
        )
        result = analyze_squat(
            annotation["keypoint"],
            annotation.get("keypoint_score"),
            fps=args.fps,
            config=cfg,
        )
        if args.corrected_pose:
            result["corrected_pose"] = correct_squat_pose_from_user(
                annotation["keypoint"],
                annotation.get("keypoint_score"),
                assessment=result,
                config=cfg,
            )
    else:
        result = analyze_video(
            input_path,
            pose_model_path=args.pose_model,
            device=args.device,
            pose_conf=args.pose_conf,
            keypoint_conf=args.keypoint_conf,
            include_corrected_pose=args.corrected_pose,
        )

    print(json.dumps(result, ensure_ascii=False, indent=args.indent))


if __name__ == "__main__":
    _main()
