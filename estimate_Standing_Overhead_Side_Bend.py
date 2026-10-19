"""KIMORE Exercise 2 -- standing overhead side-bend assessment.

The module accepts COCO-17 keypoints, detects individual left/right bends and
keeps a separate Pass/Warning/Fail result for every item in the supplied
specification.  Thresholds in :class:`SideBendAssessmentConfig` are pragmatic
2-D defaults, not thresholds published by KIMORE.  They are intentionally kept
in one dataclass so they can be calibrated from local expert-labelled data.

A frontal RGB view is expected.  Frontal-plane rotation is estimated from
apparent shoulder/hip width changes; forward/backward trunk motion and true
transverse-plane hip motion are not observable from one 2-D view.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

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

HEAD_CENTER_JOINTS = (
    COCO["left_eye"],
    COCO["right_eye"],
    COCO["left_ear"],
    COCO["right_ear"],
)

SPEC_NAMES = {
    "SPEC-01": "Lateral Trunk Bend",
    "SPEC-03": "Arms Overhead",
    "SPEC-04": "Elbow Extension",
    "SPEC-05": "Frontal Plane Alignment",
    "SPEC-06": "Pelvis / Hip Stability",
    "SPEC-07": "Knee Stability",
    "SPEC-08": "Shoulder Alignment",
    "SPEC-09": "Head Posture",
    "SPEC-10": "Movement Quality",
}

KIMORE_FEATURES = {
    "SPEC-01": ["βL", "βR"],
    "SPEC-03": ["hL", "hR"],
    "SPEC-04": ["γL", "γR"],
    "SPEC-05": [],
    "SPEC-06": ["ψL", "ψR", "dhip", "Hip transverse-plane coordinates"],
    "SPEC-07": ["φL", "φR"],
    "SPEC-08": ["ds"],
    "SPEC-09": [],
    "SPEC-10": [],
}

STATUS_RANK = {"Pass": 0, "Warning": 1, "Fail": 2}


@dataclass(frozen=True)
class SideBendAssessmentConfig:
    """Calibratable 2-D proxy thresholds for Exercise 2.

    ``pass`` thresholds are stricter than ``warning`` thresholds.  Values are
    engineering defaults and should be replaced after validation against the
    KIMORE distribution or clinician annotations.
    """

    keypoint_conf: float = 0.30
    min_valid_frame_ratio: float = 0.50
    smooth_window_sec: float = 0.15
    neutral_sample_ratio: float = 0.10
    neutral_zone_deg: float = 15.0
    min_bend_deg: float = 20.0
    target_bend_deg: float = 30.0
    min_rep_duration_sec: float = 0.50
    max_rep_duration_sec: float = 8.0
    min_peak_gap_sec: float = 0.35

    wrist_ear_clearance_norm: float = 0.05
    elbow_extension_pass_deg: float = 165.0
    elbow_extension_warning_deg: float = 160.0

    width_change_pass_ratio: float = 0.3
    width_change_warning_ratio: float = 0.5
    pelvis_shift_pass_norm: float = 0.15
    pelvis_shift_warning_norm: float = 0.30
    hip_tilt_pass_deg: float = 17.0
    hip_tilt_warning_deg: float = 27.0
    knee_flexion_change_pass_deg: float = 18.0
    knee_flexion_change_warning_deg: float = 28.0
    shoulder_perpendicular_pass_deg: float = 30.0
    shoulder_perpendicular_warning_deg: float = 45.0
    head_trunk_pass_deg: float = 20.0
    head_trunk_warning_deg: float = 30.0

    return_to_neutral_pass_deg: float = 15.0
    return_to_neutral_warning_deg: float = 25.0
    path_efficiency_pass: float = 2
    path_efficiency_warning: float = 4


def analyze_side_bend(
    keypoints: np.ndarray,
    keypoint_scores: np.ndarray | None = None,
    fps: float = 30.0,
    config: SideBendAssessmentConfig | None = None,
) -> dict[str, Any]:
    """Assess KIMORE Exercise 2 from a frontal-view COCO-17 sequence.

    Accepted keypoint shapes are ``(T,17,2/3)`` and ``(M,T,17,2/3)``.  The
    first person is used for a multi-person array.  The result is JSON-safe and
    contains per-repetition evidence plus aggregate results for the enabled specs.
    """

    cfg = config or SideBendAssessmentConfig()
    fps = float(fps) if fps and fps > 0 else 30.0
    points, scores = _coerce_keypoints(keypoints, keypoint_scores)
    if len(points) == 0:
        return _empty_result(fps, "No frames were provided.")

    if scores is None:
        scores = np.ones((len(points), 17), dtype=np.float32)
    raw_scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    masked = points.copy()
    masked[raw_scores < cfg.keypoint_conf] = np.nan
    filled = _interpolate_missing(masked)

    trunk_required = [COCO[name] for name in (
        "left_shoulder", "right_shoulder", "left_hip", "right_hip"
    )]
    trunk_reliable = np.all(raw_scores[:, trunk_required] >= cfg.keypoint_conf, axis=1)
    if not np.any(trunk_reliable):
        return _empty_result(
            fps,
            "No reliable shoulder and hip keypoints were detected.",
            frame_count=len(points),
        )

    trunk_angle = _signed_trunk_angle(filled)
    neutral_indices = _neutral_indices(trunk_angle, trunk_reliable, cfg)
    neutral_angle = _nanmedian(trunk_angle[neutral_indices])
    relative_bend = _wrap_degrees(trunk_angle - neutral_angle)
    relative_bend = _smooth_series(relative_bend, _window_frames(cfg.smooth_window_sec, fps))
    reps = _segment_repetitions(relative_bend, fps, cfg)
    baselines = _standing_baselines(filled, raw_scores, neutral_indices, cfg)

    repetition_results: list[dict[str, Any]] = []
    for index, rep in enumerate(reps, start=1):
        repetition_results.append(
            _evaluate_repetition(
                index, rep, filled, raw_scores, relative_bend, baselines, fps, cfg
            )
        )

    specs = _aggregate_specs(repetition_results)
    summary = _summarize(repetition_results, specs)
    return {
        "metadata": {
            "exercise": "KIMORE Exercise 2 — Lateral Tilt of the Trunk with the Arms in Extension",
            "fps": _round(fps),
            "frame_count": int(len(points)),
            "keypoint_layout": "coco17",
            "view": "frontal",
            "method": "calibratable 2D proxy assessment",
            "threshold_source": (
                "Engineering defaults; KIMORE does not publish fixed clinical cut-offs "
                "for these specification items."
            ),
            "limitations": [
                "Forward/backward bending is not directly observable in a single frontal 2D view.",
                "Shoulder and hip width changes are only proxies for transverse-plane rotation.",
                "Scores are posture-quality feedback, not a validated clinical diagnosis.",
            ],
            "neutral_trunk_angle_deg": _round(neutral_angle),
            "low_confidence_policy": {
                "threshold": _round(cfg.keypoint_conf),
                "minimum_valid_frame_ratio": _round(cfg.min_valid_frame_ratio),
                "policy": "interpolate for trajectories, but mark insufficient evidence as Warning",
            },
        },
        "repetitions": repetition_results,
        "specs": specs,
        "summary": summary,
    }


def correct_side_bend_pose_from_user(
    keypoints: np.ndarray,
    keypoint_scores: np.ndarray | None = None,
    assessment: dict[str, Any] | None = None,
    config: SideBendAssessmentConfig | None = None,
) -> dict[str, Any]:
    """Create a filtered, user-coordinate-based corrected side-bend pose.

    Failing, evaluable assessment items receive their normal correction;
    evaluable Warning items receive five percent of the corresponding spatial
    correction. Low-confidence warnings retain the user's coordinates. The
    correction keeps the user's timing, body scale, and unflagged joints.
    Duration cannot be repaired by moving keypoints and remains reported in
    ``remaining_violations`` when applicable.
    """

    cfg = config or SideBendAssessmentConfig()
    source, scores = _coerce_keypoints(keypoints, keypoint_scores)
    if not len(source):
        raise ValueError("No user frames were provided")
    if scores is None:
        scores = np.ones((len(source), 17), dtype=np.float32)
    scores = np.nan_to_num(scores.copy(), nan=0.0, posinf=0.0, neginf=0.0)
    fps = float(assessment.get("metadata", {}).get("fps", 30.0)) if assessment else 30.0
    fps = fps if fps > 0 else 30.0
    if assessment is None:
        assessment = analyze_side_bend(source, scores, fps=fps, config=cfg)

    masked = source.copy()
    masked[scores < cfg.keypoint_conf] = np.nan
    filled = _interpolate_missing(masked)
    trunk_required = [5, 6, 11, 12]
    trunk_reliable = np.all(scores[:, trunk_required] >= cfg.keypoint_conf, axis=1)
    if not np.any(trunk_reliable) or not assessment.get("repetitions"):
        return {
            "keypoints": source.astype(np.float64).tolist(),
            "confidence": np.round(scores, 3).tolist(),
            "corrections_applied": [],
            "remaining_violations": _non_passing_spec_labels(assessment),
            "max_step_px": 0.0,
            "limiter_projection_passes": 0,
            "method": "selective_one_euro_side_bend_pose_correction",
        }

    trunk_angle = _signed_trunk_angle(filled)
    neutral_indices = _neutral_indices(trunk_angle, trunk_reliable, cfg)
    neutral_angle = _nanmedian(trunk_angle[neutral_indices])
    reference = np.empty((17, 2), dtype=np.float32)
    for joint in range(17):
        for coordinate in range(2):
            reference[joint, coordinate] = _nanmedian(
                filled[neutral_indices, joint, coordinate]
            )
    baselines = _standing_baselines(filled, scores, neutral_indices, cfg)
    torso_length = max(float(baselines["torso_length"]), 10.0)
    reference_ankle_center = (reference[15] + reference[16]) / 2.0
    candidate = source.copy()
    applied: set[str] = set()
    arm_height_corrected = np.zeros((len(source), 2), dtype=bool)
    elbow_corrected = np.zeros((len(source), 2), dtype=bool)
    side_column = {"left": 0, "right": 1}

    safe_bend_deg = cfg.target_bend_deg + 2.0
    safe_wrist_ear_clearance = cfg.wrist_ear_clearance_norm
    warning_correction_ratio = 0.05
    elbow_correction_ratio = 0.10
    def rotate(points: np.ndarray, angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        matrix = np.array([[c, -s], [s, c]], dtype=np.float32)
        return points @ matrix.T

    def ease(value: float) -> float:
        value = float(np.clip(value, 0.0, 1.0))
        return value * value * (3.0 - 2.0 * value)

    def correction_strength(rep: dict[str, Any], spec_id: str) -> float:
        result = rep.get("specs", {}).get(spec_id, {})
        if not result.get("evaluable", False):
            return 0.0
        if result.get("status") == "Fail":
            return 1.0
        if result.get("status") == "Warning":
            return warning_correction_ratio
        return 0.0

    def valid(frame: int, joints: Iterable[int]) -> bool:
        indices = list(joints)
        return bool(indices and np.all(scores[frame, indices] >= cfg.keypoint_conf))

    def arm_height_fails(frame: int, side: str) -> bool:
        ear = COCO[f"{side}_ear"]
        wrist = COCO[f"{side}_wrist"]
        return bool(
            valid(frame, [ear, wrist])
            and source[frame, wrist, 1] > source[frame, ear, 1]
        )

    def elbow_frame_correction_ratio(frame: int, side: str) -> float:
        shoulder, elbow, wrist = (
            COCO[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "wrist")
        )
        if not valid(frame, [shoulder, elbow, wrist]):
            return 0.0
        angle = float(_joint_angle(
            source[frame:frame + 1, shoulder],
            source[frame:frame + 1, elbow],
            source[frame:frame + 1, wrist],
        )[0])
        if not np.isfinite(angle) or angle >= cfg.elbow_extension_pass_deg:
            return 0.0
        if angle < cfg.elbow_extension_warning_deg:
            return elbow_correction_ratio
        return warning_correction_ratio

    def raise_arm_preserving_elbow(
        frame: int, side: str, strength: float
    ) -> bool:
        """Rotate a whole arm around its shoulder without changing elbow flexion."""

        shoulder, elbow, wrist = (
            COCO[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "wrist")
        )
        ear = COCO[f"{side}_ear"]
        if not valid(frame, [ear, shoulder, elbow, wrist]):
            return False
        upper = candidate[frame, elbow] - candidate[frame, shoulder]
        whole = candidate[frame, wrist] - candidate[frame, shoulder]
        radius = float(np.linalg.norm(whole))
        if radius <= 1e-6:
            return False
        target_y = candidate[frame, ear, 1] - safe_wrist_ear_clearance * torso_length
        target_dy = float(np.clip(
            target_y - candidate[frame, shoulder, 1], -0.98 * radius, 0.98 * radius
        ))
        current_dx = float(whole[0])
        inward_sign = -1.0 if side == "left" else 1.0
        x_sign = np.sign(current_dx) if abs(current_dx) > 1e-6 else inward_sign
        target_dx = x_sign * np.sqrt(max(radius * radius - target_dy * target_dy, 0.0))
        delta = np.arctan2(target_dy, target_dx) - np.arctan2(whole[1], whole[0])
        delta = float((delta + np.pi) % (2.0 * np.pi) - np.pi)
        delta *= float(np.clip(strength, 0.0, 1.0))
        candidate[frame, elbow] = candidate[frame, shoulder] + rotate(upper[None, :], delta)[0]
        candidate[frame, wrist] = candidate[frame, shoulder] + rotate(whole[None, :], delta)[0]
        return abs(delta) > 1e-6

    def increase_elbow_angle(frame: int, side: str, ratio: float) -> bool:
        """Increase the current elbow angle by the requested relative ratio."""

        shoulder, elbow, wrist = (
            COCO[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "wrist")
        )
        if not valid(frame, [shoulder, elbow, wrist]):
            return False
        first = candidate[frame, shoulder] - candidate[frame, elbow]
        lower = candidate[frame, wrist] - candidate[frame, elbow]
        turn = float(np.arctan2(
            first[0] * lower[1] - first[1] * lower[0], np.dot(first, lower)
        ))
        current_deg = abs(float(np.degrees(turn)))
        if current_deg >= cfg.elbow_extension_pass_deg or current_deg <= 1e-6:
            return False
        direction = np.sign(turn) if abs(turn) > 1e-6 else (1.0 if side == "left" else -1.0)
        corrected_deg = min(179.0, current_deg * (1.0 + ratio))
        desired = direction * np.deg2rad(corrected_deg)
        candidate[frame, wrist] = candidate[frame, elbow] + rotate(
            lower[None, :], desired - turn
        )[0]
        return corrected_deg > current_deg + 1e-6

    for rep in assessment.get("repetitions", []):
        start = max(0, int(rep["start_frame"]))
        peak = int(np.clip(rep["peak_frame"], start, len(source) - 1))
        end = min(len(source) - 1, int(rep["end_frame"]))
        peak_signed = float(_wrap_degrees(trunk_angle[peak] - neutral_angle))
        bend_strength = correction_strength(rep, "SPEC-01")
        pelvis_strength = correction_strength(rep, "SPEC-06")
        knee_strength = correction_strength(rep, "SPEC-07")
        plane_strength = correction_strength(rep, "SPEC-05")
        shoulder_strength = correction_strength(rep, "SPEC-08")
        head_strength = correction_strength(rep, "SPEC-09")
        arm_strength = correction_strength(rep, "SPEC-03")
        elbow_strength = correction_strength(rep, "SPEC-04")
        peak_window = _peak_window_slice(start, peak, end)

        for frame in range(start, end + 1):
            weight = (
                ease((frame - start) / max(1, peak - start))
                if frame <= peak
                else ease((end - frame) / max(1, end - peak))
            )
            if weight <= 0.0:
                continue

            # Restore the neutral lower-body relationship while anchoring it
            # to the user's current ankle centre.
            if (pelvis_strength or knee_strength) and valid(
                frame, [11, 12, 13, 14, 15, 16]
            ):
                ankle_center = (filled[frame, 15] + filled[frame, 16]) / 2.0
                old_hip_center = (candidate[frame, 11] + candidate[frame, 12]) / 2.0
                if knee_strength:
                    for joint in (13, 14):
                        target = ankle_center + (reference[joint] - reference_ankle_center)
                        candidate[frame, joint] += (
                            weight * knee_strength * (target - candidate[frame, joint])
                        )
                    applied.add("knees")
                hip_strength = max(pelvis_strength, knee_strength)
                for joint in (11, 12):
                    target = ankle_center + (reference[joint] - reference_ankle_center)
                    candidate[frame, joint] += (
                        weight * hip_strength * (target - candidate[frame, joint])
                    )
                new_hip_center = (candidate[frame, 11] + candidate[frame, 12]) / 2.0
                upper_shift = new_hip_center - old_hip_center
                for joint in range(11):
                    if scores[frame, joint] >= cfg.keypoint_conf:
                        candidate[frame, joint] += upper_shift
                if pelvis_strength:
                    applied.add("pelvis")

            # Bring a failing shallow repetition to a safe peak while retaining
            # the original start/peak/end timing.
            if bend_strength and valid(frame, trunk_required) and abs(peak_signed) > 1e-6:
                target_peak = np.sign(peak_signed) * safe_bend_deg
                delta = np.deg2rad(
                    (target_peak - peak_signed) * weight * bend_strength
                )
                pivot = (candidate[frame, 11] + candidate[frame, 12]) / 2.0
                joints = [joint for joint in range(11) if scores[frame, joint] >= cfg.keypoint_conf]
                candidate[frame, joints] = pivot + rotate(candidate[frame, joints] - pivot, delta)
                applied.add("bend_range")

            # Remove apparent frontal-plane rotation and make the shoulder line
            # perpendicular to the trunk. Each arm follows its shoulder.
            if (plane_strength or shoulder_strength) and valid(frame, trunk_required):
                hip_center = (candidate[frame, 11] + candidate[frame, 12]) / 2.0
                shoulder_center = (candidate[frame, 5] + candidate[frame, 6]) / 2.0
                trunk = shoulder_center - hip_center
                trunk_norm = float(np.linalg.norm(trunk))
                current_line = candidate[frame, 6] - candidate[frame, 5]
                if trunk_norm > 1e-6:
                    perpendicular = np.array([-trunk[1], trunk[0]], dtype=np.float32) / trunk_norm
                    if np.dot(perpendicular, current_line) < 0:
                        perpendicular *= -1.0
                    current_width = max(float(np.linalg.norm(current_line)), 1.0)
                    target_line = current_line.copy()
                    if plane_strength:
                        width_target = (
                            current_line / current_width * baselines["shoulder_width"]
                        )
                        target_line += (
                            weight * plane_strength * (width_target - current_line)
                        )
                    if shoulder_strength:
                        oriented_target = perpendicular * max(
                            float(np.linalg.norm(target_line)), 1.0
                        )
                        target_line += (
                            weight
                            * shoulder_strength
                            * (oriented_target - target_line)
                        )
                    targets = (shoulder_center - target_line / 2.0, shoulder_center + target_line / 2.0)
                    for side, shoulder, target in (("left", 5, targets[0]), ("right", 6, targets[1])):
                        shift = target - candidate[frame, shoulder]
                        candidate[frame, shoulder] += shift
                        for joint_name in ("elbow", "wrist"):
                            joint = COCO[f"{side}_{joint_name}"]
                            if scores[frame, joint] >= cfg.keypoint_conf:
                                candidate[frame, joint] += shift
                    if plane_strength:
                        applied.add("frontal_alignment")
                    if shoulder_strength:
                        applied.add("shoulders")

            if head_strength and valid(
                frame, [*HEAD_CENTER_JOINTS, 5, 6, 11, 12]
            ):
                shoulder_center = (candidate[frame, 5] + candidate[frame, 6]) / 2.0
                hip_center = (candidate[frame, 11] + candidate[frame, 12]) / 2.0
                upward = shoulder_center - hip_center
                length = float(np.linalg.norm(upward))
                head_center = np.mean(
                    candidate[frame, list(HEAD_CENTER_JOINTS)], axis=0
                )
                neck_length = float(np.linalg.norm(head_center - shoulder_center))
                if length > 1e-6 and neck_length > 1e-6:
                    target_head_center = shoulder_center + upward / length * neck_length
                    shift = (
                        weight * head_strength * (target_head_center - head_center)
                    )
                    for joint in range(5):
                        if scores[frame, joint] >= cfg.keypoint_conf:
                            candidate[frame, joint] += shift
                    applied.add("head")

            # Keep arm corrections local to the failing repetition and to the
            # individual violating frames in its evaluated peak window.
            if peak_window.start <= frame < peak_window.stop:
                if arm_strength:
                    for side in ("left", "right"):
                        if arm_height_fails(frame, side):
                            if raise_arm_preserving_elbow(
                                frame, side, arm_strength
                            ):
                                applied.add("arms_overhead")
                                arm_height_corrected[frame, side_column[side]] = True
                if elbow_strength:
                    for side in ("left", "right"):
                        ratio = elbow_frame_correction_ratio(frame, side)
                        if ratio and increase_elbow_angle(frame, side, ratio):
                            applied.add("elbows")
                            elbow_corrected[frame, side_column[side]] = True

    offsets = candidate - source
    dt = 1.0 / max(fps, 1.0)
    previous_input = np.zeros((17, 2), dtype=np.float32)
    previous_derivative = np.zeros((17, 2), dtype=np.float32)
    previous_filtered = np.zeros((17, 2), dtype=np.float32)
    limited = np.zeros_like(offsets)
    max_step = 0.05 * torso_length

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
            limited[frame] = np.where(
                allowed[frame, :, None], previous + step * scale[:, None], 0.0
            )
            previous = limited[frame]
        following = np.zeros((17, 2), dtype=np.float32)
        for frame in range(len(limited) - 1, -1, -1):
            step = limited[frame] - following
            length = np.linalg.norm(step, axis=1)
            scale = np.minimum(1.0, max_step / np.maximum(length, 1e-6))
            limited[frame] = np.where(
                allowed[frame, :, None], following + step * scale[:, None], 0.0
            )
            following = limited[frame]
        changes = np.diff(np.concatenate([np.zeros_like(limited[:1]), limited], axis=0), axis=0)
        if np.max(np.linalg.norm(changes, axis=2)) <= max_step + 1e-5:
            break

    corrected = source.astype(np.float64) + limited.astype(np.float64)

    # Cartesian filtering can give the elbow and wrist slightly different
    # interpolation factors. Convert height-only arm corrections back to a
    # shared, step-limited shoulder rotation so SPEC-03 cannot alter flexion.
    rigid_delta = np.zeros((len(corrected), 2), dtype=np.float64)
    for frame in range(len(corrected)):
        for side in ("left", "right"):
            column = side_column[side]
            if not arm_height_corrected[frame, column] or elbow_corrected[frame, column]:
                continue
            shoulder, elbow, wrist = (
                COCO[f"{side}_{joint}"]
                for joint in ("shoulder", "elbow", "wrist")
            )
            source_upper = source[frame, elbow] - source[frame, shoulder]
            filtered_upper = corrected[frame, elbow] - corrected[frame, shoulder]
            if min(np.linalg.norm(source_upper), np.linalg.norm(filtered_upper)) <= 1e-6:
                continue
            delta = np.arctan2(
                source_upper[0] * filtered_upper[1]
                - source_upper[1] * filtered_upper[0],
                np.dot(source_upper, filtered_upper),
            )
            rigid_delta[frame, column] = delta

    for side in ("left", "right"):
        column = side_column[side]
        shoulder, elbow, wrist = (
            COCO[f"{side}_{joint}"]
            for joint in ("shoulder", "elbow", "wrist")
        )
        rigid_mask = arm_height_corrected[:, column] & ~elbow_corrected[:, column]
        if not np.any(rigid_mask):
            continue
        arm_radius = np.maximum(
            np.linalg.norm(source[:, elbow] - source[:, shoulder], axis=1),
            np.linalg.norm(source[:, wrist] - source[:, shoulder], axis=1),
        )
        max_radius = max(float(np.nanmax(arm_radius[rigid_mask])), 1.0)
        max_angle_step = 2.0 * np.arcsin(min(1.0, max_step / (2.0 * max_radius)))
        for _ in range(2):
            previous = 0.0
            for frame in range(len(corrected)):
                if not rigid_mask[frame]:
                    previous = 0.0
                    continue
                difference = (
                    rigid_delta[frame, column] - previous + np.pi
                ) % (2.0 * np.pi) - np.pi
                rigid_delta[frame, column] = previous + np.clip(
                    difference, -max_angle_step, max_angle_step
                )
                previous = rigid_delta[frame, column]
            following = 0.0
            for frame in range(len(corrected) - 1, -1, -1):
                if not rigid_mask[frame]:
                    following = 0.0
                    continue
                difference = (
                    rigid_delta[frame, column] - following + np.pi
                ) % (2.0 * np.pi) - np.pi
                rigid_delta[frame, column] = following + np.clip(
                    difference, -max_angle_step, max_angle_step
                )
                following = rigid_delta[frame, column]

        for frame in np.flatnonzero(rigid_mask):
            delta = rigid_delta[frame, column]
            source_upper = source[frame, elbow] - source[frame, shoulder]
            source_whole = source[frame, wrist] - source[frame, shoulder]
            corrected[frame, elbow] = (
                corrected[frame, shoulder] + rotate(source_upper[None, :], delta)[0]
            )
            corrected[frame, wrist] = (
                corrected[frame, shoulder] + rotate(source_whole[None, :], delta)[0]
            )
    corrected_assessment = analyze_side_bend(
        corrected.astype(np.float32), scores, fps=fps, config=cfg
    )
    correction_joints = {
        "bend_range": list(range(11)),
        "frontal_alignment": [5, 6, 7, 8, 9, 10],
        "pelvis": [11, 12],
        "knees": [11, 12, 13, 14],
        "shoulders": [5, 6, 7, 8, 9, 10],
        "arms_overhead": [7, 8, 9, 10],
        "elbows": [9, 10],
        "head": [0, 1, 2, 3, 4],
    }
    applied = {
        label
        for label in applied
        if np.any(
            np.linalg.norm(limited[:, correction_joints[label]], axis=2) > 1e-6
        )
    }
    return {
        "keypoints": corrected.tolist(),
        "confidence": np.round(scores, 3).tolist(),
        "reference_targets": {
            "bend_deg": round(safe_bend_deg, 2),
            "wrist_above_ear_clearance_norm": round(safe_wrist_ear_clearance, 3),
            "warning_correction_ratio": warning_correction_ratio,
            "elbow_correction_ratio": elbow_correction_ratio,
        },
        "corrections_applied": sorted(applied),
        "remaining_violations": _non_passing_spec_labels(corrected_assessment),
        "max_step_px": round(max_step, 3),
        "limiter_projection_passes": projection_passes,
        "method": "selective_one_euro_side_bend_pose_correction",
    }


def _non_passing_spec_labels(assessment: dict[str, Any]) -> list[str]:
    """Return compact aggregate labels for specs that still do not pass."""

    return [
        f"{spec_id} {value.get('name', SPEC_NAMES.get(spec_id, spec_id))}: {value.get('status', 'Warning')}"
        for spec_id, value in assessment.get("specs", {}).items()
        if value.get("status") != "Pass"
    ]


def estimate_side_bend(
    keypoints: np.ndarray,
    keypoint_scores: np.ndarray | None = None,
    fps: float = 30.0,
    config: SideBendAssessmentConfig | None = None,
) -> dict[str, Any]:
    """Backward-friendly alias for :func:`analyze_side_bend`."""

    return analyze_side_bend(keypoints, keypoint_scores, fps, config)


def analyze_standing_overhead_side_bend(
    keypoints: np.ndarray,
    keypoint_scores: np.ndarray | None = None,
    fps: float = 30.0,
    config: SideBendAssessmentConfig | None = None,
) -> dict[str, Any]:
    """Descriptive alias for :func:`analyze_side_bend`."""

    return analyze_side_bend(keypoints, keypoint_scores, fps, config)


def estimate_standing_overhead_side_bend(
    keypoints: np.ndarray,
    keypoint_scores: np.ndarray | None = None,
    fps: float = 30.0,
    config: SideBendAssessmentConfig | None = None,
) -> dict[str, Any]:
    """Descriptive alias matching the exercise name."""

    return analyze_side_bend(keypoints, keypoint_scores, fps, config)


def analyze_video(
    video_path: str | Path,
    pose_model_path: str | Path = "yolo26x-pose.pt",
    device: str | None = None,
    pose_conf: float = 0.35,
    keypoint_conf: float = 0.30,
    config: SideBendAssessmentConfig | None = None,
    include_corrected_pose: bool = False,
) -> dict[str, Any]:
    """Extract COCO-17 poses with Ultralytics YOLO and assess the video."""

    keypoints, scores, fps, frame_count = extract_video_keypoints(
        video_path, pose_model_path, device, pose_conf, keypoint_conf
    )
    cfg = config or SideBendAssessmentConfig(keypoint_conf=keypoint_conf)
    result = analyze_side_bend(keypoints, scores, fps, cfg)
    result["metadata"].update(
        {
            "video_path": str(Path(video_path)),
            "pose_model_path": str(Path(pose_model_path)),
            "source_frame_count": int(frame_count),
        }
    )
    if include_corrected_pose:
        result["corrected_pose"] = correct_side_bend_pose_from_user(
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
    """Extract the person nearest the frame centre from every video frame."""

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Video analysis requires opencv-python and ultralytics."
        ) from exc

    video_path = Path(video_path)
    pose_model_path = Path(pose_model_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not pose_model_path.exists():
        module_dir = Path(__file__).resolve().parent
        candidates = [module_dir / pose_model_path, module_dir / "backend" / pose_model_path]
        pose_model_path = next((candidate for candidate in candidates if candidate.exists()), pose_model_path)
    if not pose_model_path.exists():
        raise FileNotFoundError(f"Pose model not found: {pose_model_path}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")

    device = device or _default_device()
    model = YOLO(str(pose_model_path))
    try:
        model.to(device)
    except Exception:
        pass

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    fps = fps if fps > 0 else 30.0
    keypoints_list: list[np.ndarray] = []
    score_list: list[np.ndarray] = []
    frame_count = 0
    try:
        while max_frames is None or frame_count < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame_count += 1
            results = model.predict(frame, conf=pose_conf, verbose=False, device=device)
            pose, confidence = _get_center_person(results, width, height, keypoint_conf)
            if pose is None:
                pose = np.zeros((17, 2), dtype=np.float32)
                confidence = np.zeros(17, dtype=np.float32)
            keypoints_list.append(pose.astype(np.float32))
            score_list.append(confidence.astype(np.float32))
    finally:
        cap.release()

    if not keypoints_list:
        raise RuntimeError(f"No frames were read from video: {video_path}")
    return (
        np.asarray(keypoints_list, dtype=np.float32),
        np.asarray(score_list, dtype=np.float32),
        fps,
        frame_count,
    )


def _peak_window_slice(start: int, peak: int, end: int) -> slice:
    """Return the central half of a repetition, centred on its peak."""

    window = max(1, int(0.25 * max(0, end - start)))
    return slice(
        max(start, peak - window),
        min(end + 1, peak + window + 1),
    )


def _evaluate_repetition(
    index: int,
    rep: dict[str, int],
    points: np.ndarray,
    scores: np.ndarray,
    bend: np.ndarray,
    baseline: dict[str, float],
    fps: float,
    cfg: SideBendAssessmentConfig,
) -> dict[str, Any]:
    start, peak, end = rep["start"], rep["peak"], rep["end"]
    sl = slice(start, end + 1)
    active = _peak_window_slice(start, peak, end)
    peak_value = float(bend[peak])
    # Convert image-x direction into the subject's anatomical left/right.  This
    # remains correct when a selfie video is mirrored because COCO left/right
    # keypoint identities mirror with the person.
    shoulder_order = float(points[peak, 5, 0] - points[peak, 6, 0])
    bends_toward_anatomical_left = np.sign(peak_value) == np.sign(shoulder_order)
    direction = "left" if bends_toward_anatomical_left else "right"
    specs: dict[str, dict[str, Any]] = {}

    trunk_ratio = _confidence_ratio(scores[sl], [5, 6, 11, 12], cfg)
    bend_result = _higher_is_better(abs(peak_value), cfg.target_bend_deg, cfg.min_bend_deg)
    specs["SPEC-01"] = _spec(
        "SPEC-01", bend_result, trunk_ratio, cfg,
        {"peak_bend_deg": _round(abs(peak_value)), "direction": direction},
        "Adequate lateral trunk excursion." if bend_result[0] == "Pass"
        else "Increase the trunk side-bend range without using hip translation.",
    )

    torso = max(baseline["torso_length"], 1.0)
    wrist_clearances: list[float] = []
    arm_valid_ratios: list[float] = []
    for side in ("left", "right"):
        wrist = COCO[f"{side}_wrist"]
        ear = COCO[f"{side}_ear"]
        clearance = (points[active, ear, 1] - points[active, wrist, 1]) / torso
        wrist_clearances.append(_nanpercentile(clearance, 20))
        arm_valid_ratios.append(_confidence_ratio(scores[active], [ear, wrist], cfg))
    min_clearance = min(wrist_clearances)
    arm_result = (
        ("Pass", 100.0) if np.isfinite(min_clearance) and min_clearance >= 0.0
        else ("Fail", 0.0)
    )
    specs["SPEC-03"] = _spec(
        "SPEC-03", arm_result, min(arm_valid_ratios), cfg,
        {
            "left_wrist_above_ear_norm_p20": _round(wrist_clearances[0]),
            "right_wrist_above_ear_norm_p20": _round(wrist_clearances[1]),
        },
        "Arms remained overhead." if arm_result[0] == "Pass"
        else "Keep each wrist above the corresponding ear.",
    )

    elbow_angles = []
    elbow_ratios = []
    for side in ("left", "right"):
        shoulder, elbow, wrist = (COCO[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "wrist"))
        values = _joint_angle(points[active, shoulder], points[active, elbow], points[active, wrist])
        elbow_angles.append(_nanpercentile(values, 10))
        elbow_ratios.append(_confidence_ratio(scores[active], [shoulder, elbow, wrist], cfg))
    elbow_result = _higher_is_better(
        min(elbow_angles), cfg.elbow_extension_pass_deg, cfg.elbow_extension_warning_deg
    )
    specs["SPEC-04"] = _spec(
        "SPEC-04", elbow_result, min(elbow_ratios), cfg,
        {"left_elbow_deg_p10": _round(elbow_angles[0]), "right_elbow_deg_p10": _round(elbow_angles[1])},
        "Elbows remained extended." if elbow_result[0] == "Pass"
        else "Avoid bending either elbow during the side bend.",
    )

    shoulder_width = _distance(points[active, 5], points[active, 6])
    hip_width = _distance(points[active, 11], points[active, 12])
    shoulder_width_change = _relative_deviation(shoulder_width, baseline["shoulder_width"])
    hip_width_change = _relative_deviation(hip_width, baseline["hip_width"])
    rotation_proxy = max(
        _nanpercentile(shoulder_width_change, 90),
        _nanpercentile(hip_width_change, 90),
    )
    plane_result = _lower_is_better(
        rotation_proxy, cfg.width_change_pass_ratio, cfg.width_change_warning_ratio
    )
    specs["SPEC-05"] = _spec(
        "SPEC-05", plane_result,
        _confidence_ratio(scores[active], [5, 6, 11, 12], cfg), cfg,
        {
            "apparent_width_change_ratio_p90": _round(rotation_proxy),
            "observable": "rotation proxy only; forward/backward bend is not observable",
        },
        "No large 2D rotation proxy detected." if plane_result[0] == "Pass"
        else "Face the camera and avoid rotating the trunk while bending.",
    )

    hip_center = (points[active, 11] + points[active, 12]) / 2.0
    ankle_center = (points[active, 15] + points[active, 16]) / 2.0
    pelvis_offset = (hip_center[:, 0] - ankle_center[:, 0]) / torso
    pelvis_shift = _nanpercentile(np.abs(pelvis_offset - baseline["pelvis_offset"]), 90)
    hip_angle = _line_angle(points[active, 11], points[active, 12])
    hip_tilt = _nanpercentile(np.abs(_wrap_degrees(hip_angle - baseline["hip_line_angle"])), 90)
    pelvis_result = _worst_result([
        _lower_is_better(pelvis_shift, cfg.pelvis_shift_pass_norm, cfg.pelvis_shift_warning_norm),
        _lower_is_better(hip_tilt, cfg.hip_tilt_pass_deg, cfg.hip_tilt_warning_deg),
    ])
    specs["SPEC-06"] = _spec(
        "SPEC-06", pelvis_result,
        _confidence_ratio(scores[active], [11, 12, 15, 16], cfg), cfg,
        {
            "pelvis_horizontal_shift_norm_p90": _round(pelvis_shift),
            "hip_line_change_deg_p90": _round(hip_tilt),
        },
        "Pelvis remained stable." if pelvis_result[0] == "Pass"
        else "Keep the pelvis centred; do not replace trunk bending with a hip shift.",
    )

    knee_changes = []
    knee_ratios = []
    for side in ("left", "right"):
        hip, knee, ankle = (COCO[f"{side}_{joint}"] for joint in ("hip", "knee", "ankle"))
        flexion = 180.0 - _joint_angle(points[active, hip], points[active, knee], points[active, ankle])
        knee_changes.append(_nanpercentile(np.abs(flexion - baseline[f"{side}_knee_flexion"]), 90))
        knee_ratios.append(_confidence_ratio(scores[active], [hip, knee, ankle], cfg))
    knee_result = _lower_is_better(
        max(knee_changes), cfg.knee_flexion_change_pass_deg, cfg.knee_flexion_change_warning_deg
    )
    specs["SPEC-07"] = _spec(
        "SPEC-07", knee_result, min(knee_ratios), cfg,
        {"left_flexion_change_deg_p90": _round(knee_changes[0]), "right_flexion_change_deg_p90": _round(knee_changes[1])},
        "Knees remained stable." if knee_result[0] == "Pass"
        else "Keep both knees extended and avoid squatting during the bend.",
    )

    shoulder_line = points[active, 6] - points[active, 5]
    trunk_vector = ((points[active, 5] + points[active, 6]) - (points[active, 11] + points[active, 12])) / 2.0
    shoulder_trunk_angle = _vector_angle(shoulder_line, trunk_vector)
    perpendicular_error = _nanpercentile(np.abs(90.0 - shoulder_trunk_angle), 90)
    shoulder_result = _lower_is_better(
        perpendicular_error,
        cfg.shoulder_perpendicular_pass_deg,
        cfg.shoulder_perpendicular_warning_deg,
    )
    specs["SPEC-08"] = _spec(
        "SPEC-08", shoulder_result,
        _confidence_ratio(scores[active], [5, 6, 11, 12], cfg), cfg,
        {
            "shoulder_trunk_perpendicular_error_deg_p90": _round(perpendicular_error),
        },
        "Shoulder alignment followed the trunk." if shoulder_result[0] == "Pass"
        else "Keep the shoulder line aligned with the trunk without twisting.",
    )

    head_center = np.mean(points[active][:, HEAD_CENTER_JOINTS], axis=1)
    neck_vector = head_center - (points[active, 5] + points[active, 6]) / 2.0
    head_error = _nanpercentile(_vector_angle(neck_vector, trunk_vector), 90)
    head_result = _lower_is_better(head_error, cfg.head_trunk_pass_deg, cfg.head_trunk_warning_deg)
    specs["SPEC-09"] = _spec(
        "SPEC-09", head_result,
        _confidence_ratio(
            scores[active], [*HEAD_CENTER_JOINTS, 5, 6, 11, 12], cfg
        ), cfg,
        {"head_trunk_angle_deg_p90": _round(head_error)},
        "Head moved with the trunk." if head_result[0] == "Pass"
        else "Keep the head aligned with the trunk; do not add a separate neck tilt.",
    )

    trajectory = bend[start:end + 1]
    total_path = float(np.nansum(np.abs(np.diff(trajectory))))
    ideal_path = max(2.0 * abs(peak_value), 1e-6)
    efficiency = total_path / ideal_path
    end_error = abs(float(bend[end]))
    duration = (end - start) / fps
    quality_result = _worst_result([
        _lower_is_better(end_error, cfg.return_to_neutral_pass_deg, cfg.return_to_neutral_warning_deg),
        _lower_is_better(efficiency, cfg.path_efficiency_pass, cfg.path_efficiency_warning),
        _range_result(duration, cfg.min_rep_duration_sec, cfg.max_rep_duration_sec),
    ])
    specs["SPEC-10"] = _spec(
        "SPEC-10", quality_result, trunk_ratio, cfg,
        {
            "return_to_neutral_error_deg": _round(end_error),
            "path_efficiency": _round(efficiency),
            "duration_sec": _round(duration),
        },
        "Movement was controlled and returned to neutral." if quality_result[0] == "Pass"
        else "Move smoothly and finish each bend back at the starting posture.",
    )

    return {
        "index": index,
        "direction": direction,
        "start_frame": int(start),
        "peak_frame": int(peak),
        "end_frame": int(end),
        "duration_sec": _round(duration),
        "peak_bend_deg": _round(abs(peak_value)),
        "specs": specs,
    }


def _aggregate_specs(
    repetitions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not repetitions:
        result = {}
        for spec_id, name in SPEC_NAMES.items():
            is_primary = spec_id == "SPEC-01"
            result[spec_id] = {
                "name": name,
                "kimore_features": KIMORE_FEATURES[spec_id],
                "status": "Fail" if is_primary else "Warning",
                "score": 0.0 if is_primary else None,
                "evaluable": is_primary,
                "feedback": "No complete left/right side-bend repetitions were detected."
                if is_primary else "Not evaluated because no repetition was detected.",
            }
        return result

    aggregate: dict[str, dict[str, Any]] = {}
    for spec_id in SPEC_NAMES:
        values = [rep["specs"][spec_id] for rep in repetitions]
        evaluable = [value for value in values if value["evaluable"]]
        statuses = [value["status"] for value in values]
        fail_count = statuses.count("Fail")
        pass_count = statuses.count("Pass")
        majority = len(statuses) / 2.0
        if fail_count > majority:
            status = "Fail"
        elif pass_count > majority:
            status = "Pass"
        else:
            status = "Warning"
        numeric = [float(value["score"]) for value in evaluable if value["score"] is not None]
        problem_reps = [rep["index"] for rep, value in zip(repetitions, values) if value["status"] != "Pass"]
        aggregate[spec_id] = {
            "name": SPEC_NAMES[spec_id],
            "kimore_features": KIMORE_FEATURES[spec_id],
            "status": status,
            "score": _round(float(np.mean(numeric))) if numeric else None,
            "evaluable": bool(evaluable),
            "problem_repetitions": problem_reps,
            "feedback": "All detected repetitions passed." if not problem_reps
            else f"Review repetitions {', '.join(map(str, problem_reps))}.",
        }
    return {spec_id: aggregate[spec_id] for spec_id in SPEC_NAMES}


def _summarize(
    repetitions: list[dict[str, Any]], specs: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    scores = [float(value["score"]) for value in specs.values() if value.get("score") is not None]
    status_counts = {status: 0 for status in STATUS_RANK}
    for value in specs.values():
        status_counts[value["status"]] += 1
    overall = max((value["status"] for value in specs.values()), key=lambda value: STATUS_RANK[value])
    notes = [
        f"{spec_id} {value['name']}: {value['status']}"
        for spec_id, value in specs.items()
        if value["status"] != "Pass"
    ]
    if not notes:
        notes = ["All enabled assessment items passed the configured 2D proxy thresholds."]
    return {
        "repetition_count": len(repetitions),
        "left_repetition_count": sum(rep["direction"] == "left" for rep in repetitions),
        "right_repetition_count": sum(rep["direction"] == "right" for rep in repetitions),
        "overall_status": overall,
        "total_score": _round(float(np.mean(scores))) if scores else None,
        "spec_status_counts": status_counts,
        "notes": notes,
    }


def _standing_baselines(
    points: np.ndarray,
    scores: np.ndarray,
    indices: np.ndarray,
    cfg: SideBendAssessmentConfig,
) -> dict[str, float]:
    selected = points[indices]
    shoulder_center = (selected[:, 5] + selected[:, 6]) / 2.0
    hip_center = (selected[:, 11] + selected[:, 12]) / 2.0
    ankle_center = (selected[:, 15] + selected[:, 16]) / 2.0
    torso_lengths = _distance(shoulder_center, hip_center)
    torso = max(_nanmedian(torso_lengths), 1.0)
    result = {
        "torso_length": torso,
        "shoulder_width": max(_nanmedian(_distance(selected[:, 5], selected[:, 6])), 1.0),
        "hip_width": max(_nanmedian(_distance(selected[:, 11], selected[:, 12])), 1.0),
        "hip_line_angle": _circular_median(_line_angle(selected[:, 11], selected[:, 12])),
        "pelvis_offset": _nanmedian((hip_center[:, 0] - ankle_center[:, 0]) / torso),
    }
    for side in ("left", "right"):
        hip, knee, ankle = (COCO[f"{side}_{joint}"] for joint in ("hip", "knee", "ankle"))
        flexion = 180.0 - _joint_angle(selected[:, hip], selected[:, knee], selected[:, ankle])
        result[f"{side}_knee_flexion"] = _nanmedian(flexion)
    return result


def _neutral_indices(
    angle: np.ndarray,
    reliable: np.ndarray,
    cfg: SideBendAssessmentConfig,
) -> np.ndarray:
    count = max(3, int(round(len(angle) * cfg.neutral_sample_ratio)))
    edge = np.unique(np.r_[np.arange(min(count, len(angle))), np.arange(max(0, len(angle) - count), len(angle))])
    edge = edge[reliable[edge] & np.isfinite(angle[edge])]
    if len(edge) >= 3:
        centre = _nanmedian(angle[edge])
    else:
        centre = _nanmedian(angle[reliable])
    candidates = np.flatnonzero(reliable & (np.abs(_wrap_degrees(angle - centre)) <= cfg.neutral_zone_deg))
    if len(candidates) >= 3:
        return candidates
    available = np.flatnonzero(reliable & np.isfinite(angle))
    if len(available) == 0:
        return np.arange(min(1, len(angle)))
    order = available[np.argsort(np.abs(_wrap_degrees(angle[available] - centre)))]
    return np.sort(order[: min(max(3, count), len(order))])


def _segment_repetitions(
    bend: np.ndarray, fps: float, cfg: SideBendAssessmentConfig
) -> list[dict[str, int]]:
    active = np.isfinite(bend) & (np.abs(bend) > cfg.neutral_zone_deg)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(active):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(active) - 1))

    minimum_frames = max(2, int(round(cfg.min_rep_duration_sec * fps)))
    minimum_gap = max(1, int(round(cfg.min_peak_gap_sec * fps)))
    reps: list[dict[str, int]] = []
    for run_start, run_end in runs:
        local = bend[run_start:run_end + 1]
        if not np.isfinite(local).any():
            continue
        peak = run_start + int(np.nanargmax(np.abs(local)))
        if abs(float(bend[peak])) < cfg.min_bend_deg:
            continue
        rep_start = max(0, run_start - 1)
        rep_end = min(len(bend) - 1, run_end + 1)
        if rep_end - rep_start < minimum_frames:
            continue
        if reps and peak - reps[-1]["peak"] < minimum_gap:
            if abs(float(bend[peak])) > abs(float(bend[reps[-1]["peak"]])):
                reps[-1] = {"start": rep_start, "peak": peak, "end": rep_end}
            continue
        reps.append({"start": rep_start, "peak": peak, "end": rep_end})
    return reps


def _spec(
    spec_id: str,
    result: tuple[str, float],
    confidence_ratio: float,
    cfg: SideBendAssessmentConfig,
    metrics: dict[str, Any],
    feedback: str,
) -> dict[str, Any]:
    evaluable = bool(np.isfinite(confidence_ratio) and confidence_ratio >= cfg.min_valid_frame_ratio)
    status, score = result
    if not evaluable:
        status, score = "Warning", None
        feedback = "Insufficient high-confidence keypoints; repeat with the full body visible."
    return {
        "name": SPEC_NAMES[spec_id],
        "kimore_features": KIMORE_FEATURES[spec_id],
        "status": status,
        "score": _round(score) if score is not None else None,
        "evaluable": evaluable,
        "confidence_ratio": _round(confidence_ratio),
        "metrics": metrics,
        "feedback": feedback,
    }


def _higher_is_better(value: float, pass_limit: float, warning_limit: float) -> tuple[str, float]:
    if not np.isfinite(value):
        return "Warning", 50.0
    if value >= pass_limit:
        return "Pass", 100.0
    if value >= warning_limit:
        fraction = (value - warning_limit) / max(pass_limit - warning_limit, 1e-6)
        return "Warning", 60.0 + 40.0 * fraction
    return "Fail", max(0.0, 60.0 * value / max(warning_limit, 1e-6))


def _lower_is_better(value: float, pass_limit: float, warning_limit: float) -> tuple[str, float]:
    if not np.isfinite(value):
        return "Warning", 50.0
    if value <= pass_limit:
        return "Pass", 100.0
    if value <= warning_limit:
        fraction = (warning_limit - value) / max(warning_limit - pass_limit, 1e-6)
        return "Warning", 60.0 + 40.0 * fraction
    return "Fail", max(0.0, 60.0 * warning_limit / max(value, 1e-6))


def _range_result(value: float, minimum: float, maximum: float) -> tuple[str, float]:
    if minimum <= value <= maximum:
        return "Pass", 100.0
    distance = minimum - value if value < minimum else value - maximum
    tolerance = max(minimum * 0.5, 0.25)
    if distance <= tolerance:
        return "Warning", max(60.0, 100.0 - 40.0 * distance / tolerance)
    return "Fail", max(0.0, 60.0 * tolerance / max(distance, 1e-6))


def _worst_result(results: Iterable[tuple[str, float]]) -> tuple[str, float]:
    values = list(results)
    return max(values, key=lambda value: (STATUS_RANK[value[0]], -value[1]))


def _coerce_keypoints(
    keypoints: np.ndarray, keypoint_scores: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[1] < 17 or arr.shape[2] < 2:
        raise ValueError("keypoints must have shape (T,17,2/3) or (M,T,17,2/3).")
    scores = None
    if keypoint_scores is not None:
        scores = np.asarray(keypoint_scores, dtype=np.float32)
        if scores.ndim == 3:
            scores = scores[0]
        if scores.ndim != 2 or scores.shape[0] != arr.shape[0] or scores.shape[1] < 17:
            raise ValueError("keypoint_scores must match keypoint frames and joints.")
        scores = scores[:, :17]
    elif arr.shape[2] >= 3:
        scores = arr[:, :17, 2]
    return arr[:, :17, :2].copy(), scores


def _interpolate_missing(points: np.ndarray) -> np.ndarray:
    filled = points.copy()
    frames = np.arange(len(filled), dtype=np.float32)
    for joint in range(filled.shape[1]):
        for coordinate in range(2):
            values = filled[:, joint, coordinate]
            valid = np.isfinite(values)
            if valid.sum() == 1:
                filled[:, joint, coordinate] = values[valid][0]
            elif valid.sum() > 1:
                filled[:, joint, coordinate] = np.interp(frames, frames[valid], values[valid])
    return filled


def _signed_trunk_angle(points: np.ndarray) -> np.ndarray:
    shoulders = (points[:, 5] + points[:, 6]) / 2.0
    hips = (points[:, 11] + points[:, 12]) / 2.0
    vector = shoulders - hips
    return np.degrees(np.arctan2(vector[:, 0], -vector[:, 1]))


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    first, second = a - b, c - b
    denominator = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    cosine = np.divide(
        np.sum(first * second, axis=-1), denominator,
        out=np.full_like(denominator, np.nan, dtype=np.float32), where=denominator > 1e-6,
    )
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _vector_angle(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    denominator = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    cosine = np.divide(
        np.sum(first * second, axis=-1), denominator,
        out=np.full_like(denominator, np.nan, dtype=np.float32), where=denominator > 1e-6,
    )
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _line_angle(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    vector = right - left
    return np.degrees(np.arctan2(vector[..., 1], vector[..., 0]))


def _distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.linalg.norm(first - second, axis=-1)


def _relative_deviation(values: np.ndarray, baseline: float) -> np.ndarray:
    return np.abs(values - baseline) / max(abs(baseline), 1e-6)


def _confidence_ratio(
    scores: np.ndarray, joints: list[int], cfg: SideBendAssessmentConfig
) -> float:
    if len(scores) == 0:
        return 0.0
    return float(np.mean(np.all(scores[:, joints] >= cfg.keypoint_conf, axis=1)))


def _smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) <= 2:
        return values.copy()
    window = min(window, len(values))
    if window % 2 == 0:
        window = max(1, window - 1)
    valid = np.isfinite(values).astype(np.float32)
    data = np.nan_to_num(values, nan=0.0)
    kernel = np.ones(window, dtype=np.float32)
    numerator = np.convolve(data, kernel, mode="same")
    denominator = np.convolve(valid, kernel, mode="same")
    return np.divide(numerator, denominator, out=np.full_like(values, np.nan), where=denominator > 0)


def _window_frames(seconds: float, fps: float) -> int:
    return max(1, int(round(seconds * fps)))


def _wrap_degrees(values: np.ndarray | float) -> np.ndarray:
    return (np.asarray(values) + 180.0) % 360.0 - 180.0


def _nanmedian(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float32)
    return float(np.nanmedian(array)) if np.isfinite(array).any() else float("nan")


def _nanpercentile(values: np.ndarray, percentile: float) -> float:
    array = np.asarray(values, dtype=np.float32)
    return float(np.nanpercentile(array, percentile)) if np.isfinite(array).any() else float("nan")


def _circular_median(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float32)
    array = array[np.isfinite(array)]
    if not len(array):
        return float("nan")
    centre = np.degrees(np.arctan2(np.mean(np.sin(np.radians(array))), np.mean(np.cos(np.radians(array)))))
    return float(centre)


def _round(value: float, digits: int = 3) -> float:
    return round(float(value), digits) if value is not None and np.isfinite(value) else 0.0


def _empty_result(fps: float, reason: str, frame_count: int = 0) -> dict[str, Any]:
    specs = _aggregate_specs([])
    return {
        "metadata": {
            "exercise": "KIMORE Exercise 2 — Lateral Tilt of the Trunk with the Arms in Extension",
            "fps": _round(fps),
            "frame_count": int(frame_count),
            "keypoint_layout": "coco17",
            "method": "calibratable 2D proxy assessment",
            "warning": reason,
        },
        "repetitions": [],
        "specs": specs,
        "summary": _summarize([], specs),
    }


def _default_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _get_center_person(
    results: Any,
    frame_width: int,
    frame_height: int,
    keypoint_conf: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not results or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return None, None
    all_points = results[0].keypoints.xy
    all_scores = results[0].keypoints.conf
    frame_center = np.array([frame_width / 2.0, frame_height / 2.0], dtype=np.float32)
    best_index, best_distance = None, float("inf")
    for index, tensor in enumerate(all_points):
        pose = tensor.detach().cpu().numpy().astype(np.float32)
        confidence = (
            np.ones(17, dtype=np.float32) if all_scores is None
            else all_scores[index].detach().cpu().numpy().astype(np.float32)
        )
        hip_center = (pose[11] + pose[12]) / 2.0
        if np.allclose(hip_center, 0.0):
            visible = pose[confidence >= keypoint_conf]
            if not len(visible):
                continue
            hip_center = visible.mean(axis=0)
        distance = float(np.linalg.norm(hip_center - frame_center))
        if distance < best_distance:
            best_index, best_distance = index, distance
    if best_index is None:
        return None, None
    pose = all_points[best_index].detach().cpu().numpy().astype(np.float32)
    confidence = (
        np.ones(17, dtype=np.float32) if all_scores is None
        else all_scores[best_index].detach().cpu().numpy().astype(np.float32)
    )
    return pose, confidence


def _load_annotation(path: str | Path, video_name: str | None) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        data = pickle.load(handle)
    if isinstance(data, dict) and "annotations" in data:
        annotations = data["annotations"]
        if not annotations:
            raise ValueError("PKL contains no annotations.")
        if video_name is None:
            return annotations[0]
        for annotation in annotations:
            path_name = str(annotation.get("path_name", ""))
            frame_dir = str(annotation.get("frame_dir", ""))
            if video_name in {frame_dir, Path(path_name).stem, path_name}:
                return annotation
        raise ValueError(f"Video not found in PKL: {video_name}")
    if isinstance(data, dict) and "keypoint" in data:
        return data
    raise ValueError("Unsupported PKL format.")


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Assess KIMORE Exercise 2 from a video or skeleton PKL."
    )
    parser.add_argument("input", help="Video path or skeleton PKL annotation.")
    parser.add_argument("--video-name", default=None)
    parser.add_argument("--pose-model", default="yolo26x-pose.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--pose-conf", type=float, default=0.35)
    parser.add_argument("--keypoint-conf", type=float, default=0.30)
    parser.add_argument(
        "--corrected-pose",
        action="store_true",
        help="Also output a filtered corrected COCO-17 pose based on the user's coordinates.",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--indent", type=int, default=2)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        parser.error(f"Input file not found: {input_path}")
    config = SideBendAssessmentConfig(keypoint_conf=args.keypoint_conf)
    if input_path.suffix.lower() in {".pkl", ".pickle"}:
        annotation = _load_annotation(input_path, args.video_name)
        result = analyze_side_bend(
            annotation["keypoint"], annotation.get("keypoint_score"), args.fps, config
        )
        if args.corrected_pose:
            result["corrected_pose"] = correct_side_bend_pose_from_user(
                annotation["keypoint"], annotation.get("keypoint_score"), result, config
            )
    else:
        result = analyze_video(
            input_path, args.pose_model, args.device, args.pose_conf,
            args.keypoint_conf, config, include_corrected_pose=args.corrected_pose,
        )
    print(json.dumps(result, ensure_ascii=False, indent=args.indent))


if __name__ == "__main__":
    _main()
