"""Forearm plank assessment and selective 2D correction for COCO-17 poses.

Image coordinates must use equal x/y units and increase downwards in y. Supply
only the plank hold, filmed side-on with a stationary, level camera. This module
does not detect the exercise or infer loading/scapular motion from 2D joints.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


COCO = {name: index for index, name in enumerate((
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle",
))}
SPEC_NAMES = dict(zip((f"SPEC-{i:02d}" for i in range(1, 10)), (
    "Shoulder–Elbow Alignment", "Elbow Flexion", "Body Alignment", "Hip Height",
    "Knee Extension", "Head–Trunk Alignment", "Shoulder–Hip Alignment",
    "Shoulder Stability", "Core / Hip Stability",
)))
WEIGHTS = dict(zip(SPEC_NAMES, (15, 10, 25, 20, 10, 5, 10, 5, 0)))
PRIMARY = ("SPEC-04", "SPEC-03", "SPEC-01", "SPEC-05")
PRIORITY = (*PRIMARY, "SPEC-06", "SPEC-02", "SPEC-07", "SPEC-08", "SPEC-09")
RANK = {"Pass": 0, "Warning": 1, "Fail": 2}
MESSAGES = {
    "Hips Too High": "臀部抬得太高，將髖部降回肩膀與腳踝的連線。",
    "Hips Too Low": "腰部或臀部下沉，收緊核心並將髖部抬回身體基準線。",
    "Poor Body Alignment": "讓肩膀、髖部與腳踝接近一直線。",
    "Elbows Misaligned": "調整手肘位置，讓肩膀大致位於手肘正上方。",
    "Elbow Angle": "調整上臂與前臂，使手肘角度接近 90 度。",
    "Knees Bent": "伸直膝蓋，維持雙腿延伸。",
    "Head Too High": "稍微收下巴，讓頭頸自然延伸。",
    "Head Too Low": "避免過度低頭，讓頭頸沿著軀幹方向延伸。",
    "Trunk Misaligned": "穩定軀幹，讓肩髖方向與髖踝方向接近一致。",
    "Shoulder Stability Warning": "肩部可能出現壓縮或塌陷，保持前臂支撐並穩定肩膀。",
    "Hip Unstable": "穩定核心，減少臀部上下晃動。",
}


@dataclass(frozen=True)
class PlankAssessmentConfig:
    keypoint_conf: float = 0.30
    min_valid_frame_ratio: float = 0.50
    min_violation_duration_sec: float = 0.30
    shoulder_offset_pass: float = 0.15
    shoulder_offset_warning: float = 0.25
    elbow_pass_min_deg: float = 75.0
    elbow_pass_max_deg: float = 105.0
    elbow_warning_min_deg: float = 65.0
    elbow_warning_max_deg: float = 115.0
    body_pass_deg: float = 165.0
    body_warning_deg: float = 155.0
    hip_deviation_pass: float = 0.05
    hip_deviation_warning: float = 0.10
    knee_pass_deg: float = 165.0
    knee_warning_deg: float = 155.0
    head_pass_deg: float = 15.0
    head_warning_deg: float = 25.0
    trunk_pass_deg: float = 10.0
    trunk_warning_deg: float = 20.0
    shoulder_neck_compression_ratio: float = 0.15
    enable_temporal: bool = True
    stability_window_sec: float = 2.0
    stability_min_duration_sec: float = 1.0
    stability_smooth_window_sec: float = 0.15
    stability_pass: float = 0.05
    stability_warning: float = 0.10
    stability_weight: float = 10.0
    correction_strength: float = 1.0
    correction_cutoff_hz: float = 3.0
    max_correction_step_body_ratio: float = 0.03

    def __post_init__(self) -> None:
        values = asdict(self)
        if any(not np.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("Configuration values must be finite and nonnegative.")
        for name in ("keypoint_conf", "min_valid_frame_ratio", "correction_strength"):
            if not 0 <= values[name] <= 1:
                raise ValueError(f"{name} must be in [0, 1].")
        if self.stability_weight >= 100:
            raise ValueError("stability_weight must be less than 100.")
        for low, high in (
            (self.shoulder_offset_pass, self.shoulder_offset_warning),
            (self.hip_deviation_pass, self.hip_deviation_warning),
            (self.head_pass_deg, self.head_warning_deg),
            (self.trunk_pass_deg, self.trunk_warning_deg),
            (self.stability_pass, self.stability_warning),
            (self.body_warning_deg, self.body_pass_deg),
            (self.knee_warning_deg, self.knee_pass_deg),
        ):
            if low > high:
                raise ValueError("Pass and Warning thresholds are out of order.")
        if not (0 <= self.elbow_warning_min_deg <= self.elbow_pass_min_deg
                <= self.elbow_pass_max_deg <= self.elbow_warning_max_deg <= 180):
            raise ValueError("Elbow ranges must be nested within [0, 180].")
        if max(self.body_pass_deg, self.knee_pass_deg) > 180:
            raise ValueError("Joint angle thresholds cannot exceed 180 degrees.")
        if not 0 < self.stability_min_duration_sec <= self.stability_window_sec:
            raise ValueError("Stability duration must be positive and within the window.")
        if self.correction_cutoff_hz <= 0 or self.max_correction_step_body_ratio <= 0:
            raise ValueError("Correction filter and movement limit must be positive.")


def _coerce_keypoints(keypoints, keypoint_scores=None):
    points = np.asarray(keypoints, dtype=np.float64)
    if points.ndim == 4:
        if points.shape[0] == 0:
            raise ValueError("A person is required in a multi-person array.")
        points = points[0]
    if points.ndim != 3 or points.shape[1] != 17 or points.shape[2] not in (2, 3):
        raise ValueError("keypoints must have shape (T,17,2/3) or (M,T,17,2/3).")
    if keypoint_scores is None:
        scores = points[:, :, 2].copy() if points.shape[2] == 3 else np.ones(points.shape[:2])
    else:
        scores = np.asarray(keypoint_scores, dtype=np.float64)
        if scores.ndim == 3 and scores.shape[0]:
            scores = scores[0]
        if scores.shape != points.shape[:2]:
            raise ValueError("keypoint_scores must match the frames and 17 joints.")
    points = points[:, :, :2].copy()
    scores = np.clip(np.nan_to_num(scores, nan=0, posinf=0, neginf=0), 0, 1)
    scores[~np.isfinite(points).all(axis=2)] = 0
    return points, scores


def _unit(vector):
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-9 else None


def _angle(first, second):
    a, b = _unit(first), _unit(second)
    if a is None or b is None:
        return None
    return float(np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), np.dot(a, b))))


def _lower(value, pass_limit, warning_limit):
    if value is None or not np.isfinite(value):
        return "NotEvaluable"
    return "Pass" if value <= pass_limit + 1e-9 else "Warning" if value <= warning_limit + 1e-9 else "Fail"


def _spec(spec_id, value=None, status="NotEvaluable", label=None, **extra):
    evaluable = status in RANK
    return {
        "name": SPEC_NAMES[spec_id], "status": status, "evaluable": evaluable,
        "value": round(float(value), 6) if value is not None and np.isfinite(value) else None,
        "score": {"Pass": 100.0, "Warning": 60.0, "Fail": 0.0}.get(status),
        "label": label if status in ("Warning", "Fail") else None,
        "feedback": MESSAGES.get(label) if status in ("Warning", "Fail") else None,
        **extra,
    }


def _choose_side(points, scores, cfg):
    """Select once per clip; never stitch left/right joints or alternate sides."""
    quality = {}
    for side in ("left", "right"):
        joints = [COCO[f"{side}_{name}"] for name in ("shoulder", "elbow", "hip", "knee", "ankle")]
        confidence = scores[:, joints]
        valid = np.all(confidence >= cfg.keypoint_conf, axis=1) & np.all(confidence > 0, axis=1)
        quality[side] = (int(valid.sum()), float(confidence.mean()) if confidence.size else 0.0)
    return max(quality, key=quality.get) if len(points) else None


def _frame_specs(p, scores, side, cfg):
    result = {key: _spec(key) for key in SPEC_NAMES}
    ids = {name: COCO[f"{side}_{name}"] for name in ("ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle")}

    def valid(*joints):
        return all(scores[j] > 0 and scores[j] >= cfg.keypoint_conf for j in joints)

    s, e, w, h, k, a = (ids[name] for name in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
    torso = float(np.linalg.norm(p[s] - p[h])) if valid(s, h) else 0.0
    body = float(np.linalg.norm(p[a] - p[s])) if valid(s, a) else 0.0
    if torso > 1e-9 and valid(e):
        value = abs(p[s, 0] - p[e, 0]) / torso
        result["SPEC-01"] = _spec("SPEC-01", value, _lower(value, cfg.shoulder_offset_pass, cfg.shoulder_offset_warning), "Elbows Misaligned", unit="torso_length")
    if valid(s, e, w):
        value = _angle(p[s] - p[e], p[w] - p[e])
        status = "NotEvaluable"
        if value is not None:
            status = "Pass" if cfg.elbow_pass_min_deg - 1e-9 <= value <= cfg.elbow_pass_max_deg + 1e-9 else "Warning" if cfg.elbow_warning_min_deg - 1e-9 <= value <= cfg.elbow_warning_max_deg + 1e-9 else "Fail"
        result["SPEC-02"] = _spec("SPEC-02", value, status, "Elbow Angle", unit="degrees")
    if valid(s, h, a) and torso > 1e-9 and body > 1e-9:
        value = _angle(p[s] - p[h], p[a] - p[h])
        status = _lower(None if value is None else 180 - value, 180 - cfg.body_pass_deg, 180 - cfg.body_warning_deg)
        result["SPEC-03"] = _spec("SPEC-03", value, status, "Poor Body Alignment", unit="degrees")
        axis = (p[a] - p[s]) / body
        # Choose the normal pointing down in image y, independent of facing direction.
        normal = np.array([-axis[1], axis[0]]) * np.sign(axis[0])
        if abs(axis[0]) > 1e-6:
            deviation = float(np.dot(p[h] - p[s], normal)) / body
            result["SPEC-04"] = _spec("SPEC-04", abs(deviation), _lower(abs(deviation), cfg.hip_deviation_pass, cfg.hip_deviation_warning), "Hips Too High" if deviation < 0 else "Hips Too Low", signed_deviation=round(deviation, 6), unit="body_length")
        value = _angle(p[h] - p[s], p[a] - p[h])
        result["SPEC-07"] = _spec("SPEC-07", value, _lower(value, cfg.trunk_pass_deg, cfg.trunk_warning_deg), "Trunk Misaligned", unit="degrees")
    if valid(h, k, a):
        value = _angle(p[h] - p[k], p[a] - p[k])
        status = _lower(None if value is None else 180 - value, 180 - cfg.knee_pass_deg, 180 - cfg.knee_warning_deg)
        result["SPEC-05"] = _spec("SPEC-05", value, status, "Knees Bent", unit="degrees")

    head = shoulder = hip = None
    head_source = None
    if torso > 1e-9 and valid(ids["ear"]):
        head, shoulder, hip = p[ids["ear"]], p[s], p[h]
        head_source = f"{side}_ear"
    elif valid(0, 5, 6, 11, 12):
        head, shoulder, hip = p[0], (p[5] + p[6]) / 2, (p[11] + p[12]) / 2
        head_source = "nose_midpoints"
    if head is not None:
        forward, neck = shoulder - hip, head - shoulder
        value = _angle(forward, neck)
        axis = _unit(forward)
        if axis is not None:
            vertical_error = neck[1] - np.dot(neck, axis) * axis[1]
            label = "Head Too High" if vertical_error < 0 else "Head Too Low"
            result["SPEC-06"] = _spec("SPEC-06", value, _lower(value, cfg.head_pass_deg, cfg.head_warning_deg), label, source=head_source, unit="degrees")
    # A conservative neck-compression proxy, never a scapular diagnosis or Fail.
    if torso > 1e-9 and valid(ids["ear"]):
        value = float(np.linalg.norm(p[ids["ear"]] - p[s])) / torso
        if value > 1e-9:
            status = "Warning" if value < cfg.shoulder_neck_compression_ratio else "Pass"
            result["SPEC-08"] = _spec("SPEC-08", value, status, "Shoulder Stability Warning", method="ear_shoulder_distance_proxy", unit="torso_length")
    return result


def _longest_run(mask):
    longest = run = 0
    for value in mask:
        run = run + 1 if value else 0
        longest = max(longest, run)
    return longest


def _add_stability(frames, points, scores, side, fps, cfg):
    s, h, a = (COCO[f"{side}_{name}"] for name in ("shoulder", "hip", "ankle"))
    valid = np.all(scores[:, [s, h, a]] >= cfg.keypoint_conf, axis=1) & np.all(scores[:, [s, h, a]] > 0, axis=1)
    lengths = np.zeros(len(points))
    lengths[valid] = np.linalg.norm(points[valid, a] - points[valid, s], axis=1)
    valid &= np.isfinite(lengths) & (lengths > 1e-9)
    scale = float(np.median(lengths[valid])) if np.any(valid) else 0.0
    window = max(2, int(round(cfg.stability_window_sec * fps)))
    minimum = max(2, int(np.ceil(cfg.stability_min_duration_sec * fps)))
    half_smooth = int(round(cfg.stability_smooth_window_sec * fps)) // 2
    smoothed_y = points[:, h, 1].copy()
    # Median filtering removes isolated detector spikes before the max-min
    # calculation. Each contiguous valid run is handled separately.
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
    ends = np.flatnonzero(valid & ~np.r_[valid[1:], False])
    for begin, end in zip(starts, ends):
        for i in range(begin, end + 1):
            smoothed_y[i] = np.median(points[max(begin, i - half_smooth):min(end, i + half_smooth) + 1, h, 1])
    start = 0
    for i, frame in enumerate(frames):
        if not valid[i]:
            start = i + 1
            continue
        begin = max(start, i - window + 1)
        if scale <= 0 or i - begin + 1 < minimum:
            continue
        value = float(np.ptp(smoothed_y[begin:i + 1])) / scale
        frame["specs"]["SPEC-09"] = _spec("SPEC-09", value, _lower(value, cfg.stability_pass, cfg.stability_warning), "Hip Unstable", start_frame=begin, end_frame=i, unit="body_length")


def _overall(specs):
    if any(specs[key]["status"] == "Fail" for key in ("SPEC-03", "SPEC-04", "SPEC-09")):
        return "POOR"
    if sum(specs[key]["status"] == "Fail" for key in PRIMARY) >= 2:
        return "POOR"
    if any(not specs[key]["evaluable"] for key in PRIMARY):
        return "INSUFFICIENT_DATA"
    if any(specs[key]["status"] != "Pass" for key in PRIMARY):
        return "NEEDS IMPROVEMENT"
    if any(spec["status"] == "Fail" for spec in specs.values()):
        return "NEEDS IMPROVEMENT"
    if sum(spec["status"] == "Warning" for spec in specs.values()) > 2:
        return "NEEDS IMPROVEMENT"
    return "GOOD"


def _score(specs, weights):
    available = [(spec["score"], weights[key]) for key, spec in specs.items() if spec["evaluable"] and weights[key] > 0]
    denominator = sum(weight for _, weight in available)
    return round(sum(value * weight for value, weight in available) / denominator, 3) if denominator else None


def analyze_plank(keypoints, keypoint_scores=None, fps=30.0, config=None) -> dict[str, Any]:
    """Assess a side-view plank hold; input may contain a single frame (T=1).

    Unknown/occluded joints are never interpolated into scoring evidence. A fixed
    side is selected from full-chain coverage, then confidence. Video summaries
    require continuous violations; single-frame assessment uses raw statuses.
    """
    cfg = config or PlankAssessmentConfig()
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive.")
    points, scores = _coerce_keypoints(keypoints, keypoint_scores)
    side = _choose_side(points, scores, cfg)
    frames = [{"frame": i, "time_sec": round(i / fps, 6), "side": side,
               "specs": _frame_specs(p, score, side, cfg)}
              for i, (p, score) in enumerate(zip(points, scores))]
    if cfg.enable_temporal and len(frames) > 1:
        _add_stability(frames, points, scores, side, fps, cfg)
    temporal_available = any(frame["specs"]["SPEC-09"]["evaluable"] for frame in frames)
    weights = {key: float(weight) for key, weight in WEIGHTS.items()}
    if temporal_available:
        weights = {key: weight * (100 - cfg.stability_weight) / 100 for key, weight in weights.items()}
        weights["SPEC-09"] = cfg.stability_weight
    specs = {}
    needed = 1 if len(frames) == 1 else max(1, int(np.ceil(cfg.min_violation_duration_sec * fps)))
    for key in SPEC_NAMES:
        items = [frame["specs"][key] for frame in frames]
        valid = [item for item in items if item["evaluable"]]
        ratio = len(valid) / len(frames) if frames else 0.0
        coverage = dict(valid_frame_ratio=round(ratio, 6), valid_frame_count=len(valid), weight=round(weights[key], 6))
        if not valid or ratio < cfg.min_valid_frame_ratio:
            specs[key] = _spec(key, reason="Insufficient reliable keypoints or temporal duration.", **coverage)
            continue
        fail_run = _longest_run([item["status"] == "Fail" for item in items])
        warning_run = _longest_run([item["status"] in ("Warning", "Fail") for item in items])
        status = "Fail" if fail_run >= needed else "Warning" if warning_run >= needed or fail_run else "Pass"
        def severity(item):
            value = item["value"] or 0
            if key in ("SPEC-03", "SPEC-05", "SPEC-08"):
                value = -value
            elif key == "SPEC-02":
                value = abs(value - (cfg.elbow_pass_min_deg + cfg.elbow_pass_max_deg) / 2)
            return RANK[item["status"]], value

        representative = max(valid, key=severity)
        specs[key] = {**representative, "status": status, "score": {"Pass": 100., "Warning": 60., "Fail": 0.}[status],
                      "worst_observed_status": representative["status"],
                      "label": representative["label"] if status != "Pass" else None,
                      "feedback": representative["feedback"] if status != "Pass" else None,
                      "longest_fail_sec": round(fail_run / fps, 6), **coverage}
    for frame in frames:
        frame["overall_quality"] = _overall(frame["specs"])
        frame["total_score"] = _score(frame["specs"], weights) if frame["overall_quality"] != "INSUFFICIENT_DATA" else None
    quality = _overall(specs)
    if quality == "POOR" and not any(specs[key]["status"] == "Fail" for key in ("SPEC-03", "SPEC-04", "SPEC-09")):
        simultaneous = [sum(frame["specs"][key]["status"] == "Fail" for key in PRIMARY) >= 2 for frame in frames]
        if _longest_run(simultaneous) < needed:
            quality = "NEEDS IMPROVEMENT"
    notes = [specs[key]["feedback"] for key in PRIORITY if specs[key].get("feedback")]
    missing = [key for key, spec in specs.items() if not spec["evaluable"] and (key != "SPEC-09" or len(frames) > 1 and cfg.enable_temporal)]
    if missing:
        notes.append("部分項目資料不足：" + ", ".join(missing) + "；請確認側面全身關鍵點清楚可見。")
    return {
        "metadata": {"exercise": "Forearm Plank", "fps": fps, "frame_count": len(frames),
                     "keypoint_layout": "coco17", "view": "side", "selected_side": side,
                     "body_length_definition": "Euclidean shoulder-to-ankle distance",
                     "coordinate_system": "equal x/y units; image y increases downwards",
                     "temporal_available": temporal_available, "config": asdict(cfg),
                     "method": "confidence_gated_2d_forearm_plank",
                     "limitations": ["Requires a stationary level camera and an already segmented plank hold.",
                                     "Shoulder stability is a conservative 2D proxy and cannot cause Fail.",
                                     "Body rotation, camera motion and weight bearing cannot be resolved from these 2D joints."]},
        "frames": frames, "specs": specs,
        "summary": {"overall_quality": quality, "overall_status": quality,
                    "total_score": _score(specs, weights) if quality != "INSUFFICIENT_DATA" else None,
                    "primary_failures": [specs[key]["label"] for key in PRIMARY if specs[key]["status"] == "Fail"],
                    "evaluated_weight_percent": round(sum(weights[key] for key in specs if specs[key]["evaluable"]), 6),
                    "notes": notes},
    }


def _project(point, origin, endpoint):
    axis = endpoint - origin
    length_squared = np.dot(axis, axis)
    if length_squared <= 1e-18:
        return point.copy()
    parameter = np.clip(np.dot(point - origin, axis) / length_squared, 0.05, 0.95)
    return origin + parameter * axis


def correct_plank_pose_from_user(keypoints, keypoint_scores=None, assessment=None, config=None, fps=None):
    """Return a selective visual guide anchored to the user's shoulder and ankle.

    Projection may change apparent segment lengths. This is an illustration,
    not a physically constrained reconstruction. Missing/unflagged joints stay
    unchanged. The opposite side is never used to replace selected-side joints.
    """
    if config is None and assessment is not None:
        config = PlankAssessmentConfig(**assessment.get("metadata", {}).get("config", {}))
    cfg = config or PlankAssessmentConfig()
    if fps is None:
        fps = assessment.get("metadata", {}).get("fps", 30.0) if assessment else 30.0
    points, scores = _coerce_keypoints(keypoints, keypoint_scores)
    # Reassess coordinates to avoid using stale per-frame evidence.
    evidence = analyze_plank(points, scores, fps, cfg)
    fps = evidence["metadata"]["fps"]
    side = evidence["metadata"]["selected_side"]
    candidate = points.copy()
    applied = set()
    if side is not None:
        s, e, w, h, k, a, ear = (COCO[f"{side}_{name}"] for name in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "ear"))
        for i, frame in enumerate(evidence["frames"]):
            p, q, specs = points[i], candidate[i], frame["specs"]

            def bad(key):
                return specs[key]["status"] in ("Warning", "Fail")

            def valid(*indices):
                return all(scores[i, j] >= cfg.keypoint_conf and scores[i, j] > 0 for j in indices)

            if valid(s, h, a):
                axis = _unit(p[a] - p[s])
                if axis is not None:
                    for key in ("SPEC-04", "SPEC-03", "SPEC-07", "SPEC-09"):
                        if bad(key):
                            q[h] = _project(p[h], p[s], p[a])
                            applied.add(key)
            if valid(h, k, a):
                knee_angle = _angle(q[h] - q[k], q[a] - q[k])
                if bad("SPEC-05") or (not np.array_equal(q[h], p[h]) and knee_angle is not None and knee_angle < cfg.knee_pass_deg):
                    q[k] = _project(p[k], q[h], q[a])
                    applied.add("SPEC-05")
            if bad("SPEC-01") and valid(s, e):
                q[e, 0] = p[s, 0]
                if valid(w):
                    q[w] += q[e] - p[e]
                applied.add("SPEC-01")
            if valid(s, e, w):
                angle = _angle(q[s] - q[e], q[w] - q[e])
                if bad("SPEC-02") or (bad("SPEC-01") and angle is not None and not cfg.elbow_pass_min_deg <= angle <= cfg.elbow_pass_max_deg):
                    upper = _unit(q[s] - q[e])
                    length = np.linalg.norm(q[w] - q[e])
                    if upper is not None and length > 1e-9:
                        normal = np.array([-upper[1], upper[0]])
                        turn = np.sign(np.dot(q[w] - q[e], normal)) or np.sign(np.dot(q[s] - q[a], normal)) or 1
                        q[w] = q[e] + turn * normal * length
                        applied.add("SPEC-02")
            if bad("SPEC-06"):
                source = specs["SPEC-06"].get("source")
                if source == f"{side}_ear":
                    origin, axis, head = q[s], _unit(q[s] - q[h]), p[ear]
                    indices = [COCO[f"{side}_{part}"] for part in ("ear", "eye")] + [0]
                else:
                    origin, axis, head = (q[5] + q[6]) / 2, _unit((q[5] + q[6] - q[11] - q[12]) / 2), p[0]
                    indices = list(range(5))
                vector = head - origin
                if axis is not None and np.linalg.norm(vector) > 1e-9:
                    delta = np.arctan2(axis[1], axis[0]) - np.arctan2(vector[1], vector[0])
                    rotation = np.array([[np.cos(delta), -np.sin(delta)], [np.sin(delta), np.cos(delta)]])
                    for joint in indices:
                        if valid(joint):
                            q[joint] = origin + rotation @ (p[joint] - origin)
                    applied.add("SPEC-06")
    offsets = np.zeros_like(points)
    finite = np.isfinite(points) & np.isfinite(candidate)
    np.subtract(candidate, points, out=offsets, where=finite)
    offsets *= cfg.correction_strength
    allowed = np.isfinite(offsets).all(axis=2) & (np.linalg.norm(offsets, axis=2) > 1e-9)
    offsets[~allowed] = 0
    # Filter only correction offsets; keep zero-correction frames exactly intact.
    limited = np.zeros_like(offsets)
    alpha = 1 - np.exp(-2 * np.pi * cfg.correction_cutoff_hz / fps)
    previous = np.zeros((17, 2))
    for i in range(len(points)):
        previous = np.where(allowed[i, :, None], alpha * offsets[i] + (1 - alpha) * previous, 0)
        limited[i] = previous
    lengths = []
    if side is not None:
        s, a = COCO[f"{side}_shoulder"], COCO[f"{side}_ankle"]
        valid = (scores[:, s] >= cfg.keypoint_conf) & (scores[:, a] >= cfg.keypoint_conf) & (scores[:, s] > 0) & (scores[:, a] > 0)
        lengths = np.linalg.norm(points[valid, a] - points[valid, s], axis=1)
        lengths = lengths[np.isfinite(lengths) & (lengths > 1e-9)]
    max_step = cfg.max_correction_step_body_ratio * float(np.median(lengths)) if len(lengths) else 0.0
    if max_step > 0 and len(points) > 1:
        for indices in (range(len(points)), range(len(points) - 1, -1, -1)):
            previous = np.zeros((17, 2))
            for i in indices:
                delta = limited[i] - previous
                scale = np.minimum(1., max_step / np.maximum(np.linalg.norm(delta, axis=1), 1e-12))
                limited[i] = np.where(allowed[i, :, None], previous + delta * scale[:, None], 0)
                previous = limited[i]
    elif len(points) == 1:
        limited = offsets
    corrected = points + limited
    if side is not None:
        groups = {"SPEC-01": [e], "SPEC-02": [w], "SPEC-03": [h], "SPEC-04": [h],
                  "SPEC-05": [k], "SPEC-06": list(range(5)), "SPEC-07": [h], "SPEC-09": [h]}
        applied = {key for key in applied if np.any(limited[:, groups[key]])}
    # JSON cannot represent NaN: missing input coordinates become null, confidence=0.
    serializable = corrected.astype(object)
    serializable[~np.isfinite(corrected)] = None
    after = analyze_plank(corrected, scores, fps, cfg)
    return {"keypoints": serializable.tolist(), "confidence": scores.tolist(),
            "fps": float(fps), "selected_side": side,
            "corrections_applied": sorted(applied) if np.any(limited) else [],
            "max_step": max_step, "method": "selective_filtered_plank_projection",
            "corrected_assessment": after,
            "remaining_violations": [key for key in PRIORITY if after["specs"][key]["status"] in ("Warning", "Fail")],
            "limitations": ["Visual reference only; projection may alter apparent bone lengths.",
                            "Filtering and movement limits can leave residual violations; consult corrected_assessment."]}


analyze_forearm_plank = analyze_plank
estimate_plank = analyze_plank
correct_forearm_plank_pose_from_user = correct_plank_pose_from_user


def analyze_video(video_path, pose_model_path="yolo26x-pose.pt", device=None,
                  pose_conf=0.35, keypoint_conf=0.30, config=None,
                  include_corrected_pose=False, max_frames=None):
    # Shared extractor retains face joints needed by SPEC-06/08; no model loads
    # or OpenCV imports are needed for array-based assessment.
    from estimate_Standing_Overhead_Side_Bend import extract_video_keypoints

    cfg = config or PlankAssessmentConfig(keypoint_conf=keypoint_conf)
    points, scores, fps, count = extract_video_keypoints(
        video_path, pose_model_path, device, pose_conf, cfg.keypoint_conf, max_frames)
    result = analyze_plank(points, scores, fps, cfg)
    result["metadata"].update(video_path=str(video_path), pose_model_path=str(pose_model_path), source_frame_count=count)
    if include_corrected_pose:
        result["corrected_pose"] = correct_plank_pose_from_user(points, scores, result, cfg)
    return result


def _main():
    parser = argparse.ArgumentParser(description="Assess/correct a side-view forearm plank video or COCO-17 NPZ/JSON/PKL.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--pose-model", default="yolo26x-pose.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--keypoint-conf", type=float, default=0.30)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--video-name", default=None, help="Select an annotation in a trusted skeleton PKL.")
    parser.add_argument("--no-temporal", action="store_true")
    parser.add_argument("--corrected-pose", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = PlankAssessmentConfig(keypoint_conf=args.keypoint_conf, enable_temporal=not args.no_temporal)
    if args.input.suffix.lower() in (".npz", ".json", ".pkl", ".pickle"):
        if args.input.suffix.lower() == ".npz":
            with np.load(args.input, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
        elif args.input.suffix.lower() == ".json":
            data = json.loads(args.input.read_text(encoding="utf-8"))
        else:
            # Match the existing squat/side-bend annotation format. Pickle is
            # executable input and should only be used for trusted local files.
            from backend.estimate_algorithm import _load_annotation
            data = _load_annotation(args.input, args.video_name)
        points = data["keypoint"]
        scores = data.get("keypoint_score")
        result = analyze_plank(points, scores, args.fps, cfg)
        if args.corrected_pose:
            result["corrected_pose"] = correct_plank_pose_from_user(points, scores, result, cfg)
    else:
        result = analyze_video(args.input, args.pose_model, args.device, config=cfg,
                               include_corrected_pose=args.corrected_pose, max_frames=args.max_frames)
    output = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    _main()
