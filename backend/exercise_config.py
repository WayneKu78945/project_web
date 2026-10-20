"""Exercise routing shared by the HTTP API and inference pipeline."""

EXERCISES = {
    "squat": {
        "checkpoint": "motion_detect_model.pth",
        "label_names": ("low", "mid", "high"),
        "class_to_ts": (22.80, 35.67, 45.58),
    },
    "side_bend": {
        "checkpoint": "side_bend_model.pth",
        # User-selected mapping: use the same class representatives as squat.
        "label_names": ("low", "mid", "high"),
        "class_to_ts": (22.80, 35.67, 45.58),
    },
    "plank": {
        # Plank currently uses geometric assessment without an STGCN classifier.
        "checkpoint": None,
        "label_names": None,
        "class_to_ts": None,
    },
}


def normalize_exercise(exercise="squat"):
    normalized = str(exercise).strip().lower()
    if normalized == "side_stretch":
        normalized = "side_bend"
    if normalized not in EXERCISES:
        raise ValueError("Unknown exercise. Use squat, side_bend or plank.")
    return normalized
