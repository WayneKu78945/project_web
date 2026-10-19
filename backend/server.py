from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

try:
    from .exercise_config import normalize_exercise
except ImportError:
    from exercise_config import normalize_exercise

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v"}

app = Flask(__name__, static_folder=BASE_DIR / "web", static_url_path="/")
CORS(app)

UPLOAD_FOLDER.mkdir(exist_ok=True)


def _save_request_video(allowed_extensions=None):
    if "video" not in request.files:
        return None, (jsonify({"message": "No video file received."}), 400)

    video = request.files["video"]
    if video.filename == "":
        return None, (jsonify({"message": "No selected file."}), 400)

    original_name = secure_filename(video.filename)
    extension = Path(original_name).suffix.lower()
    allowed_extensions = allowed_extensions or VIDEO_EXTENSIONS

    if extension not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        return None, (jsonify({"message": f"Only {allowed} files are accepted."}), 400)

    save_name = f"{Path(original_name).stem}_{uuid4().hex}{extension}"
    save_path = UPLOAD_FOLDER / save_name
    video.save(save_path)

    return (save_path, save_name), None


def _predict_saved_video(save_path, save_name, success_message, failure_message, exercise):
    model_size = request.form.get("model_size", "large")
    temporary_paths = {save_path}
    if save_path.suffix.lower() != ".mp4":
        # ffmpeg may leave a partial output even when conversion fails.
        temporary_paths.add(save_path.with_suffix(".mp4"))

    try:
        if __package__:
            from .motion_inference import predict_video_score
        else:
            from motion_inference import predict_video_score

        prediction_path = _convert_to_mp4_if_needed(save_path)
        temporary_paths.add(prediction_path)
        prediction = predict_video_score(
            prediction_path, model_size=model_size, exercise=exercise
        )
    except Exception as exc:
        return jsonify(
            {
                "message": failure_message,
                "filename": save_name,
                "error": str(exc),
            }
        ), 500
    finally:
        for temporary_path in temporary_paths:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as exc:
                app.logger.warning(
                    "Unable to delete temporary video %s: %s",
                    temporary_path,
                    exc,
                )

    return jsonify(
        {
            "message": success_message,
            "filename": save_name,
            **prediction,
        }
    )


def _convert_to_mp4_if_needed(video_path):
    if video_path.suffix.lower() == ".mp4":
        return video_path

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        fallback = Path(r"C:\ffmpeg\ffmpeg.exe")
        if fallback.exists():
            ffmpeg_path = str(fallback)

    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg was not found, so the recorded video cannot be converted to mp4.")

    converted_path = video_path.with_suffix(".mp4")
    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(video_path),
        "-an",
        "-vf",
        "fps=30",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(converted_path),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError("ffmpeg failed to convert recorded video: " + result.stderr[-1000:])

    return converted_path


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/upload", methods=["POST"])
def upload_video():
    try:
        exercise = normalize_exercise(request.form.get("exercise", "squat"))
    except ValueError as exc:
        return jsonify({"message": str(exc)}), 400
    saved_video, error_response = _save_request_video({".mp4"})
    if error_response:
        return error_response

    save_path, save_name = saved_video
    return _predict_saved_video(
        save_path,
        save_name,
        "Upload and inference succeeded.",
        "Upload succeeded, but model inference failed.",
        exercise,
    )


@app.route("/real-time-estimate", methods=["POST"])
def real_time_estimate():
    try:
        exercise = normalize_exercise(request.form.get("exercise", "squat"))
    except ValueError as exc:
        return jsonify({"message": str(exc)}), 400
    saved_video, error_response = _save_request_video(VIDEO_EXTENSIONS)
    if error_response:
        return error_response

    save_path, save_name = saved_video
    return _predict_saved_video(
        save_path,
        save_name,
        "Real-time clip inference succeeded.",
        "Real-time clip was received, but model inference failed.",
        exercise,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
