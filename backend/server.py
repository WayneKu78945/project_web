from pathlib import Path
from uuid import uuid4

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = BASE_DIR / "uploads"

app = Flask(__name__, static_folder=BASE_DIR / "web", static_url_path="/")
CORS(app)

UPLOAD_FOLDER.mkdir(exist_ok=True)


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"message": "No video file received."}), 400

    video = request.files["video"]
    if video.filename == "":
        return jsonify({"message": "No selected file."}), 400

    if not video.filename.lower().endswith(".mp4"):
        return jsonify({"message": "Only mp4 files are accepted."}), 400

    original_name = secure_filename(video.filename)
    save_name = f"{Path(original_name).stem}_{uuid4().hex}.mp4"
    save_path = UPLOAD_FOLDER / save_name
    video.save(save_path)
    model_size = request.form.get("model_size", "large")

    try:
        from motion_inference import predict_video_score

        prediction = predict_video_score(save_path, model_size=model_size)
    except Exception as exc:
        return jsonify(
            {
                "message": "Upload succeeded, but model inference failed.",
                "filename": save_name,
                "error": str(exc),
            }
        ), 500

    return jsonify(
        {
            "message": "Upload and inference succeeded.",
            "filename": save_name,
            **prediction,
        }
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
