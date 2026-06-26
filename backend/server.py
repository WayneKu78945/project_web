from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

app = Flask(__name__, static_folder=BASE_DIR / "web", static_url_path="/")
CORS(app)

UPLOAD_FOLDER = "uploads"

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route("/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"message": "沒有收到影片"}), 400

    video = request.files["video"]

    if video.filename == "":
        return jsonify({"message": "沒有選擇檔案"}), 400

    if not video.filename.endswith(".mp4"):
        return jsonify({"message": "只接受 mp4 檔案"}), 400

    save_path = os.path.join(UPLOAD_FOLDER, video.filename)
    video.save(save_path)

    return jsonify({
        "message": "上傳成功",
        "filename": video.filename
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
