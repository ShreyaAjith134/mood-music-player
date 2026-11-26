import base64

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from detect import detect_emotion
from spotify import get_tracks

app = Flask(__name__, static_folder="frontend", static_url_path="")


def decode_image(data_url):
    # browser sends "data:image/jpeg;base64,...."
    b64 = data_url.split(",", 1)[-1]
    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/detect", methods=["POST"])
def detect():
    data = request.get_json(silent=True) or {}
    try:
        frame = decode_image(data["image"])
    except (KeyError, ValueError, TypeError):
        frame = None
    if frame is None:
        return jsonify({"error": "Invalid image"}), 400

    result = detect_emotion(frame)
    if result is None:
        return jsonify({"error": "No face detected, try facing the camera with better lighting"}), 400
    emotion, confidence = result
    return jsonify({"emotion": emotion, "confidence": confidence})


@app.route("/recommend")
def recommend():
    mood = request.args.get("mood", "Neutral")
    try:
        tracks = get_tracks(mood)
    except Exception as e:
        app.logger.error("spotify error: %s", e)
        return jsonify({"error": "Couldn't reach Spotify. Check your .env credentials."}), 503
    return jsonify({"mood": mood, "tracks": tracks})


if __name__ == "__main__":
    app.run(debug=True)
