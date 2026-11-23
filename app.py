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
    frame = decode_image(request.json["image"])
    result = detect_emotion(frame)
    if result is None:
        return jsonify({"error": "No face detected"}), 400
    emotion, confidence = result
    return jsonify({"emotion": emotion, "confidence": confidence})


@app.route("/recommend")
def recommend():
    mood = request.args.get("mood", "Neutral")
    return jsonify({"mood": mood, "tracks": get_tracks(mood)})


if __name__ == "__main__":
    app.run(debug=True)
