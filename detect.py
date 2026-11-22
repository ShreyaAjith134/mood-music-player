import cv2
import numpy as np
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

_fer = None
_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def get_recognizer():
    # load the model lazily, it takes a couple of seconds
    global _fer
    if _fer is None:
        _fer = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
    return _fer


def find_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return _face_cascade.detectMultiScale(gray, 1.1, 4)


def detect_emotion(frame):
    """Returns (emotion, confidence) for the biggest face in a BGR frame, or None if no face."""
    faces = find_faces(frame)
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_img = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
    emotion, scores = get_recognizer().predict_emotions(face_img, logits=False)
    return emotion, float(np.max(scores))


def main():
    print("Press SPACE to detect your mood, Q to quit")
    cam = cv2.VideoCapture(0)

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        for (x, y, w, h) in find_faces(frame):
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        cv2.imshow("Mood Detector", frame)
        key = cv2.waitKey(1)

        if key == 32:
            result = detect_emotion(frame)
            if result:
                print(f"\nDetected mood: {result[0]} ({result[1]:.0%})")
            else:
                print("No face detected!")
        elif key == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
