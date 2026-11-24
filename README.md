# mood-music-player

A little web app that looks at your face through the webcam, guesses your mood, and plays Spotify songs to match.

- **Emotion detection:** OpenCV (face detection) + [HSEmotion](https://github.com/HSE-asavchenko/face-emotion-recognition) ONNX model
- **Music:** Spotify Web API via spotipy
- **Backend:** Flask
- **Frontend:** plain HTML/CSS/JS

## Moods

| Mood | Genres |
|---|---|
| 😄 Happiness | pop, dance, happy |
| 😢 Sadness | acoustic, sad, piano |
| 😠 Anger | rock, metal, hard-rock |
| 😨 Fear | ambient, chill, classical |
| 😲 Surprise | edm, electronic, party |
| 🤢 Disgust | punk, grunge, alt-rock |
| 😒 Contempt | hip-hop, rap, trap |
| 😐 Neutral | indie, lo-fi, jazz |

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # mac/linux: source venv/bin/activate
pip install -r requirements.txt
```

Create a Spotify app at https://developer.spotify.com/dashboard, then copy `.env.example` to `.env` and fill in the client ID and secret.

## Run

```bash
python app.py
```

Open http://127.0.0.1:5000, allow camera access and click **Detect my mood**.

The emotion model is downloaded automatically the first time it runs.

You can also try detection on its own with `python detect.py` (SPACE to detect, Q to quit).
