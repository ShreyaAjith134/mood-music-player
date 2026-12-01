# mood-music-player

A small web app that looks at your face through the webcam, detects your mood, and plays Spotify songs to match it.

## How it works

1. The browser captures a frame from your webcam and sends it to the Flask backend.
2. OpenCV's Haar cascade finds the largest face in the frame.
3. The [HSEmotion](https://github.com/HSE-asavchenko/face-emotion-recognition) ONNX model (`enet_b0_8_best_afew`) classifies the face into one of eight emotions.
4. The detected mood is mapped to a set of genres, and the Spotify Web API (via spotipy) is searched for matching tracks.
5. The songs are shown next to the camera preview as embedded Spotify players.

## Tech stack

- **Emotion detection:** OpenCV (face detection) + HSEmotion ONNX model
- **Music:** Spotify Web API via spotipy
- **Backend:** Flask
- **Frontend:** plain HTML, CSS and JavaScript

## Project structure

```
app.py               Flask server and API routes
detect.py            Face and emotion detection (also runs standalone)
spotify.py           Mood-to-genre mapping and Spotify track search
frontend/index.html  Web page with webcam preview and song list
frontend/style.css   Styles
.env.example         Template for Spotify credentials
requirements.txt     Python dependencies
```

## Requirements

- Python 3.8 or newer (3.10+ recommended)
- A webcam
- A Spotify account (to create a developer app)

## Setup

1. Clone the repository and create a virtual environment:

   ```bash
   git clone https://github.com/ShreyaAjith134/mood-music-player.git
   cd mood-music-player
   python -m venv venv
   venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create an app on the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) and copy its client ID and client secret.

3. Copy `.env.example` to `.env` and fill in your credentials:

   ```
   SPOTIFY_CLIENT_ID=your_client_id
   SPOTIFY_CLIENT_SECRET=your_client_secret
   ```

## Usage

Start the server:

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser, allow camera access, and click **Detect my mood**.

To try emotion detection on its own in an OpenCV window, without the web app or Spotify:

```bash
python detect.py
```

Press **Space** to detect your mood and **Q** to quit.

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/detect` | Takes `{"image": "<base64 data URL>"}` and returns `{"emotion": ..., "confidence": ...}`. Returns `400` if no face is found. |
| `GET` | `/recommend?mood=<Mood>` | Returns `{"mood": ..., "tracks": [...]}` with up to 8 tracks. Returns `503` if Spotify fails. |

## Moods

| Mood | Genres |
|---|---|
| Happiness | pop, dance, happy |
| Sadness | acoustic, sad, piano |
| Anger | rock, metal, hard-rock |
| Fear | ambient, chill, classical |
| Surprise | edm, electronic, party |
| Disgust | punk, grunge, alt-rock |
| Contempt | hip-hop, rap, trap |
| Neutral | indie, lo-fi, jazz |

You can change the genres in `MOOD_GENRES` in `spotify.py`.

## Notes

- OpenCV is pinned below version 5 because the Haar cascade face detector was removed in OpenCV 5.
- The emotion model is downloaded automatically the first time it runs.
- Detection works best with good lighting and your face clearly in view.
