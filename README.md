# mood-music-player

detects your mood from the webcam and plays spotify songs that match it

uses opencv for face detection, [hsemotion](https://github.com/HSE-asavchenko/face-emotion-recognition) for the emotion model, flask for the backend and the spotify api for songs

## setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

make an app on the [spotify dashboard](https://developer.spotify.com/dashboard) and put the keys in a `.env` file (see `.env.example`)

## run

```
python app.py
```

go to http://127.0.0.1:5000 and click detect

`python detect.py` runs just the emotion detection in an opencv window (space = detect, q = quit)

## moods

- happiness - pop, dance
- sadness - acoustic, piano
- anger - rock, metal
- fear - ambient, classical
- surprise - edm, electronic
- disgust - punk, grunge
- contempt - hip hop, rap
- neutral - indie, lo-fi, jazz

## notes

- opencv 5 doesn't have the haar cascade anymore so it's pinned to 4.x
- the emotion model downloads itself the first time
