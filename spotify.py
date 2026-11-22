import os

import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyClientCredentials

load_dotenv()

# hsemotion gives one of these 8 labels
MOOD_GENRES = {
    "Happiness": ["pop", "dance", "happy"],
    "Sadness": ["acoustic", "sad", "piano"],
    "Anger": ["rock", "metal", "hard-rock"],
    "Fear": ["ambient", "chill", "classical"],
    "Surprise": ["edm", "electronic", "party"],
    "Disgust": ["punk", "grunge", "alt-rock"],
    "Contempt": ["hip-hop", "rap", "trap"],
    "Neutral": ["indie", "lo-fi", "jazz"],
}

_sp = None


def get_client():
    global _sp
    if _sp is None:
        auth = SpotifyClientCredentials(
            client_id=os.getenv("SPOTIFY_CLIENT_ID"),
            client_secret=os.getenv("SPOTIFY_CLIENT_SECRET"),
        )
        _sp = spotipy.Spotify(auth_manager=auth)
    return _sp


def get_tracks(mood, limit=8):
    genres = MOOD_GENRES.get(mood, MOOD_GENRES["Neutral"])
    sp = get_client()
    tracks = []
    for genre in genres:
        res = sp.search(q=f'genre:"{genre}"', type="track", limit=limit)
        for t in res["tracks"]["items"]:
            tracks.append({
                "id": t["id"],
                "name": t["name"],
                "artist": ", ".join(a["name"] for a in t["artists"]),
                "image": t["album"]["images"][0]["url"] if t["album"]["images"] else None,
                "url": t["external_urls"]["spotify"],
            })
    return tracks[:limit]


if __name__ == "__main__":
    for t in get_tracks("Happiness"):
        print(f"{t['name']} - {t['artist']}")
