import os
import random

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
    tracks, seen = [], set()
    for genre in genres:
        # random offset so the same mood doesn't always give the same songs
        res = sp.search(q=f'genre:"{genre}"', type="track", limit=10, offset=random.randint(0, 50))
        for t in res["tracks"]["items"]:
            if t["id"] in seen:
                continue
            seen.add(t["id"])
            tracks.append({
                "id": t["id"],
                "name": t["name"],
                "artist": ", ".join(a["name"] for a in t["artists"]),
                "image": t["album"]["images"][0]["url"] if t["album"]["images"] else None,
                "url": t["external_urls"]["spotify"],
            })
    random.shuffle(tracks)
    return tracks[:limit]

if __name__ == "__main__":
    for t in get_tracks("Happiness"):
        print(f"{t['name']} - {t['artist']}")
