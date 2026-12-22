from pathlib import Path
import os
import pandas as pd

FEATURE_COLUMNS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

IDENTITY_COLUMNS = [
    "track_id",
    "track_name",
    "artists",
    "album_name",
]

DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),"..", "Dataset", "dataset.csv")

def load_data(csv_path=DEFAULT_CSV, verbose=True):
    """
    Membaca dataset csv lalu membersihkannnnya (membuang kolom duplikat, dsb)
    """
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])

    missing = [c for c in FEATURE_COLUMNS + IDENTITY_COLUMNS + ["track_genre"] if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom tidak ditemukan di CSV: {missing}")

    stats = {"raw": len(df)}
    df = df.dropna(subset=FEATURE_COLUMNS + IDENTITY_COLUMNS)
    stats["after_dropna"] = len(df)

    df = df[df["tempo"] > 0]
    stats["after_bad"] = len(df)

    key = ["track_name", "artists"]
    genre_map = (df.groupby(key)["track_genre"].agg(lambda s: tuple(sorted(set(s)))).rename("genres").reset_index())

    df = df.drop_duplicates(subset=key, keep="first")
    df = df.merge(genre_map, on=key, how="left").reset_index(drop=True)
    stats["unique"] = len(df)
    stats["n_genres"] = len({g for gs in df["genres"] for g in gs})

    if verbose:
        print(f"[data] {stats['raw']} baris awal "
              f"-> {stats['after_dropna']} (tanpa NaN) "
              f"-> {stats['after_bad']} (tanpa tempo=0) "
              f"-> {stats['unique']} lagu unik")
    df.attrs["stats"] = stats
    return df