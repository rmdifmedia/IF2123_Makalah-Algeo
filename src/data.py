from pathlib import Path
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

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "Dataset" / "dataset.csv"
)

def clean_data(df):
    """
    Membersihkan dataset dan memastikan tidak ada data yang kosong. 
    Genre lagu yang sama akan digabung menjadi suatu list.
    """
    df = df.copy()
    required_columns = ( IDENTITY_COLUMNS + FEATURE_COLUMNS +["track_genre"])
    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Kolom berikut tidak ditemukan: {missing_columns}")

    # Hapus baris yang tidak memiliki track_id.
    df = df.dropna(subset=["track_id"])
    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Hapus lagu yang memiliki fitur audio kosong.
    df = df.dropna(subset=FEATURE_COLUMNS)
    feature_counts = (df.groupby("track_id")[FEATURE_COLUMNS].nunique())

    conflicting_tracks = feature_counts[feature_counts.gt(1).any(axis=1)]

    if not conflicting_tracks.empty:
        raise ValueError("Ada track_id yang memiliki nilai fitur audio berbeda.")

    # Fungsi untuk mengambil nilai pertama yang tidak kosong.
    def first_valid(series):
        valid_values = series.dropna()

        if valid_values.empty:
            return "Unknown"

        return valid_values.iloc[0]

    # Gabungkan baris-baris yang memiliki track_id sama.
    aggregation_rules = {
        "track_name": first_valid,
        "artists": first_valid,
        "album_name": first_valid,
    }

    # Untuk setiap fitur audio, ambil satu nilai.
    for column in FEATURE_COLUMNS:
        aggregation_rules[column] = "first"

    # Simpan semua genre unik dari setiap lagu.
    aggregation_rules["track_genre"] = (
        lambda genres: sorted(set(genres.dropna()))
    )

    cleaned_df = (
        df.groupby("track_id", as_index=False)
        .agg(aggregation_rules)
        .rename(columns={"track_genre": "track_genres"})
    )

    # Atur urutan kolom agar lebih mudah dibaca.
    cleaned_df = cleaned_df[
        IDENTITY_COLUMNS + ["track_genres"] + FEATURE_COLUMNS
    ]

    return cleaned_df

def load_dataset(path=None):
    """
    Membaca CSV dari komputer, lalu membersihkannya.
    """

    if path is None:
        path = DEFAULT_DATASET_PATH

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {path}")

    # Baca file CSV menjadi DataFrame.
    raw_df = pd.read_csv(path)

    # Bersihkan dataset.
    cleaned_df = clean_data(raw_df)

    return cleaned_df


def get_feature_matrix(df):
    """
    Mengambil sembilan fitur audio dan mengubahnya
    menjadi NumPy array berbentuk matriks.
    """

    return df[FEATURE_COLUMNS].to_numpy(dtype=float)