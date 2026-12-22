"""Pencarian lagu berdasarkan judul (dan artis) yang diketik user."""
import difflib

import numpy as np


class SongFinder:
    def __init__(self, songs):
        self.songs = songs
        self.title = songs["track_name"].str.lower()
        self.artist = songs["artists"].str.lower()
        self.popularity = (songs["popularity"].to_numpy()
                           if "popularity" in songs.columns else np.zeros(len(songs)))
        self._names = sorted(set(self.title))        # untuk tebakan salah ketik

    def find(self, title, artist="", limit=5):
        """Kembalikan indeks kandidat (maks `limit`), paling populer dulu."""
        title, artist = title.strip().lower(), artist.strip().lower()
        if not title:
            return []

        # 1. judul mengandung teks yang diketik
        mask = self.title.str.contains(title, regex=False)

        # 2. tidak ada? coba tebak salah ketik (mis. "shape of yuo")
        if not mask.any():
            close = difflib.get_close_matches(title, self._names, n=3, cutoff=0.7)
            mask = self.title.isin(close)

        # 3. saring dengan nama artis kalau diisi
        if artist:
            filtered = mask & self.artist.str.contains(artist, regex=False)
            if filtered.any():
                mask = filtered
            else:
                return []                              # artis tidak cocok -> tidak ketemu

        idx = np.where(mask.to_numpy())[0]
        exact = (self.title.to_numpy()[idx] == title).astype(int)
        order = np.lexsort((-self.popularity[idx], -exact))   # exact dulu, lalu populer
        return idx[order][:limit]