from collections import defaultdict

import numpy as np

import similarity as sim
from data import FEATURE_COLUMNS
from pca import PCA, Standardizer

class Recommender:
    def __init__(self, df, features=FEATURE_COLUMNS, standardize=True):
        self.df = df.reset_index(drop=True)
        self.features = list(features)

        X = self.df[self.features].to_numpy(dtype=float)
        if standardize:
            self.standardizer = Standardizer().fit(X)
            X = self.standardizer.transform(X)
        else:
            self.standardizer = None
        self.X_ = X
        self.pca = PCA().fit(self.X_)
        self.Z_ = self.pca.transform(self.X_)

    def space(self, k=None):
        return self.X_ if k is None else self.Z_[:, :k]

    def taste_vector(self, liked_idx, k=None):
        """Centroid lagu yang disukai (persamaan 3)."""
        return self.space(k)[np.asarray(liked_idx, dtype=int)].mean(axis=0)

    def recommend(self, liked_idx, n=10, metric="cosine", k=None, excluded=None):
        """Kembalikan (indeks lagu, skor) top-n. Lagu yang disukai tidak ikut."""
        liked_idx = np.asarray(liked_idx, dtype=int)
        S = self.space(k)
        u = S[liked_idx].mean(axis=0)
        scores = sim.score(u, S, metric)
        skip = liked_idx if excluded is None else np.unique(np.concatenate([liked_idx, excluded]))
        idx = sim.top_n(scores, n, exclude=skip)
        return idx, scores[idx]

    def table(self, idx, scores):
        """DataFrame untuk ditampilkan"""
        out = self.df.loc[idx, ["track_name", "artists"]].copy()
        if "track_genre" in self.df.columns:
            out["track_genre"] = self.df.loc[idx, "track_genre"].values
        out["score"] = np.round(scores, 4)
        return out.reset_index(drop=True)

    def daily_mixes(self, liked_idx, n=10, metric="cosine", k=None, min_size=3, max_mixes=4, center="catalog"):
        """Bagi lagu favorit berdasarkan tanda 2 komponen utama pertama, lalu buat satu palylist per kelompok"""
        liked_idx = np.asarray(liked_idx, dtype=int)
        coords = self.Z_[liked_idx, :2] #PC1 dan PC2 tiap lagu favorit
        # center='catalog': tanda dihitung terhadap rata-rata SEMUA lagu (titik 0)
        # center='user'   : tanda dihitung terhadap rata-rata lagu favorit user sendiri
        if center == "user":
            coords = coords - coords.mean(axis=0)
        groups = defaultdict(list)
        for pos, (a,b) in enumerate(coords):
            groups[(a >= 0, b>= 0)].append(liked_idx[pos])

        big = sorted(groups.values(), key=len, reverse=True)
        big = [g for g in big if len(g) >= min_size][:max_mixes]

        mixes = []
        for g in big:
            idx, sc = self.recommend(g, n=n, metric=metric, k=k, excluded=liked_idx)
            mixes.append({"members": np.array(g), "idx":idx, "scores":sc})

        return mixes

    def axis_summary(self, top_features=3, n_axes=3):
        """Fitur dengan bobot terbesar di tiap sumbu utama (untuk perintah `explain`)."""
        rows = []
        for j in range(min(n_axes, len(self.features))):
            v = self.pca.components_[:, j]
            order = np.argsort(-np.abs(v))[:top_features]
            rows.append({"axis": f"PC{j + 1}", "variance_%": round(float(100 * self.pca.explained_variance_ratio_[j]), 1),"top_features": [(self.features[i], round(float(v[i]), 2)) for i in order],})

        return rows