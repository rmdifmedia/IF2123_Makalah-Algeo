import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as SkPCA

import similarity as sim
from data import FEATURE_COLUMNS
from pca import PCA, Standardizer
from recommender import Recommender

rng = np.random.default_rng(0)
m, n = 3000, len(FEATURE_COLUMNS)

# data sintetis: fitur saling berkorelasi + skala sangat beda (seperti tempo)
A = rng.normal(size=(n, n))
X = rng.normal(size=(m, n)) @ A * np.linspace(0.5, 3, n) + np.linspace(0, 100, n)
df = pd.DataFrame(X, columns=FEATURE_COLUMNS)
df["track_id"] = [f"id{i}" for i in range(m)]
df["track_name"] = [f"song {i}" for i in range(m)]
df["artists"] = "artist"
df["track_genre"] = rng.choice(["pop", "rock", "jazz"], size=m)

# 1. PCA buatan sendiri == scikit-learn
Z_std = Standardizer().fit_transform(X)
mine = PCA().fit(Z_std)
sk = SkPCA().fit(Z_std)
assert np.allclose(mine.eigenvalues_, sk.explained_variance_), "eigenvalue beda"
assert np.allclose(np.abs(mine.components_.T), np.abs(sk.components_), atol=1e-6), "vektor eigen beda"
print("1. PCA sama dengan scikit-learn  OK")

# 2. jumlah variansi = 1, dan trace(C) = jumlah eigenvalue
assert np.isclose(mine.explained_variance_ratio_.sum(), 1.0)
assert np.isclose(np.trace(mine.covariance_), mine.eigenvalues_.sum())
print("2. variansi total konsisten       OK")

# 3. k = n hanyalah rotasi -> ranking identik dengan tanpa PCA
rec = Recommender(df)
liked = rng.choice(m, 20, replace=False)
for metric in ("cosine", "euclid"):
    a, _ = rec.recommend(liked, n=10, metric=metric, k=None)
    b, _ = rec.recommend(liked, n=10, metric=metric, k=n)
    assert list(a) == list(b), f"k=n beda dari tanpa PCA ({metric})"
print("3. k = n identik dengan tanpa PCA OK")

# 4. persamaan (6): untuk vektor satuan, urutan cosine == urutan Euclidean
S = rng.normal(size=(500, 5)); S /= np.linalg.norm(S, axis=1, keepdims=True)
u = S[:10].mean(axis=0); u /= np.linalg.norm(u)
c = list(np.argsort(-sim.cosine_scores(u, S)))
e = list(np.argsort(sim.euclidean_distances(u, S)))
assert c == e
print("4. cosine & Euclid searah (unit)  OK")

# 5. lagu favorit tidak muncul di rekomendasi, tidak ada duplikat
idx, sc = rec.recommend(liked, n=10, metric="cosine", k=3)
assert not set(idx) & set(liked) and len(set(idx)) == 10
print("5. rekomendasi valid              OK")

# 6. Daily Mix jalan
mixes = rec.daily_mixes(liked, n=5, k=3, min_size=2)
print(f"6. Daily Mix: {len(mixes)} mix terbentuk")
print("\nContoh playlist:\n", rec.table(idx, sc).head(3).to_string(index=False))
print("\nRingkasan sumbu:", rec.axis_summary(n_axes=2))
print("k untuk 90% variansi:", rec.pca.choose_k(0.90))