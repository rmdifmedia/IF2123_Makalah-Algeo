import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as SkPCA

import similarity as sim
from data import FEATURE_COLUMNS, load_data
from pca import PCA, Standardizer
from recommender import Recommender

rng = np.random.default_rng(0)
gagal = []

def check(nama, lulus, detail):
    print(f"[{'LULUS' if lulus else 'GAAGAL'}] {nama}\n {detail}")
    if not lulus:
        gagal.append(nama)

songs = load_data()
rec = Recommender(songs)
X, pca = rec.X_, rec.pca
m, n = X.shape
print(f"\nData: {m} lagu x {n} fitur\n")

# PCA buatan sendiri vs scikit-learn
sk = SkPCA().fit(X)
d_val = np.max(np.abs(pca.eigenvalues_ - sk.explained_variance_))
d_vec = np.max(np.abs(np.abs(pca.components_.T) - np.abs(sk.components_)))
check("PCA sama dengan scikit-learn", d_val < 1e-8 and d_vec <1e-6, f"Selisih eigenvalue terbesar = {d_val:.1e}, selisih vektor eigen terbesar = {d_vec:.1e}")

# Persamaan eigen C v = lambda v benar-benar terpenuhi
C = pca.covariance_
resid = max(np.linalg.norm(C @ pca.components_[:, j] - pca.eigenvalues_[j]*pca.components_[:, j]) for j in range(n))
check("C v = lambda v untuk semua vektor eigen", resid < 1e-8, f"residual terbesar = {resid:.1e} (harus mendektai 0)")

# Vektor eigen saling ortogonal
W = pca.components_
err = np.max(np.abs(W.T @ W - np.eye(n)))
check(" Vektor eigen saling tegak lurus dan panjangnnya 1", err < 1e-10, f"Selisih W^T W dengan matriks identitas = {err:.1e}")

# Variansi total 
tr, sm = np.trace(C), pca.eigenvalues_.sum()
check(" Total variansi: trace(C) = jumlah eigenvalue", np.isclose(tr, sm), f"trace(C) = {tr:.4f}, jumlah eigenvalue = {sm:.4f} (data distandardisasi, jadi = {n})")

# k = n hanya rotasi -> ranking sama dengan tanpa PCA 
sama = {"cosine": 0, "euclid": 0}
U = 20
for _ in range(U):
    liked = rng.choice(m, 30, replace=False)
    for metric in sama:
        a, _ = rec.recommend(liked, n=10, metric=metric, k=None)
        b, _ = rec.recommend(liked, n=10, metric=metric, k=n)
        sama[metric] += int(set(a) == set(b))
check("PCA dengan k = n tidak mengubah hasil rekomendasi",all(v == U for v in sama.values()), f"top-10 identik pada {sama['cosine']}/{U} user (cosine) dan {sama['euclid']}/{U} user (euclid)")

# vektor satuan -> cosine dan Euclid searah 
S = X / np.linalg.norm(X, axis=1, keepdims=True)
beda = 0
for _ in range(U):
    liked = rng.choice(m, 30, replace=False)
    u = S[liked].mean(axis=0)
    u = u / np.linalg.norm(u)
    a = set(np.argsort(-sim.cosine_scores(u, S))[:10])
    b = set(np.argsort(sim.euclidean_distances(u, S))[:10])
    beda += int(a != b)
check(" Untuk vektor satuan, urutan cosine = urutan Euclid ", beda == 0, f"top-10 berbeda pada {beda}/{U} user (harus 0)")

# Rekomendasi valid 
liked = rng.choice(m, 30, replace=False)
idx, sc = rec.recommend(liked, n=10, metric="cosine", k=3)
bocor = len(set(idx) & set(liked))
check("Lagu favorit tidak ikut direkomendasikan, tanpa duplikat", bocor == 0 and len(set(idx)) == 10, f"lagu favorit yang bocor ke top-10 = {bocor}, lagu unik di top-10 = {len(set(idx))}")

# Standardisasi 
mean_max = np.max(np.abs(X.mean(axis=0)))
std_err = np.max(np.abs(X.std(axis=0, ddof=1) - 1))
check(" Setelah standardisasi: rata-rata 0 dan simpangan baku 1", mean_max < 1e-9 and std_err < 1e-9, f"|rata-rata| terbesar = {mean_max:.1e}, |std - 1| terbesar = {std_err:.1e}")

print("\n" + "=" * 60)
if gagal:
    print(f"ADA {len(gagal)} UJI GAGAL: {gagal}")
else:
    print("SEMUA UJI LULUS (8/8). Kode PCA dan kemiripan terbukti benar.")
