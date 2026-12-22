import numpy as np

def cosine_scores(u, S):
    """cos(theta) antara vektor u dan setiap baris S."""
    u = np.asarray(u, dtype=float)
    S = np.asarray(S, dtype=float)
    denom = np.linalg.norm(S, axis=1) * np.linalg.norm(u)
    denom = np.where(denom == 0, 1e-12, denom)   # hindari bagi nol
    return (S @ u) / denom

def euclidean_distances(u, S):
    """||u - s|| untuk setiap baris S."""
    return np.linalg.norm(np.asarray(S, dtype=float) - np.asarray(u, dtype=float), axis=1)

def score(u, S, metric="cosine"):
    """Skor semakin besar maka semakin cocok."""
    if metric == "cosine":
        return cosine_scores(u, S)
    if metric == "euclid":
        return -euclidean_distances(u, S)
    raise ValueError("metric harus cosine atua euclid")

def top_n(scores, n=10, exclude=None):
    """Indeks n skor tertinggi, dengan indeks di `exclude` dilewati."""
    scores = np.asarray(scores, dtype=float).copy()
    if exclude is not None and len(exclude) > 0:
        scores[np.asarray(exclude, dtype=int)] = -np.inf
    order = np.argsort(-scores, kind="stable")
    return order[:n]