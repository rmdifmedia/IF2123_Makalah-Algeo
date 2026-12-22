import numpy as np

class Standardizer:
    """z = (x - mean) / std """

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0, ddof=1)
        self.std_ = np.where(std == 0, 1.0, std)
        return self
    
    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

class PCA:
    """Untuk melakukan PCA melalui matriks kovarians"""

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        m, n= X.shape

        # Mean Centering
        self._mean = X.mean(axis=0)
        Xc = X - self.mean_

        # Matriks Kovarians
        C = (Xc.T @ Xc)/ (m-1)

        # Nilai eigen dan Vektor Eigen
        eigval, eigvec = np.linalg.eigh(C)

        # mengurutkan dari eigenvalue terbesar ke terkecil
        order = np.argsort(eigval)[::-1]
        eigval = np.clip(eigval[order], 0.0, None) #buang angka yang terlalu besar/kecil
        eigvec = eigvec[:, order]

        idx = np.argmax(np.abs(eigvec), axis=0)
        signs = np.sign(eigvec[idx, np.arange(n)])
        signs[signs == 0] = 1.0
        eigvec = eigvec * signs

        self.covariance_ = C
        self.eigenvalues_ = eigenval
        self.components_ = eigvec
        return self

    @property
    def explained_variance_ratio_(self):
        return self.eigenvalues_ / self.eigenvalues_.sum()

    def transform(self, X, k=None):
        """z = W_k^T (x - mean). k=None -> pakai semua komponen."""
        X = np.asarray(X, dtype=float)
        W = self.components_ if k is None else self.components_[:, :k]
        return (X - self.mean_) @ W

    def fit_transform(self, X, k=None):
        return self.fit(X).transform(X, k)

    def choose_k(self, threshold=0.90):
        """k terkecil yang variansi kumulatifnya >= threshold."""
        cum = np.cumsum(self.explained_variance_ratio_)
        return int(np.searchsorted(cum, threshold) + 1)
