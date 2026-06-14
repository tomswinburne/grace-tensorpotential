"""Dependency-light unsupervised clustering (numpy/scipy only).

Provides a few non-linear unsupervised clustering models for gating the
mixture-of-experts POPS corrector, without pulling in scikit-learn:

* :func:`gmm`                 -- diagonal-covariance Gaussian mixture (soft, EM).
* :func:`spectral_clustering` -- kNN-graph spectral clustering (non-linear).
* :func:`correlation_ratio`   -- how well a labelling separates a target (eta^2).

``kmeans`` (the linear baseline) lives in :mod:`tensorpotential.calculator.pops`.
All routines return centroids in the *input* feature space so a fitted model can
gate out-of-sample points by nearest centroid (deployable cheaply).
"""

from __future__ import annotations

import numpy as np

from tensorpotential.calculator.pops import kmeans

__all__ = ["gmm", "spectral_clustering", "correlation_ratio", "cluster_centroids",
           "softmax_classifier", "softmax_predict", "silhouette_score",
           "select_n_clusters"]


def cluster_centroids(X, labels, n_clusters):
    """Mean feature vector per cluster (used for nearest-centroid gating)."""
    X = np.asarray(X, dtype=float)
    cen = np.zeros((n_clusters, X.shape[1]))
    for k in range(n_clusters):
        m = labels == k
        cen[k] = X[m].mean(axis=0) if m.any() else X.mean(axis=0)
    return cen


def gmm(X, n_clusters, n_iter=150, tol=1e-4, reg=1e-6, n_init=3, seed=0):
    """Diagonal-covariance Gaussian mixture via EM (soft, non-linear boundaries).

    Returns dict with ``labels``, ``means``, ``covs`` (diagonal), ``weights`` and
    ``centroids`` (== ``means``). Predict out-of-sample with :func:`gmm_predict`.
    """
    X = np.asarray(X, dtype=float)
    N, D = X.shape
    n_clusters = min(n_clusters, N)
    best = None

    for init in range(n_init):
        # k-means init (robust, standard for GMM) with per-cluster moments
        cen, lab0 = kmeans(X, n_clusters, seed=seed + init)
        means = cen.copy()
        covs = np.empty((n_clusters, D))
        weights = np.empty(n_clusters)
        for c in range(n_clusters):
            m = lab0 == c
            covs[c] = X[m].var(axis=0) + reg if m.any() else X.var(axis=0) + reg
            weights[c] = max(m.mean(), 1e-3)
        weights /= weights.sum()
        prev = -np.inf

        for _ in range(n_iter):
            # E-step: log p(x | k) for diagonal Gaussians
            diff2 = (X[:, None, :] - means[None]) ** 2          # (N,k,D)
            logp = -0.5 * (np.log(2 * np.pi * covs)[None] + diff2 / covs[None]).sum(2)
            logp += np.log(weights)[None]
            mmax = logp.max(1, keepdims=True)
            logZ = mmax + np.log(np.exp(logp - mmax).sum(1, keepdims=True))
            r = np.exp(logp - logZ)                             # responsibilities
            ll = float(logZ.sum())

            # M-step
            Nk = r.sum(0) + 1e-12
            weights = Nk / N
            means = (r.T @ X) / Nk[:, None]
            covs = (r.T @ (X ** 2)) / Nk[:, None] - means ** 2 + reg

            if abs(ll - prev) <= tol * (abs(prev) + 1e-12):
                break
            prev = ll

        if best is None or ll > best["ll"]:
            best = dict(ll=ll, means=means, covs=covs, weights=weights,
                        labels=r.argmax(1))

    best["centroids"] = best["means"]
    return best


def gmm_predict(model, X):
    """Hard assignment of new points to GMM components (argmax responsibility)."""
    X = np.asarray(X, dtype=float)
    means, covs, weights = model["means"], model["covs"], model["weights"]
    diff2 = (X[:, None, :] - means[None]) ** 2
    logp = -0.5 * (np.log(2 * np.pi * covs)[None] + diff2 / covs[None]).sum(2)
    logp += np.log(weights)[None]
    return logp.argmax(1)


def spectral_clustering(X, n_clusters, n_neighbors=15, seed=0):
    """kNN-graph spectral clustering (non-linear manifold clustering).

    Builds a symmetric RBF-weighted kNN affinity graph, embeds with the leading
    eigenvectors of the normalized affinity, and k-means in the embedding. Suited
    to a few thousand points (dense-ish eigensolve); returns ``labels``,
    ``embedding`` and input-space ``centroids`` for nearest-centroid gating.
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix, diags, identity
    from scipy.sparse.linalg import eigsh

    X = np.asarray(X, dtype=float)
    N = X.shape[0]
    n_neighbors = min(n_neighbors, N - 1)

    tree = cKDTree(X)
    dist, idx = tree.query(X, k=n_neighbors + 1)        # includes self at col 0
    scale = np.median(dist[:, 1:]) + 1e-12

    rows = np.repeat(np.arange(N), n_neighbors)
    cols = idx[:, 1:].ravel()
    vals = np.exp(-(dist[:, 1:].ravel() ** 2) / (2 * scale ** 2))
    W = csr_matrix((vals, (rows, cols)), shape=(N, N))
    W = W.maximum(W.T)                                  # symmetrize

    d = np.asarray(W.sum(1)).ravel()
    Dinv = diags(1.0 / np.sqrt(d + 1e-12))
    Wn = (Dinv @ W @ Dinv).tocsr()
    Wn = 0.5 * (Wn + Wn.T)                              # enforce exact symmetry
    L = (identity(N) - Wn).tocsc()                      # normalized Laplacian (PSD)

    # smallest eigenpairs of L via shift-invert (robust to disconnected graphs,
    # where the affinity has a high-multiplicity eigenvalue at 1 / Laplacian at 0)
    try:
        vals_e, vecs = eigsh(L, k=n_clusters, sigma=-1e-3, which="LM")
    except Exception:
        vals_e, vecs = eigsh(L, k=n_clusters, which="SM",
                             maxiter=5000, tol=1e-4)

    emb = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
    centroids_emb, labels = kmeans(emb, n_clusters, seed=seed)
    return dict(labels=labels, embedding=emb,
                centroids=cluster_centroids(X, labels, n_clusters))


def silhouette_score(X, labels, sample=2000, seed=0):
    """Mean silhouette coefficient in [-1, 1] (numpy; subsampled for O(n^2))."""
    from scipy.spatial.distance import cdist

    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    n = len(X)
    if n > sample:
        idx = np.random.default_rng(seed).choice(n, sample, replace=False)
        X, labels = X[idx], labels[idx]
    uniq = np.unique(labels)
    if uniq.size < 2:
        return -1.0
    D = cdist(X, X)
    s = np.zeros(len(X))
    for i in range(len(X)):
        same = labels == labels[i]
        same[i] = False
        a = D[i, same].mean() if same.any() else 0.0
        b = np.inf
        for c in uniq:
            if c == labels[i]:
                continue
            m = labels == c
            if m.any():
                b = min(b, D[i, m].mean())
        s[i] = 0.0 if max(a, b) == 0 else (b - a) / max(a, b)
    return float(s.mean())


def select_n_clusters(X, k_min=2, k_max=9, seed=0):
    """Unsupervised choice of cluster count by max mean silhouette over a range."""
    best_k, best_s = k_min, -np.inf
    for k in range(k_min, k_max + 1):
        _, lab = kmeans(X, k, seed=seed)
        if np.unique(lab).size < 2:
            continue
        sc = silhouette_score(X, lab, seed=seed)
        if sc > best_s:
            best_s, best_k = sc, k
    return best_k, best_s


def softmax_classifier(X, labels, n_classes=None, l2=1e-3, lr=0.5,
                       n_iter=400, standardize=True, seed=0):
    """Multinomial logistic-regression classifier (numpy, full-batch GD).

    Trains a descriptor -> class map, e.g. to predict POPS-interpolator cluster
    labels from descriptors so a mixture-of-experts corrector can be gated at
    inference (when the targets, and hence the interpolators, are unavailable).

    Returns a dict consumable by :func:`softmax_predict` (holds the weights and,
    if ``standardize``, the feature mean/std).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(labels).astype(int)
    N, D = X.shape
    K = int(n_classes) if n_classes else int(y.max()) + 1

    if standardize:
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - mu) / sd
    else:
        mu, sd = np.zeros(D), np.ones(D)
        Xs = X

    Y = np.eye(K)[y]
    W = np.zeros((D, K))
    b = np.zeros(K)
    for _ in range(n_iter):
        Z = Xs @ W + b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        gW = Xs.T @ (P - Y) / N + l2 * W
        gb = (P - Y).mean(0)
        W -= lr * gW
        b -= lr * gb
    return {"W": W, "b": b, "mu": mu, "sd": sd, "n_classes": K}


def softmax_predict(model, X, return_proba=False):
    """Predict class labels (or probabilities) with a :func:`softmax_classifier`."""
    Xs = (np.asarray(X, dtype=float) - model["mu"]) / model["sd"]
    Z = Xs @ model["W"] + model["b"]
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(1, keepdims=True)
    return P if return_proba else P.argmax(1)


def correlation_ratio(labels, target):
    """eta^2: fraction of ``target`` variance explained by the labelling [0, 1].

    A high value means the clustering groups together structures with similar
    ``target`` (e.g. the GRACE correction or its POPS residual) -- i.e. the
    gating is informative for a mixture-of-experts corrector.
    """
    target = np.asarray(target, dtype=float)
    grand = target.mean()
    ss_between = 0.0
    for k in np.unique(labels):
        m = labels == k
        ss_between += m.sum() * (target[m].mean() - grand) ** 2
    ss_total = ((target - grand) ** 2).sum()
    return float(ss_between / ss_total) if ss_total > 0 else 0.0
