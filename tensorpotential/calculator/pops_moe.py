"""Deployable POPS mixture-of-experts (size-consistent, soft, temperature-gated).

Design (per the GRACE-POPS integration):

* **Size consistency.** The classifier gates on the *size-intensive mean*
  per-atom descriptor ``D_avg = D_tot / N`` so the routing is independent of
  system size; the per-class POPS hypercubes act on the extensive ``D_tot`` so
  the energy correction is extensive.
* **Soft, temperature-controlled.** Prediction is the soft mixture
  ``E = [ sum_c rho_c w_c ] . D_tot`` with ``rho_c = softmax(logits / T)``.
  The temperature ``T`` is a *runtime* knob: ``T -> 0`` routes to the single most
  likely class (tight bounds); larger ``T`` blends classes (wider, more
  conservative bounds). Uncertainty uses the mixture-over-classes view
  (law-of-total-variance std, mixture-support min/max, mixture sampling).
* **Number of classes chosen at fit time, unsupervised** (max mean silhouette of
  the POPS-interpolator clustering over ``2..max_classes``, kept small).

Producer (has the training data) calls :meth:`POPSMoE.fit` and ships the result
inside the saved-model bundle (``assets.extra/pops_moe.npz``). End users only
need numpy to load it and obtain min/max, std, or full output samples.
"""

from __future__ import annotations

import numpy as np

from tensorpotential.calculator.pops import (
    pops_regression,
    pops_interpolators,
    kmeans,
)
from tensorpotential.calculator.clustering import softmax_classifier, select_n_clusters

__all__ = ["POPSMoE"]


def _aug(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.hstack([X, np.ones((X.shape[0], 1))])


class POPSMoE:
    """Size-consistent, soft, temperature-gated mixture of POPS hypercubes.

    Parameters
    ----------
    clusters : list of dict
        Per-class hypercube ``{center (P+1,), axes (P+1,R), half (R,)}`` in the
        *augmented* extensive-descriptor space (``D_tot`` + bias).
    classifier : dict
        Softmax model (``W, b, mu, sd, n_classes``) mapping the *intensive*
        mean descriptor ``D_avg`` to class logits.
    sizes : ndarray (K,)
        Training count per class.
    descriptor : str
        Calculator descriptor key (the per-atom features are summed to ``D_tot``).
    is_correction : bool
        Whether the prediction is an additive GRACE correction.
    """

    def __init__(self, clusters, classifier, sizes, descriptor="descriptor",
                 is_correction=True):
        self.clusters = list(clusters)
        self.classifier = classifier
        self.sizes = np.asarray(sizes, dtype=float)
        self.descriptor = descriptor
        self.is_correction = bool(is_correction)

    @property
    def n_classes(self) -> int:
        return len(self.clusters)

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(cls, X, y, n_atoms, n_classes=None, max_classes=9, alpha=1e-8,
            rank_tol=1e-10, min_cluster_size=None, classifier_kwargs=None,
            descriptor="descriptor", seed=0, verbose=False):
        """Producer-side fit (needs targets ``y`` = GRACE correction).

        Parameters
        ----------
        X : (N, P)  summed per-structure descriptor ``D_tot``.
        y : (N,)    GRACE correction ``E_ref - E_grace``.
        n_atoms : (N,)  atom count per structure (for the intensive gate).
        n_classes : int, optional
            Fixed number of classes; if None, chosen unsupervised (silhouette).
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        na = np.asarray(n_atoms, dtype=float)
        Xa = _aug(X)
        Xavg = X / na[:, None]                 # intensive gating feature
        P = Xa.shape[1]
        if min_cluster_size is None:
            min_cluster_size = P + 1

        # 1. cluster the POPS interpolators (misspecification-aware partition)
        _, W = pops_interpolators(Xa, y, alpha=alpha)
        if n_classes is None:
            n_classes, sil = select_n_clusters(W, k_min=2, k_max=max_classes, seed=seed)
            if verbose:
                print(f"[POPSMoE] auto n_classes={n_classes} (silhouette={sil:.3f})")
        labels = kmeans(W, n_classes, seed=seed)[1]
        n_classes = int(labels.max()) + 1

        # 2. soft classifier on the INTENSIVE mean descriptor (size-free gate)
        clf = softmax_classifier(Xavg, labels, n_classes=n_classes, seed=seed,
                                 **(classifier_kwargs or {}))

        # 3. one POPS hypercube per class on the EXTENSIVE descriptor
        glob = pops_regression(Xa, y, alpha=alpha, rank_tol=rank_tol)
        clusters, sizes = [], []
        for k in range(n_classes):
            m = labels == k
            sizes.append(int(m.sum()))
            if m.sum() >= min_cluster_size:
                try:
                    c, a, h = pops_regression(Xa[m], y[m], alpha=alpha, rank_tol=rank_tol)
                except Exception:
                    c, a, h = glob
            else:
                c, a, h = glob
            clusters.append(dict(center=c, axes=a, half=h))

        return cls(clusters, clf, np.array(sizes), descriptor=descriptor)

    # --------------------------------------------------------------- gating
    def rho(self, X, n_atoms, temperature=1.0):
        """Soft class probabilities rho_c for descriptor(s), at temperature T."""
        Xs = np.atleast_2d(np.asarray(X, dtype=float))
        na = np.atleast_1d(np.asarray(n_atoms, dtype=float))
        Xavg = Xs / na[:, None]
        z = ((Xavg - self.classifier["mu"]) / self.classifier["sd"]) @ self.classifier["W"]
        z = (z + self.classifier["b"]) / max(temperature, 1e-6)
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def _class_arrays(self, Xa):
        """Per-class mean, variance, min, max for augmented rows Xa -> (n, K)."""
        n, K = Xa.shape[0], self.n_classes
        mean = np.zeros((n, K)); var = np.zeros((n, K))
        lo = np.zeros((n, K)); hi = np.zeros((n, K))
        for c, cl in enumerate(self.clusters):
            m = Xa @ cl["center"]
            scaled = (Xa @ cl["axes"]) * cl["half"]
            spread = np.abs(scaled).sum(1)
            mean[:, c] = m
            var[:, c] = (scaled ** 2).sum(1) / 3.0
            lo[:, c] = m - spread
            hi[:, c] = m + spread
        return mean, var, lo, hi

    # ----------------------------------------------------------- predict
    def predict(self, X, n_atoms, temperature=1.0, return_std=False,
                return_bounds=False, eps=1e-3):
        """Class-mixture prediction: mean (+ std and/or min/max) at temperature T.

        The class is a *latent* variable with posterior ``rho_c`` (the soft gate),
        so the predictive distribution is the mixture over the per-class
        hypercubes; each sample is still a continuous draw from a single box, and
        the uncertainty *marginalises which expert applies*:

        * ``mean = sum_c rho_c (D . center_c)`` -- the soft-combined read-out;
        * ``var  = sum_c rho_c (sigma_c^2 + (mu_c - mean)^2)`` -- law of total
          variance: within-box plus the legitimate *between-class* term (the
          which-expert uncertainty);
        * min/max is the mixture support over classes with ``rho_c > eps``.
        """
        single = np.ndim(X) == 1
        Xa = _aug(X)
        r = self.rho(Xa[:, :-1], n_atoms, temperature)        # (n, K)
        mean_c, var_c, lo_c, hi_c = self._class_arrays(Xa)

        mean = (r * mean_c).sum(1)
        out = [mean]
        if return_std:
            var = (r * (var_c + (mean_c - mean[:, None]) ** 2)).sum(1)
            out.append(np.sqrt(np.maximum(var, 0.0)))
        if return_bounds:
            incl = r > eps
            out.append(np.where(incl, hi_c, -np.inf).max(1))   # max
            out.append(np.where(incl, lo_c, np.inf).min(1))    # min
        if single:
            out = [np.asarray(o)[0] for o in out]
        return out[0] if len(out) == 1 else tuple(out)

    # ------------------------------------------------------------ sample
    def sample(self, X, n_atoms, n_samples=512, temperature=1.0, seed=0):
        """Full POPS sample of the output(s): (N, n_samples).

        Each draw picks a class ~ rho (temperature T) -- marginalising the latent
        expert -- then samples uniformly within that class's hypercube. The
        sampled spread therefore matches the law-of-total-variance std of
        :meth:`predict` (within-box plus the between-class term).
        """
        rng = np.random.default_rng(seed)
        single = np.ndim(X) == 1
        Xa = _aug(X)
        n = Xa.shape[0]
        r = self.rho(Xa[:, :-1], n_atoms, temperature)         # (n, K)
        cls = (rng.random((n, n_samples))[:, :, None] > r.cumsum(1)[:, None, :]).sum(2)
        cls = np.clip(cls, 0, self.n_classes - 1)
        out = np.zeros((n, n_samples))
        for c, cl in enumerate(self.clusters):
            mask = cls == c
            if not mask.any():
                continue
            m = Xa @ cl["center"]
            scaled = (Xa @ cl["axes"]) * cl["half"]            # (n, R)
            u = rng.uniform(-1, 1, size=(n, n_samples, scaled.shape[1]))
            samp = m[:, None] + np.einsum("nr,nsr->ns", scaled, u)
            out[mask] = samp[mask]
        return out[0] if single else out

    # ----------------------------------------------------------- io
    def save(self, path):
        payload = dict(
            pops_moe=np.array(True),
            n_classes=np.array(self.n_classes),
            sizes=self.sizes,
            descriptor=np.array(self.descriptor),
            is_correction=np.array(self.is_correction),
            clf_W=self.classifier["W"], clf_b=self.classifier["b"],
            clf_mu=self.classifier["mu"], clf_sd=self.classifier["sd"],
            clf_n=np.array(self.classifier["n_classes"]),
        )
        for k, cl in enumerate(self.clusters):
            payload[f"center_{k}"] = cl["center"]
            payload[f"axes_{k}"] = cl["axes"]
            payload[f"half_{k}"] = cl["half"]
        np.savez(path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            K = int(d["n_classes"])
            clusters = [dict(center=d[f"center_{k}"], axes=d[f"axes_{k}"],
                             half=d[f"half_{k}"]) for k in range(K)]
            clf = dict(W=d["clf_W"], b=d["clf_b"], mu=d["clf_mu"], sd=d["clf_sd"],
                       n_classes=int(d["clf_n"]))
            return cls(clusters, clf, d["sizes"], descriptor=str(d["descriptor"]),
                       is_correction=bool(d["is_correction"]))
