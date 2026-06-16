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
    pops_basis,
    kmeans,
    DEFAULT_LEVERAGE_FLOOR,
)
from tensorpotential.calculator.clustering import softmax_classifier, select_n_clusters

__all__ = ["POPSMoE"]

# Quantile grid (tail levels q; the box is [q, 1-q]) at which each class stores
# its interpolator-projection bounds, so the percentile can be chosen at
# *inference* by interpolating this table -- compact (independent of N_train) and
# O(K*R) per call.  Includes 0 (exact min/max) and the common robust levels, plus
# a log-dense tail where the bounds move fastest.
DEFAULT_QUANTILE_GRID = np.unique(np.concatenate([
    [0.0, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 2e-1, 5e-1],
    np.logspace(-5, np.log10(0.5), 20),
]))


def _aug(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.hstack([X, np.ones((X.shape[0], 1))])


class POPSMoE:
    """Size-consistent, soft, temperature-gated mixture of POPS hypercubes.

    Parameters
    ----------
    clusters : list of dict
        Per-class hypercube ``{center (P+1,), axes (P+1,R), qlo (G,R), qhi (G,R)}``
        in the *augmented* extensive-descriptor space (``D_tot`` + bias). All
        classes share the global ``center`` (zero for a mean-zero corrector) and
        ``axes``; ``qlo``/``qhi`` are the per-class interpolator-projection bounds
        tabulated over ``qgrid`` (the ``[q, 1-q]`` quantiles), so the percentile
        can be chosen at inference by interpolating in ``qgrid``.
    classifier : dict
        Softmax model (``W, b, mu, sd, n_classes``) mapping the *intensive*
        mean descriptor ``D_avg`` to class logits.
    sizes : ndarray (K,)
        Training count per class.
    qgrid : ndarray (G,)
        Quantile levels at which ``qlo``/``qhi`` are tabulated (``qgrid[0]==0`` is
        the exact min/max).
    bound_quantile : float
        Default trim quantile used by :meth:`predict` / :meth:`sample` when the
        caller does not override it.
    descriptor : str
        Calculator descriptor key (the per-atom features are summed to ``D_tot``).
    is_correction : bool
        Whether the prediction is an additive GRACE correction.
    """

    def __init__(self, clusters, classifier, sizes, qgrid=DEFAULT_QUANTILE_GRID,
                 bound_quantile=0.0, descriptor="descriptor", is_correction=True):
        self.clusters = list(clusters)
        self.classifier = classifier
        self.sizes = np.asarray(sizes, dtype=float)
        self.qgrid = np.asarray(qgrid, dtype=float)
        self.bound_quantile = float(bound_quantile)
        self.descriptor = descriptor
        self.is_correction = bool(is_correction)

    @property
    def n_classes(self) -> int:
        return len(self.clusters)

    # ---------------------------------------------------- inference bounds
    def _interp(self, table, q):
        """Interpolate a per-class (G, R) quantile table at trim quantile q."""
        g = self.qgrid
        if q <= g[0]:
            return table[0]
        if q >= g[-1]:
            return table[-1]
        j = int(np.searchsorted(g, q))            # g[j-1] <= q <= g[j]
        w = (q - g[j - 1]) / (g[j] - g[j - 1])
        return table[j - 1] * (1.0 - w) + table[j] * w

    def class_bounds(self, bound_quantile=None):
        """Per-class ``(lo, hi)`` axis-offset bounds at the given trim quantile
        (default ``self.bound_quantile``); ``bound_quantile=0`` is the exact
        min/max box."""
        q = self.bound_quantile if bound_quantile is None else float(bound_quantile)
        return [(self._interp(cl["qlo"], q), self._interp(cl["qhi"], q))
                for cl in self.clusters]

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(cls, X, y, n_atoms, n_classes=None, max_classes=9, alpha=1e-8,
            rank_tol=1e-10, min_cluster_size=None, classifier_kwargs=None,
            descriptor="descriptor", seed=0, verbose=False, zero_center=True,
            leverage_floor=DEFAULT_LEVERAGE_FLOOR, bound_quantile=0.0,
            quantile_grid=DEFAULT_QUANTILE_GRID):
        """Producer-side fit (needs targets ``y`` = GRACE correction).

        Parameters
        ----------
        X : (N, P)  summed per-structure descriptor ``D_tot``.
        y : (N,)    GRACE correction ``E_ref - E_grace``.
        n_atoms : (N,)  atom count per structure (for the intensive gate).
        n_classes : int, optional
            Fixed number of classes; if None, chosen unsupervised (silhouette).
        zero_center : bool, default True
            Pin the nominal weights to the origin. For the GRACE correction this
            is the natural convention: the corrector is mean-zero (no systematic
            shift to GRACE) and POPS supplies only the uncertainty envelope.
        leverage_floor : float, default DEFAULT_LEVERAGE_FLOOR
            Clamp the leverage tail when building the global interpolators so a
            few low-leverage outliers do not dominate the min/max class boxes.
        bound_quantile : float in [0, 0.5), default 0.0
            *Default* trim quantile for the box at inference (overridable per
            :meth:`predict` / :meth:`sample` call). ``0.0`` is the exact min/max
            bounding box (every interpolator contained, monotone in class count);
            a small value (e.g. 0.05 -> 5-95th percentile) gives a robust box that
            ignores the extreme interpolators -- tighter, but no longer a strict
            bound. The full quantile table is stored, so this is a runtime choice.
        quantile_grid : array, default DEFAULT_QUANTILE_GRID
            Tail levels at which per-class bounds are tabulated for inference.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        na = np.asarray(n_atoms, dtype=float)
        Xa = _aug(X)
        Xavg = X / na[:, None]                 # intensive gating feature
        P = Xa.shape[1]
        if min_cluster_size is None:
            min_cluster_size = P + 1

        # 1. build the POPS interpolators ONCE, globally, on the extensive
        #    descriptor (shared center + axes).  Each interpolator is a column of
        #    `proj` (its offset from `center` in the axis frame).  Partitioning
        #    these -- rather than refitting per class -- is what makes each class
        #    box the exact min/max of its members: a finer partition is a subset,
        #    so every per-class box can only shrink (monotone in class count).
        center, axes, proj = pops_basis(Xa, y, alpha=alpha, rank_tol=rank_tol,
                                        zero_center=zero_center,
                                        leverage_floor=leverage_floor)

        # 2. cluster the interpolators in the (orthonormal) axis frame
        W = proj.T                             # (N, R) interpolator offsets
        if n_classes is None:
            n_classes, sil = select_n_clusters(W, k_min=2, k_max=max_classes, seed=seed)
            if verbose:
                print(f"[POPSMoE] auto n_classes={n_classes} (silhouette={sil:.3f})")
        labels = kmeans(W, n_classes, seed=seed)[1]
        n_classes = int(labels.max()) + 1

        # 3. soft classifier on the INTENSIVE mean descriptor (size-free gate)
        clf = softmax_classifier(Xavg, labels, n_classes=n_classes, seed=seed,
                                 **(classifier_kwargs or {}))

        # 4. per-class hypercube tabulated over the quantile grid: along each axis
        #    the [q, 1-q] quantiles of that class's interpolator projections onto
        #    the shared global axes (asymmetric bounds about the shared mean-zero
        #    center).  q=0 is the exact min/max; the table lets the percentile be
        #    chosen at inference.  Tiny classes fall back to the global box.
        qgrid = np.asarray(quantile_grid, dtype=float)
        glob_lo = np.quantile(proj, qgrid, axis=1)            # (G, R)
        glob_hi = np.quantile(proj, 1.0 - qgrid, axis=1)
        clusters, sizes = [], []
        for k in range(n_classes):
            m = labels == k
            sizes.append(int(m.sum()))
            if m.sum() >= min_cluster_size:
                pk = proj[:, m]
                qlo = np.quantile(pk, qgrid, axis=1)          # (G, R)
                qhi = np.quantile(pk, 1.0 - qgrid, axis=1)
            else:
                qlo, qhi = glob_lo, glob_hi
            clusters.append(dict(center=center, axes=axes, qlo=qlo, qhi=qhi))

        return cls(clusters, clf, np.array(sizes), qgrid=qgrid,
                   bound_quantile=float(bound_quantile), descriptor=descriptor)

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

    def _class_arrays(self, Xa, q):
        """Per-class arrays for augmented rows Xa -> each (n, K), at trim quantile q.

        Returns ``(nominal, centroid, var, lo, hi)``. ``nominal = Xa @ center_c``
        is the mean-zero corrector read-out (identically 0 when the centers are
        pinned); ``centroid = nominal + proj @ mid`` is the mean of a uniform draw
        from the asymmetric box; ``var`` is the uniform-box variance; ``lo``/``hi``
        are the support. Predict reports ``nominal`` as the mean and folds the
        centroid offset into the spread, so the corrector stays mean-zero.
        """
        n, K = Xa.shape[0], self.n_classes
        nominal = np.zeros((n, K)); centroid = np.zeros((n, K))
        var = np.zeros((n, K)); lo = np.zeros((n, K)); hi = np.zeros((n, K))
        for c, cl in enumerate(self.clusters):
            lo_r = self._interp(cl["qlo"], q)              # (R,) at quantile q
            hi_r = self._interp(cl["qhi"], q)
            m = Xa @ cl["center"]                          # nominal (0 if mean-zero)
            proj = Xa @ cl["axes"]                          # (n, R)
            a = proj * lo_r; b = proj * hi_r
            width = hi_r - lo_r
            mid = 0.5 * (lo_r + hi_r)
            nominal[:, c] = m
            centroid[:, c] = m + proj @ mid
            var[:, c] = ((proj * width) ** 2).sum(1) / 12.0
            lo[:, c] = m + np.minimum(a, b).sum(1)
            hi[:, c] = m + np.maximum(a, b).sum(1)
        return nominal, centroid, var, lo, hi

    # ----------------------------------------------------------- predict
    def predict(self, X, n_atoms, temperature=1.0, return_std=False,
                return_bounds=False, eps=1e-3, bound_quantile=None):
        """Class-mixture prediction: mean (+ std and/or min/max) at temperature T.

        The class is a *latent* variable with posterior ``rho_c`` (the soft gate),
        so the predictive distribution is the mixture over the per-class
        hypercubes; each sample is still a continuous draw from a single box, and
        the uncertainty *marginalises which expert applies*:

        * ``mean = sum_c rho_c mu_c`` -- soft-combined read-out, where ``mu_c`` is
          the class-c box centroid (= 0 for a mean-zero corrector with symmetric
          per-class boxes; small otherwise);
        * ``var  = sum_c rho_c (sigma_c^2 + (mu_c - mean)^2)`` -- law of total
          variance: within-box plus the legitimate *between-class* term (the
          which-expert uncertainty);
        * min/max is the mixture support over classes with ``rho_c > eps``.

        ``temperature`` and ``bound_quantile`` (the box trim percentile, default
        ``self.bound_quantile``; 0 = exact min/max) are both runtime knobs.
        """
        q = self.bound_quantile if bound_quantile is None else float(bound_quantile)
        single = np.ndim(X) == 1
        Xa = _aug(X)
        r = self.rho(Xa[:, :-1], n_atoms, temperature)        # (n, K)
        nominal_c, cent_c, var_c, lo_c, hi_c = self._class_arrays(Xa, q)

        mean = (r * nominal_c).sum(1)                          # mean-zero read-out
        out = [mean]
        if return_std:
            # law of total variance of the predictive ensemble about the reported
            # (nominal) mean: within-box spread + the class box-centroid offsets
            var = (r * (var_c + (cent_c - mean[:, None]) ** 2)).sum(1)
            out.append(np.sqrt(np.maximum(var, 0.0)))
        if return_bounds:
            incl = r > eps
            out.append(np.where(incl, hi_c, -np.inf).max(1))   # max
            out.append(np.where(incl, lo_c, np.inf).min(1))    # min
        if single:
            out = [np.asarray(o)[0] for o in out]
        return out[0] if len(out) == 1 else tuple(out)

    # ------------------------------------------------------------ sample
    def sample(self, X, n_atoms, n_samples=512, temperature=1.0, seed=0,
               bound_quantile=None):
        """Full POPS sample of the output(s): (N, n_samples).

        Each draw picks a class ~ rho (temperature T) -- marginalising the latent
        expert -- then samples each axis coordinate uniformly on its bound
        ``[lo_l, hi_l]`` (at trim quantile ``bound_quantile``, default
        ``self.bound_quantile``). The sampled spread therefore matches the
        law-of-total-variance std of :meth:`predict` (within-box plus the
        between-class term).
        """
        q = self.bound_quantile if bound_quantile is None else float(bound_quantile)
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
            lo_r = self._interp(cl["qlo"], q); hi_r = self._interp(cl["qhi"], q)
            m = Xa @ cl["center"]
            scaled = Xa @ cl["axes"]                            # (n, R)
            u = rng.uniform(size=(n, n_samples, scaled.shape[1]))
            coord = lo_r + u * (hi_r - lo_r)                    # c_l ~ U[lo, hi]
            samp = m[:, None] + np.einsum("nr,nsr->ns", scaled, coord)
            out[mask] = samp[mask]
        return out[0] if single else out

    # ----------------------------------------------------------- io
    def save(self, path):
        payload = dict(
            pops_moe=np.array(True),
            n_classes=np.array(self.n_classes),
            sizes=self.sizes,
            qgrid=self.qgrid,
            bound_quantile=np.array(self.bound_quantile),
            descriptor=np.array(self.descriptor),
            is_correction=np.array(self.is_correction),
            clf_W=self.classifier["W"], clf_b=self.classifier["b"],
            clf_mu=self.classifier["mu"], clf_sd=self.classifier["sd"],
            clf_n=np.array(self.classifier["n_classes"]),
        )
        for k, cl in enumerate(self.clusters):
            payload[f"center_{k}"] = cl["center"]
            payload[f"axes_{k}"] = cl["axes"]
            payload[f"qlo_{k}"] = cl["qlo"]
            payload[f"qhi_{k}"] = cl["qhi"]
        np.savez(path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            K = int(d["n_classes"])
            clusters = [dict(center=d[f"center_{k}"], axes=d[f"axes_{k}"],
                             qlo=d[f"qlo_{k}"], qhi=d[f"qhi_{k}"]) for k in range(K)]
            clf = dict(W=d["clf_W"], b=d["clf_b"], mu=d["clf_mu"], sd=d["clf_sd"],
                       n_classes=int(d["clf_n"]))
            return cls(clusters, clf, d["sizes"], qgrid=d["qgrid"],
                       bound_quantile=float(d["bound_quantile"]),
                       descriptor=str(d["descriptor"]),
                       is_correction=bool(d["is_correction"]))
