"""Dependency-light POPS (Pointwise Optimal Parameter Sets) regression.

This module implements POPS for a *linear* feature model ``y(X) = F(X) . Theta``
using only NumPy and SciPy -- it does **not** depend on ``scikit-learn`` or the
``popsregression`` package, so a fitted posterior can be trained and applied
anywhere the descriptors are available.

The core is the **bounding hypercube** of the POPS interpolators: the nominal
loss-minimiser ``center`` plus an orthonormal correction subspace ``axes`` and
per-axis bounds ``[lo, hi]`` (the exact min/max of the interpolator projections,
asymmetric in general). Prediction is a pure push-forward of that hypercube,
yielding in closed form the mean, standard deviation and exact min/max bounds
(the support function of the box).

POPS is always learned on the GRACE *correction* ``E_reference - E_grace``.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve

# Quantile at which the POPS leverage is floored when building interpolators, so
# low-leverage outliers (h_i -> 0) cannot dominate the min/max bounding box.
DEFAULT_LEVERAGE_FLOOR = 0.01

__all__ = [
    "pops_basis",
    "pops_regression",
    "pops_interpolators",
    "pops_predict",
    "kmeans",
    "POPSPosterior",
    "MoEPOPSPosterior",
    "load_posterior",
]


def _pops_pointwise(F, y, alpha, zero_center=False, leverage_floor=0.0):
    """Core POPS quantities: center and the pointwise parameter corrections.

    Returns ``(center, delta, h, e)`` where ``delta`` is (P, N): column i is the
    pointwise correction ``delta_i = A F_i (e_i / h_i)`` that makes the linear
    model interpolate datapoint i (``A = (F^T F + alpha I)^{-1}``). The
    per-datapoint POPS interpolator is ``w_i = center + delta_i``.

    If ``zero_center`` is True the nominal loss-minimiser is forced to the origin
    (``center = 0``), so the residuals become ``e = y`` and the hypercube is built
    symmetrically about zero. This is the right convention for a GRACE *correction*
    posterior: GRACE itself is the nominal prediction, so POPS should add no mean
    shift, only a symmetric uncertainty envelope around it.

    ``leverage_floor`` (in [0, 1)) clamps the leverage ``h_i`` up to its
    ``leverage_floor`` quantile before forming ``delta_i = A F_i e_i / h_i``. A
    low-leverage point (``h_i -> 0``) is one the features barely constrain, and
    its interpolator ``e_i / h_i`` diverges -- a single such outlier otherwise
    dominates the min/max bounding box. Flooring the leverage tames those
    interpolators at the source (the standard POPS treatment). A low-leverage
    outlier is usually a sign of insufficient feature capacity for that point.
    """
    F = np.asarray(F, dtype=float)
    y = np.asarray(y, dtype=float)
    P = F.shape[1]

    c_and_lower = cho_factor(F.T @ F + alpha * np.eye(P))  # C = F^T F + alpha I
    if zero_center:
        center = np.zeros(P)                               # box pinned to origin
    else:
        center = cho_solve(c_and_lower, F.T @ y)           # theta_L

    e = y - F @ center                                     # residuals e*(X_i)
    AF = cho_solve(c_and_lower, F.T)                       # (P, N): A F_i
    h = np.einsum("ij,ji->i", F, AF)                       # leverage h_i
    if leverage_floor > 0:
        pos = h[h > 0]
        if pos.size:
            h = np.maximum(h, np.quantile(pos, leverage_floor))  # tame h_i -> 0
    safe_h = np.where(h > 0, h, np.inf)                    # guard zero-leverage
    delta = AF * (e / safe_h)[None, :]                     # (P, N)
    return center, delta, h, e


def pops_basis(F, y, alpha=1e-8, rank_tol=1e-10, zero_center=False,
               leverage_floor=0.0):
    """Shared POPS basis: center, orthonormal axes, and interpolator projections.

    Returns ``(center, axes, proj)`` where ``center`` is the loss-minimiser
    ``Theta_L`` (zero if ``zero_center``), ``axes`` is the (P, R) orthonormal
    correction subspace, and ``proj`` is (R, N): column i is the POPS interpolator
    ``delta_i`` expressed in the axis frame -- i.e. the offset of interpolator
    ``w_i = center + delta_i`` from ``center`` along each axis.

    This is the producer-side primitive a mixture-of-experts fit needs: build the
    axes once, then take the per-class min/max of ``proj`` so a finer partition
    can only shrink each class hypercube (its members are a subset).
    """
    center, delta, h, e = _pops_pointwise(F, y, alpha, zero_center=zero_center,
                                          leverage_floor=leverage_floor)
    U, S, _ = np.linalg.svd(delta, full_matrices=False)    # delta : (P, N)
    R = int(np.sum(S > rank_tol * S[0])) if S.size and S[0] > 0 else 0
    R = max(R, 1)
    axes = U[:, :R]                                        # (P, R) orthonormal
    proj = axes.T @ delta                                  # (R, N) projections
    return center, axes, proj


def pops_regression(F, y, alpha=1e-8, rank_tol=1e-10, zero_center=False,
                    leverage_floor=0.0):
    """POPS for a linear feature model ``y(X) = F(X) . Theta``.

    Parameters
    ----------
    F : ndarray of shape (N, P)
        Design matrix (per-sample feature rows).
    y : ndarray of shape (N,)
        Targets (the GRACE correction).
    alpha : float
        Ridge regularisation added to the normal equations ``F^T F``.
    rank_tol : float
        Relative singular-value threshold for the effective dimensionality of
        the correction subspace.
    zero_center : bool
        Pin the loss-minimiser to the origin (``center = 0``) -- the natural
        convention for a GRACE *correction* (GRACE is the nominal prediction, so
        the corrector is mean-zero and POPS supplies the uncertainty envelope).
    leverage_floor : float in [0, 1)
        Clamp the leverage up to this quantile before forming the interpolators,
        to stop low-leverage outliers from dominating the min/max box. See
        :func:`_pops_pointwise`.

    Returns
    -------
    center : ndarray of shape (P,)
        Loss-minimiser ``Theta_L`` (zero if ``zero_center``). Kept as the box
        *nominal*; the box itself is asymmetric about it (see ``lo``/``hi``).
    axes : ndarray of shape (P, R)
        Orthonormal hypercube axes (POPS correction subspace).
    lo, hi : ndarray of shape (R,)
        Per-axis bounds ``b_min_l = min_i delta_i.v_l`` and ``b_max_l =
        max_i delta_i.v_l`` (offsets from ``center``).

    Notes
    -----
    The hypercube is the **bounding box** of the POPS interpolators ``w_i =
    Theta_L + delta_i``: along each axis ``v_l`` it spans the exact min..max of
    the interpolator projections, so every interpolator lies inside it by
    construction. The bounds are kept asymmetric (``lo``, ``hi`` rather than a
    symmetric half-width) so a mean-zero corrector keeps ``center`` at the origin.
    """
    center, axes, proj = pops_basis(F, y, alpha=alpha, rank_tol=rank_tol,
                                    zero_center=zero_center,
                                    leverage_floor=leverage_floor)
    lo = proj.min(axis=1)                                  # b_min_l (offset)
    hi = proj.max(axis=1)                                  # b_max_l (offset)
    return center, axes, lo, hi


def pops_interpolators(F, y, alpha=1e-8, return_delta=False, zero_center=False,
                       leverage_floor=0.0):
    """Per-datapoint POPS interpolators ``w_i = Theta_L + delta_i``.

    Each ``w_i`` (row of the returned ``W``) is the parameter vector that makes
    the linear model exactly interpolate datapoint i. Clustering the ``w_i``
    groups data by the direction/magnitude of parameter correction they demand
    -- a misspecification-aware partition for a mixture-of-experts corrector.

    Returns
    -------
    center : ndarray of shape (P,)
    W : ndarray of shape (N, P)
        The interpolators ``center + delta_i``.
    delta : ndarray of shape (N, P), optional
        Returned when ``return_delta`` is True (the corrections alone).
    """
    center, delta, h, e = _pops_pointwise(F, y, alpha, zero_center=zero_center,
                                          leverage_floor=leverage_floor)
    W = center[None, :] + delta.T
    if return_delta:
        return center, W, delta.T
    return center, W


def pops_predict(F_test, center, axes, lo, hi, return_std=True, return_bounds=True):
    """Push the hypercube posterior forward onto test features.

    The push-forward ``F_test @ Theta`` of the axis-aligned box ``Theta =
    center + axes @ c`` with ``c_l`` uniform on ``[lo_l, hi_l]`` has, per test
    row, an exact envelope given by the box's support function. With ``proj =
    F_test @ axes`` and per-axis endpoints ``a_l = proj_l lo_l``, ``b_l =
    proj_l hi_l`` (so the lower/upper end of each axis' contribution is
    ``min(a_l, b_l)`` / ``max(a_l, b_l)``):

    * nominal = F_test @ center                       (the mean-zero corrector)
    * max     = nominal + sum_l max(a_l, b_l)
    * min     = nominal + sum_l min(a_l, b_l)
    * std     = sqrt( sum_l (proj_l (hi_l - lo_l))^2 / 12 )   (uniform-box std)

    Parameters
    ----------
    F_test : ndarray of shape (P,) or (N_test, P)
        Test design matrix.
    center, axes, lo, hi : see :func:`pops_regression`.
    return_std, return_bounds : bool
        Which quantities to return alongside the mean.

    Returns
    -------
    The mean and, if requested, the std and/or (max, min). A single feature row
    (1-D ``F_test``) returns scalars.
    """
    F_test = np.asarray(F_test, dtype=float)
    single = F_test.ndim == 1
    F2 = np.atleast_2d(F_test)

    mean = F2 @ center
    out = [mean]

    if return_std or return_bounds:
        proj = F2 @ axes                                   # (N_test, R)
        if return_std:
            scaled = proj * (hi - lo)[None, :]
            out.append(np.sqrt((scaled ** 2).sum(axis=1) / 12.0))
        if return_bounds:
            a = proj * lo[None, :]
            b = proj * hi[None, :]
            out.append(mean + np.maximum(a, b).sum(axis=1))   # max
            out.append(mean + np.minimum(a, b).sum(axis=1))   # min

    if single:
        out = [np.asarray(o)[0] for o in out]
    return out[0] if len(out) == 1 else tuple(out)


def kmeans(X, n_clusters, n_init=10, max_iter=300, tol=1e-4, seed=0):
    """Minimal numpy Lloyd's k-means (k-means++ init), returns centroids, labels.

    Used to gate the mixture-of-experts POPS by chemistry, avoiding a
    scikit-learn dependency.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    n_clusters = min(n_clusters, n)
    best_inertia, best_centroids, best_labels = np.inf, None, None

    for run in range(n_init):
        rng = np.random.default_rng(seed + run)
        # k-means++ seeding
        centroids = np.empty((n_clusters, X.shape[1]), dtype=float)
        centroids[0] = X[rng.integers(n)]
        closest = ((X - centroids[0]) ** 2).sum(axis=1)
        for k in range(1, n_clusters):
            probs = closest / closest.sum() if closest.sum() > 0 else None
            idx = rng.choice(n, p=probs)
            centroids[k] = X[idx]
            closest = np.minimum(closest, ((X - centroids[k]) ** 2).sum(axis=1))

        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            d = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            new_labels = d.argmin(axis=1)
            new_centroids = centroids.copy()
            for k in range(n_clusters):
                m = new_labels == k
                if m.any():
                    new_centroids[k] = X[m].mean(axis=0)
            shift = np.linalg.norm(new_centroids - centroids)
            centroids, labels = new_centroids, new_labels
            if shift <= tol:
                break

        inertia = (
            (X - centroids[labels]) ** 2
        ).sum()
        if inertia < best_inertia:
            best_inertia, best_centroids, best_labels = inertia, centroids, labels

    return best_centroids, best_labels


class POPSPosterior:
    """A fitted POPS hypercube posterior stored as a standalone ``.npz`` file.

    Parameters
    ----------
    center : ndarray of shape (n_features,)
        Hypercube nominal weights (zero for a mean-zero corrector).
    axes : ndarray of shape (n_features, n_modes)
        Orthonormal correction subspace.
    lo, hi : ndarray of shape (n_modes,)
        Per-axis bounding-box offsets from ``center`` (``b_min``, ``b_max``); the
        box is asymmetric in general.
    descriptor : str
        Which calculator descriptor the weights act on.
    augmented : bool
        If True a constant ``1`` column is appended to the descriptor before
        applying the weights (i.e. the last feature is an intercept/bias).
    is_correction : bool
        If True the prediction is an additive correction to the GRACE energy.
    """

    def __init__(
        self,
        center: np.ndarray,
        axes: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        descriptor: str = "descriptor",
        augmented: bool = False,
        is_correction: bool = True,
    ):
        self.center = np.asarray(center, dtype=float).reshape(-1)
        self.axes = np.asarray(axes, dtype=float)
        self.lo = np.asarray(lo, dtype=float).reshape(-1)
        self.hi = np.asarray(hi, dtype=float).reshape(-1)
        self.descriptor = descriptor
        self.augmented = bool(augmented)
        self.is_correction = bool(is_correction)

    @property
    def n_features(self) -> int:
        return self.center.shape[0]

    @property
    def n_modes(self) -> int:
        return self.lo.shape[0]

    # -- construction -------------------------------------------------------
    @classmethod
    def fit(
        cls,
        F: np.ndarray,
        y: np.ndarray,
        alpha: float = 1e-8,
        rank_tol: float = 1e-10,
        fit_intercept: bool = False,
        descriptor: str = "descriptor",
        is_correction: bool = True,
        zero_center: bool = True,
        leverage_floor: float = DEFAULT_LEVERAGE_FLOOR,
    ) -> "POPSPosterior":
        """Fit a POPS posterior on the correction target ``y``.

        ``zero_center`` (default True) pins the nominal weights to the origin --
        the right convention for a GRACE correction, where the nominal prediction
        is GRACE itself (mean-zero corrector) and POPS supplies the uncertainty
        envelope (the asymmetric bounding box of the interpolators).
        ``leverage_floor`` clamps the leverage tail so low-leverage outliers do
        not blow up the box (see :func:`_pops_pointwise`).
        """
        F = np.asarray(F, dtype=float)
        if fit_intercept:
            F = np.hstack([F, np.ones((F.shape[0], 1))])
        center, axes, lo, hi = pops_regression(F, y, alpha=alpha, rank_tol=rank_tol,
                                               zero_center=zero_center,
                                               leverage_floor=leverage_floor)
        return cls(
            center=center,
            axes=axes,
            lo=lo,
            hi=hi,
            descriptor=descriptor,
            augmented=fit_intercept,
            is_correction=is_correction,
        )

    # -- prediction ---------------------------------------------------------
    def _augment(self, X: np.ndarray):
        X = np.asarray(X, dtype=float)
        single = X.ndim == 1
        X2 = np.atleast_2d(X)
        if self.augmented:
            X2 = np.hstack([X2, np.ones((X2.shape[0], 1))])
        return X2, single

    def predict(self, X, return_std=False, return_bounds=False):
        """Predict mean (+ optional std and/or max/min) for descriptor(s) ``X``."""
        X2, single = self._augment(X)
        res = pops_predict(
            X2, self.center, self.axes, self.lo, self.hi,
            return_std=return_std, return_bounds=return_bounds,
        )
        res = res if isinstance(res, tuple) else (res,)
        if single:
            res = tuple(np.asarray(o)[0] for o in res)
        return res[0] if len(res) == 1 else res

    # -- serialisation ------------------------------------------------------
    def save(self, path: str) -> None:
        np.savez(
            path,
            center=self.center,
            axes=self.axes,
            lo=self.lo,
            hi=self.hi,
            descriptor=np.array(self.descriptor),
            augmented=np.array(self.augmented),
            is_correction=np.array(self.is_correction),
        )

    @classmethod
    def load(cls, path: str) -> "POPSPosterior":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                center=data["center"],
                axes=data["axes"],
                lo=data["lo"],
                hi=data["hi"],
                descriptor=str(data["descriptor"]),
                augmented=bool(data["augmented"]),
                is_correction=bool(data["is_correction"]),
            )


class MoEPOPSPosterior:
    """Mixture-of-experts POPS posterior with chemistry-based gating.

    Training structures are clustered by *chemistry* (composition); a separate
    :class:`POPSPosterior` is fit per cluster on the GRACE correction. Each
    expert covers a chemically homogeneous region, so its bounds are tighter
    than a single global POPS while the ensemble still covers the dataset. At
    inference a structure is routed to the nearest cluster centroid (pure-numpy
    nearest-centroid gating) and that expert is applied to the energy descriptor.
    """

    def __init__(
        self,
        centroids: np.ndarray,
        posteriors: Sequence[POPSPosterior],
        energy_descriptor: str = "descriptor",
        chem_descriptor: str = "chemistry",
    ):
        self.centroids = np.asarray(centroids, dtype=float)
        self.posteriors = list(posteriors)
        if len(self.posteriors) != self.centroids.shape[0]:
            raise ValueError("Number of posteriors must match number of centroids.")
        self.energy_descriptor = energy_descriptor
        self.chem_descriptor = chem_descriptor

    @property
    def n_experts(self) -> int:
        return len(self.posteriors)

    # -- gating -------------------------------------------------------------
    def assign(self, chem: np.ndarray) -> np.ndarray:
        chem = np.atleast_2d(np.asarray(chem, dtype=float))
        dist = np.linalg.norm(chem[:, None, :] - self.centroids[None, :, :], axis=2)
        return dist.argmin(axis=1)

    # -- prediction ---------------------------------------------------------
    def predict(self, chem, X, return_std=False, return_bounds=False):
        single = np.ndim(X) == 1
        chem2 = np.atleast_2d(np.asarray(chem, dtype=float))
        X2 = np.atleast_2d(np.asarray(X, dtype=float))
        labels = self.assign(chem2)

        n = X2.shape[0]
        mean = np.full(n, np.nan)
        std = np.full(n, np.nan)
        ymax = np.full(n, np.nan)
        ymin = np.full(n, np.nan)

        for k in np.unique(labels):
            mask = labels == k
            res = self.posteriors[int(k)].predict(
                X2[mask], return_std=return_std, return_bounds=return_bounds
            )
            res = res if isinstance(res, tuple) else (res,)
            mean[mask] = np.atleast_1d(res[0])
            idx = 1
            if return_std:
                std[mask] = np.atleast_1d(res[idx])
                idx += 1
            if return_bounds:
                ymax[mask] = np.atleast_1d(res[idx])
                ymin[mask] = np.atleast_1d(res[idx + 1])

        out = [mean]
        if return_std:
            out.append(std)
        if return_bounds:
            out.extend([ymax, ymin])
        out = [o[0] if single else o for o in out]
        return out[0] if len(out) == 1 else tuple(out)

    # -- construction -------------------------------------------------------
    @classmethod
    def fit(
        cls,
        chem: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        n_experts: int = 8,
        min_cluster_size: int = 25,
        alpha: float = 1e-8,
        rank_tol: float = 1e-10,
        fit_intercept: bool = False,
        energy_descriptor: str = "descriptor",
        random_state: int = 0,
    ) -> "MoEPOPSPosterior":
        """Cluster by chemistry and fit one POPS expert per cluster."""
        chem = np.asarray(chem, dtype=float)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        centroids, labels = kmeans(chem, n_experts, seed=random_state)
        n_experts = centroids.shape[0]

        def _fit(mask):
            return POPSPosterior.fit(
                X[mask], y[mask], alpha=alpha, rank_tol=rank_tol,
                fit_intercept=fit_intercept, descriptor=energy_descriptor,
                is_correction=True,
            )

        # global fallback so tiny/degenerate clusters still get a valid expert
        global_post = _fit(np.ones(X.shape[0], dtype=bool))

        posteriors = []
        for k in range(n_experts):
            mask = labels == k
            if mask.sum() >= min_cluster_size:
                try:
                    posteriors.append(_fit(mask))
                    continue
                except Exception:
                    pass
            posteriors.append(global_post)

        return cls(
            centroids=centroids,
            posteriors=posteriors,
            energy_descriptor=energy_descriptor,
        )

    # -- serialisation ------------------------------------------------------
    def save(self, path: str) -> None:
        payload = dict(
            moe=np.array(True),
            n_experts=np.array(self.n_experts),
            centroids=self.centroids,
            energy_descriptor=np.array(self.energy_descriptor),
            chem_descriptor=np.array(self.chem_descriptor),
        )
        for i, p in enumerate(self.posteriors):
            payload[f"center_{i}"] = p.center
            payload[f"axes_{i}"] = p.axes
            payload[f"lo_{i}"] = p.lo
            payload[f"hi_{i}"] = p.hi
            payload[f"descriptor_{i}"] = np.array(p.descriptor)
            payload[f"augmented_{i}"] = np.array(p.augmented)
            payload[f"is_correction_{i}"] = np.array(p.is_correction)
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str) -> "MoEPOPSPosterior":
        with np.load(path, allow_pickle=False) as data:
            n = int(data["n_experts"])
            posteriors = [
                POPSPosterior(
                    center=data[f"center_{i}"],
                    axes=data[f"axes_{i}"],
                    lo=data[f"lo_{i}"],
                    hi=data[f"hi_{i}"],
                    descriptor=str(data[f"descriptor_{i}"]),
                    augmented=bool(data[f"augmented_{i}"]),
                    is_correction=bool(data[f"is_correction_{i}"]),
                )
                for i in range(n)
            ]
            return cls(
                centroids=data["centroids"],
                posteriors=posteriors,
                energy_descriptor=str(data["energy_descriptor"]),
                chem_descriptor=str(data["chem_descriptor"]),
            )


def load_posterior(path: str):
    """Load a POPS posterior file, returning the right (single/MoE) type."""
    with np.load(path, allow_pickle=False) as data:
        is_moe = "moe" in data or "n_experts" in data
    return MoEPOPSPosterior.load(path) if is_moe else POPSPosterior.load(path)
