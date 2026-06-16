"""Tests for the dependency-light POPS / clustering / chemical-environment code.

These cover the numpy/scipy-only additions (no GRACE model required), so they
run fast in CI.
"""

import numpy as np
import pytest

from tensorpotential.calculator.pops import (
    pops_regression,
    pops_interpolators,
    pops_predict,
    kmeans,
    POPSPosterior,
    MoEPOPSPosterior,
    load_posterior,
)
from tensorpotential.calculator.clustering import (
    gmm,
    gmm_predict,
    spectral_clustering,
    correlation_ratio,
    cluster_centroids,
    softmax_classifier,
    softmax_predict,
)
from tensorpotential.calculator.pops_moe import POPSMoE
from tensorpotential.calculator.descriptor_calculator import chemical_environment


def _linear_problem(n=300, p=6, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, p))
    true = rng.normal(size=p)
    y = F @ true + noise * rng.normal(size=n)
    return F, y, true


# --------------------------------------------------------------------------- #
# POPS core
# --------------------------------------------------------------------------- #
def test_pops_regression_recovers_weights():
    F, y, true = _linear_problem()
    center, axes, lo, hi = pops_regression(F, y)         # zero_center=False here
    assert center.shape == true.shape
    assert np.max(np.abs(center - true)) < 0.05
    assert axes.shape[0] == F.shape[1]
    assert np.all(hi >= lo)


def test_pops_box_bounds_every_interpolator():
    # the defining property: the hypercube is the min/max bounding box of the
    # POPS interpolators, so every interpolator projects inside [lo, hi].
    F, y, _ = _linear_problem()
    center, axes, lo, hi = pops_regression(F, y)
    _, _, delta = pops_interpolators(F, y, return_delta=True)   # (N, P)
    proj = delta @ axes                                  # (N, R) offsets
    assert np.all(proj >= lo[None, :] - 1e-9)
    assert np.all(proj <= hi[None, :] + 1e-9)


def test_pops_predict_bounds_and_std():
    F, y, _ = _linear_problem()
    center, axes, lo, hi = pops_regression(F, y)
    Ft = F[:10]
    mean, std, ymax, ymin = pops_predict(Ft, center, axes, lo, hi)
    assert np.all(ymax >= ymin)
    assert np.all(std >= 0)
    # analytic std equals the uniform-box variance sqrt(sum (proj*(hi-lo))^2 / 12)
    proj = Ft @ axes
    expected = np.sqrt(((proj * (hi - lo)) ** 2).sum(1) / 12.0)
    assert np.allclose(std, expected)


def test_pops_predict_single_returns_scalars():
    F, y, _ = _linear_problem()
    center, axes, lo, hi = pops_regression(F, y)
    mean, std, ymax, ymin = pops_predict(F[0], center, axes, lo, hi)
    assert np.ndim(mean) == 0 and np.ndim(std) == 0


def test_pops_interpolators_exactly_interpolate():
    F, y, _ = _linear_problem()
    center, W = pops_interpolators(F, y)
    assert W.shape == (F.shape[0], F.shape[1])
    # by construction F_i . w_i == y_i (the pointwise optimal parameter set)
    assert np.allclose(np.einsum("ij,ij->i", F, W), y, atol=1e-6)
    # delta variant: w_i == center + delta_i
    center2, W2, delta = pops_interpolators(F, y, return_delta=True)
    assert np.allclose(W, center2[None, :] + delta)


def test_posterior_roundtrip(tmp_path):
    F, y, _ = _linear_problem()
    p = POPSPosterior.fit(F, y, fit_intercept=True, descriptor="descriptor")
    path = tmp_path / "p.npz"
    p.save(str(path))
    q = load_posterior(str(path))
    assert isinstance(q, POPSPosterior)
    assert np.allclose(p.predict(F), q.predict(F))


def test_posterior_intercept_augments():
    F, y, _ = _linear_problem()
    p = POPSPosterior.fit(F, y, fit_intercept=True)
    assert p.augmented is True
    assert p.center.shape[0] == F.shape[1] + 1  # extra bias weight


# --------------------------------------------------------------------------- #
# Mixture of experts
# --------------------------------------------------------------------------- #
def test_moe_fit_predict_roundtrip(tmp_path):
    F, y, _ = _linear_problem(n=400)
    rng = np.random.default_rng(1)
    chem = rng.normal(size=(400, 3))
    moe = MoEPOPSPosterior.fit(chem, F, y, n_experts=4, min_cluster_size=10,
                               fit_intercept=True)
    mean, std, ymax, ymin = moe.predict(chem[:5], F[:5], return_std=True,
                                        return_bounds=True)
    assert mean.shape == (5,)
    assert np.all(ymax >= mean) and np.all(mean >= ymin)

    path = tmp_path / "moe.npz"
    moe.save(str(path))
    loaded = load_posterior(str(path))
    assert isinstance(loaded, MoEPOPSPosterior)
    assert np.allclose(moe.predict(chem[:5], F[:5]),
                       loaded.predict(chem[:5], F[:5]))


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
def _three_blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [6, 6], [0, 8]], dtype=float)
    X = np.vstack([c + rng.normal(scale=0.3, size=(80, 2)) for c in centers])
    truth = np.repeat([0, 1, 2], 80)
    return X, truth


def _purity(labels, truth):
    total = 0
    for k in np.unique(labels):
        m = labels == k
        total += np.bincount(truth[m]).max()
    return total / len(truth)


def test_kmeans_separates_blobs():
    X, truth = _three_blobs()
    cen, lab = kmeans(X, 3, seed=0)
    assert cen.shape == (3, 2)
    assert _purity(lab, truth) > 0.95


def test_gmm_separates_blobs_and_predicts():
    X, truth = _three_blobs()
    model = gmm(X, 3, seed=0)
    assert _purity(model["labels"], truth) > 0.95
    assert np.array_equal(gmm_predict(model, X), model["labels"])


def test_spectral_clustering_separates_blobs():
    X, truth = _three_blobs()
    out = spectral_clustering(X, 3, n_neighbors=10, seed=0)
    assert out["centroids"].shape == (3, 2)
    assert _purity(out["labels"], truth) > 0.95


def test_correlation_ratio_bounds():
    X, truth = _three_blobs()
    # target perfectly determined by cluster -> eta^2 == 1
    target = truth.astype(float)
    assert correlation_ratio(truth, target) == pytest.approx(1.0)
    # random target -> eta^2 near 0
    rng = np.random.default_rng(0)
    assert correlation_ratio(truth, rng.normal(size=len(truth))) < 0.1


def test_cluster_centroids_shape():
    X, truth = _three_blobs()
    cen = cluster_centroids(X, truth, 3)
    assert cen.shape == (3, 2)


def test_softmax_classifier_learns_blobs():
    X, truth = _three_blobs()
    model = softmax_classifier(X, truth, seed=0)
    pred = softmax_predict(model, X)
    assert (pred == truth).mean() > 0.95
    proba = softmax_predict(model, X, return_proba=True)
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(1), 1.0)


# --------------------------------------------------------------------------- #
# Deployable POPS-MoE (classifier-gated, mergeable hypercubes)
# --------------------------------------------------------------------------- #
def _moe_problem(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(600, 6))
    na = rng.integers(4, 40, size=600).astype(float)   # varied system sizes
    w = rng.normal(size=6)
    y = X @ w + 0.3 * np.sign(X[:, 0]) * (X[:, 1] ** 2)
    return X, y, na


def test_popsmoe_fit_predict_and_bounds():
    X, y, na = _moe_problem()
    moe = POPSMoE.fit(X, y, na, n_classes=4, seed=0)
    assert moe.n_classes == 4
    mean, std, ymax, ymin = moe.predict(X[:20], na[:20], return_std=True,
                                        return_bounds=True)
    assert mean.shape == (20,)
    assert np.all(ymax >= mean - 1e-9) and np.all(mean >= ymin - 1e-9)
    assert np.all(std >= 0)
    # single descriptor -> scalars
    m0 = moe.predict(X[0], na[0], return_std=True, return_bounds=True)
    assert all(np.ndim(v) == 0 for v in m0)


def test_popsmoe_is_mean_zero_corrector():
    # zero_center (default) -> every class shares center 0, so the nominal
    # read-out is identically zero (GRACE gets no systematic shift).
    X, y, na = _moe_problem()
    moe = POPSMoE.fit(X, y, na, n_classes=4, seed=0)
    assert all(np.allclose(cl["center"], 0.0) for cl in moe.clusters)


def test_popsmoe_class_boxes_contained_in_global():
    # invariant: classes share the global axes and partition the global
    # interpolators, so every per-class box is contained in the single global
    # (K=1) box -- adding classes can only shrink a hypercube, never grow it.
    X, y, na = _moe_problem()
    glo, ghi = POPSMoE.fit(X, y, na, n_classes=1, seed=0).class_bounds(0.0)[0]
    for K in (2, 4, 8):
        moe = POPSMoE.fit(X, y, na, n_classes=K, seed=0)
        for lo, hi in moe.class_bounds(0.0):           # q=0 -> exact min/max box
            assert np.all(lo >= glo - 1e-9)
            assert np.all(hi <= ghi + 1e-9)
            assert np.all((hi - lo) <= (ghi - glo) + 1e-9)


def test_popsmoe_inference_bound_quantile_tightens():
    # the box trim percentile is a runtime knob: trimming never widens a bound
    # and is strictly tighter on average than the exact min/max (q=0).
    X, y, na = _moe_problem()
    moe = POPSMoE.fit(X, y, na, n_classes=5, seed=0)            # default q=0
    _, _, hx, lx = moe.predict(X, na, return_std=True, return_bounds=True)
    _, _, hq, lq = moe.predict(X, na, return_std=True, return_bounds=True,
                               bound_quantile=0.05)
    assert np.all((hq - lq) <= (hx - lx) + 1e-9)
    assert np.mean(hq - lq) < np.mean(hx - lx)
    # q=0 reproduces the exact min/max stored at grid point 0
    _, _, h0, l0 = moe.predict(X, na, return_std=True, return_bounds=True,
                               bound_quantile=0.0)
    assert np.allclose(h0, hx) and np.allclose(l0, lx)


def test_popsmoe_autoselect_classes():
    X, y, na = _moe_problem()
    moe = POPSMoE.fit(X, y, na, max_classes=6, seed=0)   # unsupervised K
    assert 2 <= moe.n_classes <= 6


def test_popsmoe_temperature_widens_bounds():
    X, y, na = _moe_problem()
    moe = POPSMoE.fit(X, y, na, n_classes=5, seed=0)
    _, _, hi_lo, lo_lo = moe.predict(X, na, temperature=0.05, return_std=True,
                                     return_bounds=True)
    _, _, hi_hi, lo_hi = moe.predict(X, na, temperature=10.0, return_std=True,
                                     return_bounds=True)
    # higher temperature blends more classes (mixture support) -> never tighter
    assert np.mean(hi_hi - lo_hi) >= np.mean(hi_lo - lo_lo) - 1e-9


def test_popsmoe_sample_matches_mixture_std():
    # samples pick a class ~ rho then draw its box, so the Monte-Carlo std must
    # match the law-of-total-variance std (within-box + between-class term).
    X, y, na = _moe_problem()
    moe = POPSMoE.fit(X, y, na, n_classes=5, seed=0)
    for T in (0.3, 1.0, 3.0):
        mean, std = moe.predict(X[:60], na[:60], temperature=T, return_std=True)
        S = moe.sample(X[:60], na[:60], n_samples=8000, temperature=T, seed=1)
        # std is the RMS of the predictive ensemble about the reported (mean-zero)
        # read-out, so compare the Monte-Carlo RMS about that same mean
        mc = np.sqrt(((S - mean[:, None]) ** 2).mean(1))
        assert np.corrcoef(mc, std)[0, 1] > 0.99
        assert np.mean(np.abs(mc - std) / (std + 1e-9)) < 0.05


def test_popsmoe_samples_within_bounds():
    X, y, na = _moe_problem()
    moe = POPSMoE.fit(X, y, na, n_classes=4, seed=0)
    S = moe.sample(X[:10], na[:10], n_samples=200, temperature=1.0, seed=0)
    assert S.shape == (10, 200)
    _, _, ymax, ymin = moe.predict(X[:10], na[:10], return_std=True,
                                   return_bounds=True)
    assert np.all(S <= ymax[:, None] + 1e-6)
    assert np.all(S >= ymin[:, None] - 1e-6)


def test_popsmoe_roundtrip(tmp_path):
    X, y, na = _moe_problem()
    moe = POPSMoE.fit(X, y, na, n_classes=5, seed=0)
    path = tmp_path / "pops_moe.npz"
    moe.save(str(path))
    loaded = POPSMoE.load(str(path))
    assert loaded.n_classes == moe.n_classes
    a = moe.predict(X[:15], na[:15], return_std=True, return_bounds=True)
    b = loaded.predict(X[:15], na[:15], return_std=True, return_bounds=True)
    for x, z in zip(a, b):
        assert np.allclose(x, z)


# --------------------------------------------------------------------------- #
# Geometry-free chemical environment
# --------------------------------------------------------------------------- #
def test_chemical_environment_geometry_free():
    from ase import Atoms

    # linear H-O-H with O at center; O-H = 0.95 A, H..H = 1.9 A
    atoms = Atoms("HOH", positions=[[-0.95, 0, 0], [0, 0, 0], [0.95, 0, 0]])
    element_map = {"H": 0, "O": 1}
    feat = chemical_environment(atoms, element_map, cutoff=1.2,
                                normalize_neighbors=True, include_self=True)
    assert feat.shape == (3, 4)  # [own(2) | neighbours(2)]
    # own-species one-hot block
    assert np.array_equal(feat[:, :2], np.array([[1, 0], [0, 1], [1, 0]]))
    # O (index 1) neighbours are 2 H -> normalized composition [H=1, O=0]
    assert np.allclose(feat[1, 2:], [1.0, 0.0])
    # each H neighbours only O -> [H=0, O=1]
    assert np.allclose(feat[0, 2:], [0.0, 1.0])
    assert np.allclose(feat[2, 2:], [0.0, 1.0])

    # neighbours-only variant drops the own block
    nbr = chemical_environment(atoms, element_map, cutoff=1.2, include_self=False)
    assert nbr.shape == (3, 2)
