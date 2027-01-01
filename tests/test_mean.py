"""sv_mean: the mean given all training runs."""

import pickle

import numpy as np
import pytest

from scaled_vecchia import ScaledVecchiaGP, SVMean, scaledVecchia4mvBayes, sv_mean


def _data(n=90):
    rng = np.random.default_rng(0)
    X = rng.random((n, 3))
    Y = np.column_stack([np.sin(3 * X[:, 0]) + X[:, 1], 2 + X[:, 2] ** 2]) + 0.05 * rng.standard_normal((n, 2))
    return X, Y, rng.random((7, 3))


@pytest.mark.parametrize("nu", [1.5, 2.5, 3.5])
def test_exact_mean(nu):
    X, Y, x = _data()
    fits = [ScaledVecchiaGP(m_est=15, nu=nu).fit(X, y) for y in Y.T]
    m = sv_mean(fits)
    assert isinstance(m, SVMean)
    for k, f in enumerate(fits):  # conditioning on all runs is exact
        np.testing.assert_allclose(m.predict(x)[:, k], f.predict(x, m=90), atol=1e-7)
    np.testing.assert_allclose(sv_mean(fits[1]).predict(x)[:, 0], m.predict(x)[:, 1], atol=1e-12)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(x), m.predict(x))
    with pytest.raises(ValueError, match="3 columns"):
        m.predict(x[:, :2])


def test_compiled_sum():
    """From arrays, against NumPy; the number of runs need not be a multiple of the block."""
    rng = np.random.default_rng(3)
    for n in (3, 8, 61):
        for poly in ((0, 0), (1 / 3, 0), (2 / 5, 1 / 15)):
            X, iell2, alpha = rng.random((n, 4)), 3 * rng.random((4, 5)), rng.standard_normal((n, 5)) / n
            sf2, b0, mu, sd = rng.random(5), rng.standard_normal(5), rng.random(4), 1 + rng.random(4)
            x = rng.random((6, 4))
            r = np.sqrt((((x - mu) / sd)[:, None] - X) ** 2 @ iell2)
            want = b0 + np.sum(sf2 * (1 + r + poly[0] * r**2 + poly[1] * r**3) * np.exp(-r) * alpha, axis=1)
            np.testing.assert_allclose(SVMean(X, iell2, sf2, b0, alpha, poly, mu, sd).predict(x), want, atol=1e-12)


def test_wrapper_and_other_forms():
    X, Y, x = _data()
    w = [scaledVecchia4mvBayes(X, y, nSamples=10, m_est=15, nu=2.5) for y in Y.T]
    np.testing.assert_array_equal(w[0].meanPredictor(w, [0, 1]).predict(x), sv_mean(w).predict(x))
    np.testing.assert_allclose(w[1].meanPredictor().predict(x)[:, 0], w[1].model.predict(x, m=90), atol=1e-7)
    assert sv_mean(ScaledVecchiaGP(m_est=15, nu=0.5).fit(X, Y[:, 0])) is None
    assert sv_mean(ScaledVecchiaGP(m_est=15, trend="linear").fit(X, Y[:, 0])) is None
    assert sv_mean([ScaledVecchiaGP(m_est=15).fit(a, Y[:, 0]) for a in (X, X[::-1])]) is None
