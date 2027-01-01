"""Fast posterior mean given all training runs, for one input at a time and many times over."""

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve

_B = 8  # rows at a time
_POW2 = 2.0 ** -np.arange(1012)


@njit(cache=True, error_model="numpy")
def _mean_at(x, X, iell2, sf2, alpha, b0, form):
    """The means at the input `x`, scaled like the training inputs.

    Everything is transposed: X is p x n, iell2 is m x p and alpha is m x n.  Every fit has its own length scales,
    so only the squared differences are shared.
    """
    p, n = X.shape
    m = len(b0)
    D, S, a, c = np.zeros((p, _B)), np.zeros((m, _B)), np.empty(_B), np.zeros(_B)
    p1, p2 = form
    for o in range(0, n, _B):
        k = min(_B, n - o)
        for j in range(p):
            for i in range(k):
                d = x[j] - X[j, o + i]
                D[j, i] = d * d
        for l in range(m):
            for i in range(_B):
                a[i] = 0.0
            for i in range(k):
                c[i] = alpha[l, o + i]
            for i in range(k, _B):  # rows beyond the last have weight 0
                c[i] = 0.0
            for j in range(p):
                w = iell2[l, j]
                for i in range(_B):
                    a[i] += D[j, i] * w
            for i in range(_B):
                r = np.sqrt(a[i])
                y = min(r, 700.0)  # exp(-y) = 2^-q exp(s), |s| <= log(2) / 2, to rounding
                q = np.floor(y * 1.4426950408889634 + 0.5)
                s = (q * 6.93147180369123816490e-01 - y) + q * 1.90821492927058770002e-10
                e = 1 / 6227020800.0
                e = e * s + 1 / 479001600.0
                e = e * s + 1 / 39916800.0
                e = e * s + 1 / 3628800.0
                e = e * s + 1 / 362880.0
                e = e * s + 1 / 40320.0
                e = e * s + 1 / 5040.0
                e = e * s + 1 / 720.0
                e = e * s + 1 / 120.0
                e = e * s + 1 / 24.0
                e = e * s + 1 / 6.0
                e = e * s + 0.5
                e = (e * s + 1.0) * s + 1.0
                S[l, i] += (1 + r + r * r * (p1 + p2 * r)) * e * _POW2[int(q)] * c[i]
    out = np.empty(m)
    for l in range(m):
        out[l] = b0[l] + sf2[l] * S[l].sum()
    return out


class SVMean:
    """Means of Gaussian processes with the same training inputs, from :func:`sv_mean`.

    With z = (x - xmu) / xsd and r^2 = sum((z - X[i])^2 iell2[:, j]), the mean of fit j at x is b0[j] plus the sum
    over the runs i of sf2[j] (1 + r + poly[0] r^2 + poly[1] r^3) exp(-r) alpha[i, j].
    """

    def __init__(self, X, iell2, sf2, b0, alpha, poly, xmu=0.0, xsd=1.0):
        self.X, self.iell2, self.alpha = (np.asarray(a, dtype=float) for a in (X, iell2, alpha))
        self.sf2, self.b0 = np.asarray(sf2, dtype=float), np.asarray(b0, dtype=float)
        self.poly = tuple(float(a) for a in poly)
        self.xmu, self.xsd = np.asarray(xmu, dtype=float), np.asarray(xsd, dtype=float)
        self._packed = (*(np.ascontiguousarray(a.T) for a in (self.X, self.iell2)), self.sf2,
                        np.ascontiguousarray(self.alpha.T), self.b0, self.poly)

    def predict(self, X):
        """The means at the rows of `X`, one column per fit."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X.shape[1]:
            raise ValueError(f"X must be a matrix with {self.X.shape[1]} columns")
        return _means(np.ascontiguousarray((X - self.xmu) / self.xsd), *self._packed)


@njit(cache=True, error_model="numpy")
def _means(Z, X, iell2, sf2, alpha, b0, form):
    out = np.empty((len(Z), len(b0)))
    for i in range(len(Z)):
        out[i] = _mean_at(Z[i], X, iell2, sf2, alpha, b0, form)
    return out


def sv_mean(models):
    """Fast mean of fitted models, given all training runs.

    The weights K^-1 (y - mean) are computed once, with a dense Cholesky factor, and a prediction is then one
    compiled sum over the runs, with no neighbor search.  These are not the same numbers as those of
    :meth:`ScaledVecchiaGP.predict`, which conditions on the `m_pred` nearest runs.  ``sv_mean`` conditions on all of
    them, which is the exact mean at the fitted parameters; the two approach each other as `m_pred` grows.  The
    factor costs O(n^3) once per fit, and a prediction O(n).

    Parameters
    ----------
    models : ScaledVecchiaGP, or what scaledVecchia4mvBayes returns, or a list of them fitted at the same inputs

    Returns
    -------
    SVMean, or None if the fits do not have this form, which needs a constant mean and `nu` of 1.5, 2.5 or 3.5, the
    same in every fit, or if a covariance matrix is singular.
    """
    models = models if isinstance(models, (list, tuple)) else [models]
    gps = [getattr(m, "model", m) for m in models]
    g = gps[0]
    poly = {1.5: (0.0, 0.0), 2.5: (1 / 3, 0.0), 3.5: (2 / 5, 1 / 15)}.get(g.nu_)
    if poly is None or any(h.nu_ != g.nu_ or h.trend != "constant" or not np.array_equal(h.X_, g.X_) for h in gps):
        return None
    n = len(g.X_)
    iell2 = np.column_stack([2 * g.nu_ / h.ranges_**2 for h in gps])
    d2 = (g.X_[:, None] - g.X_[None]) ** 2
    alpha = []
    for j, h in enumerate(gps):
        r = np.sqrt(d2 @ iell2[:, j])
        K = (1 + r + poly[0] * r**2 + poly[1] * r**3) * np.exp(-r)  # relative to the variance
        K[np.diag_indices(n)] += h.nugget_
        for jitter in (0, *10.0 ** np.arange(-12, -6)):
            try:
                L = cho_factor(K + jitter * np.eye(n), lower=True)
                break
            except np.linalg.LinAlgError:
                continue
        else:
            return None
        alpha.append(h._ysd * cho_solve(L, h.y_ - h.beta_[0]) / h.variance_)
    return SVMean(g.X_, iell2, [h.variance_ for h in gps], [h._ymu + h._ysd * h.beta_[0] for h in gps],
                  np.column_stack(alpha), poly, g._lo, g._span)
