"""Exact interventional Shapley values for the weighted probability ensemble."""
import math
import numpy as np


def exact_shap(fitted, background, cases=None):
    """Return (base probability, Shapley values) in fitted feature order.

    Use development data as the background. The study explains the final
    three-feature radiomics model using its 63 development cases.
    """
    names = fitted["features"]
    imputer = fitted["imputer"]
    x = imputer.transform(background[names])
    target = x if cases is None else imputer.transform(cases[names])
    n, d = target.shape
    if d > 12:
        raise ValueError("Exact subset enumeration is intended for small signatures")
    values = np.empty((n, 1 << d, len(fitted["members"])))
    for subset in range(1 << d):
        mixed = np.broadcast_to(x[None, :, :], (n, len(x), d)).copy()
        for j in range(d):
            if subset & (1 << j):
                mixed[:, :, j] = target[:, j, None]
        flat = mixed.reshape(-1, d)
        for m, classifier in enumerate(fitted["members"].values()):
            values[:, subset, m] = classifier.predict_proba(flat)[:, 1].reshape(n, len(x)).mean(axis=1)
    shap = np.zeros((n, d, len(fitted["members"])))
    for j in range(d):
        for subset in range(1 << d):
            if subset & (1 << j):
                continue
            size = subset.bit_count()
            factor = math.factorial(size) * math.factorial(d-size-1) / math.factorial(d)
            shap[:, j, :] += factor * (values[:, subset | (1 << j), :] - values[:, subset, :])
    np.testing.assert_allclose(values[:, 0, :] + shap.sum(axis=1), values[:, -1, :], atol=1e-12)
    base = values[:, 0, :] @ fitted["weights"]
    combined = shap @ fitted["weights"]
    np.testing.assert_allclose(base + combined.sum(axis=1), values[:, -1, :] @ fitted["weights"], atol=1e-12)
    return base, combined
