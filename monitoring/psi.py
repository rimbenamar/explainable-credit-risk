"""Population Stability Index on signed SHAP contributions."""
import numpy as np


def psi(reference, current, bins=10, epsilon=1e-6):
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if not len(reference) or not len(current) or not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("Finite, non-empty samples required")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) == 1:
        v = edges[0]
        edges = [-np.inf, v - 1e-9, v + 1e-9, np.inf]
    else:
        edges = np.r_[-np.inf, edges[1:-1], np.inf]
    a = np.histogram(reference, edges)[0].astype(float) + epsilon
    b = np.histogram(current, edges)[0].astype(float) + epsilon
    a, b = a / a.sum(), b / b.sum()
    return float(np.sum((b - a) * np.log(b / a)))


def status(value):
    return "alert" if value >= .25 else "watch" if value >= .1 else "stable"
