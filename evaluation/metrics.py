"""Evaluation metrics for pain intensity estimation: PCC, ICC, MMAE."""

import numpy as np
from sklearn.metrics import confusion_matrix


def compute_pcc(x, y):
    """Pearson Correlation Coefficient."""
    n = len(x)
    sum_x, sum_y = float(sum(x)), float(sum(y))
    sum_x_sq = sum(v ** 2 for v in x)
    sum_y_sq = sum(v ** 2 for v in y)
    psum = sum(a * b for a, b in zip(x, y))
    num = psum - (sum_x * sum_y / n)
    den = pow((sum_x_sq - sum_x ** 2 / n) * (sum_y_sq - sum_y ** 2 / n), 0.5)
    if den == 0:
        return len(set(x).intersection(set(y))) / len(x)
    return num / den


def compute_icc(x, y):
    """Intra-Class Correlation."""
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    idx = ~(np.isnan(x) | np.isnan(y))
    x, y = x[idx], y[idx]
    n = len(x)
    if n < 3:
        return np.nan
    if np.all(x == y):
        return 1.0
    Sx, Sy = sum(x), sum(y)
    Sxx = sum(x * x)
    Sxy = sum((x + y) ** 2) / 2
    Syy = sum(y * y)
    fact = (Sx + Sy) ** 2 / (n * 2)
    SS_tot = Sxx + Syy - fact
    SS_among = Sxy - fact
    SS_error = SS_tot - SS_among
    MS_error = SS_error / n
    MS_among = SS_among / (n - 1)
    return (MS_among - MS_error) / (MS_among + MS_error)


def compute_mmae(pred, actual):
    """Maximum Mean Absolute Error across classes."""
    cmt = confusion_matrix(actual, pred)
    n = cmt.shape[0]
    cost = np.abs(np.tile(np.linspace(1, n, n), (n, 1)) -
                  np.tile(np.linspace(1, n, n).reshape(n, 1), (1, n)))
    cost = cost.T
    mae = []
    for i in range(n):
        row_sum = np.sum(cmt[i])
        if row_sum > 0:
            mae.append(np.sum(cost[i] * cmt[i]) / row_sum)
    return max(mae) if mae else 0.0
