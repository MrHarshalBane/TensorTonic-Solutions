from typing import List
import numpy as np


def linear_regression_closed_form(
    X: List[List[float]],
    y: List[float],
) -> List[float]:
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    xtx = X_arr.T @ X_arr
    xty = X_arr.T @ y_arr
    w = np.linalg.inv(xtx) @ xty

    return w.tolist()