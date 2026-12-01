import numpy as np

def expected_value_discrete(x, p):
    x_arr = np.asarray(x, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    return float(np.dot(x_arr, p_arr))
