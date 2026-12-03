import numpy as np


def entropy_node(y) -> float:
  y_arr = np.asarray(y)

  if y_arr.size == 0:
    return 0.0

  _, counts = np.unique(y_arr, return_counts=True)
  probabilities = counts / y_arr.size
  entropy = -np.sum(probabilities * np.log2(probabilities))

  return float(np.abs(entropy))
