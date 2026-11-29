import numpy as np


def apply_homogeneous_transform(T, points):
    T = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype=float)

    is_single = pts.ndim == 1
    if is_single:
        pts = pts[np.newaxis, :]  # Convert shape (3,) to (1, 3)

    # Append a column of 1s to form homogeneous coordinates of shape (N, 4)
    ones = np.ones((pts.shape[0], 1), dtype=float)
    pts_h = np.hstack([pts, ones])

    # Multiply (N, 4) @ (4, 4).T and slice the first 3 coordinates
    transformed = (pts_h @ T.T)[:, :3]

    # Return shape (3,) for a single point or (N, 3) for a batch
    return transformed[0] if is_single else transformed
