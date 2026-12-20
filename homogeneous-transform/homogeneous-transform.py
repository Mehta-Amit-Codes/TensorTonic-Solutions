import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T = np.asarray(T, dtype=np.float64)
    P = np.asarray(points, dtype=np.float64)
    # [R t; 0 1] @ [p; 1] = R p + t, so no homogeneous column needs to be built.
    # For row vectors: P @ R.T + t. Works for a single (3,) point and an (N, 3) batch.
    return P @ T[:3, :3].T + T[:3, 3]