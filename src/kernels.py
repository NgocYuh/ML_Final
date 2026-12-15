import numpy as np


def kernel_matrix(x, z, k, g, d=2):
    dot = x @ z.T
    if k == "linear":
        return dot
    if k == "poly":
        return (1 + g * dot) ** d
    if k == "rbf":
        dist = (x * x).sum(1)[:, None] + (z * z).sum(1) - 2 * dot
        return np.exp(-g * np.maximum(0, dist))
    raise ValueError(k)
