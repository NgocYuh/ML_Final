"""Minh họa hình học độc lập với dữ liệu RWAS."""

import matplotlib.pyplot as plt
import numpy as np

from .kernels import kernel_matrix
from .svm_smo import KernelSVM


def manual_examples():
    x, z = np.array([[1.0, 1.0]]), np.array([[3.0, 1.0]])
    return {
        k: kernel_matrix(x, z, k, 0.5, 2).item()
        for k in ("linear", "poly", "rbf")
    }


def plot_boundaries():
    rng = np.random.default_rng(42)
    t = np.linspace(0, np.pi, 50)
    upper = np.column_stack([np.cos(t), np.sin(t)])
    lower = np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])
    points = np.vstack([upper, lower]) + rng.normal(0, 0.075, (100, 2))
    labels = np.repeat([-1, 1], 50)
    xx, yy = np.meshgrid(np.linspace(-1.35, 2.35, 220), np.linspace(-0.9, 1.4, 150))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained", sharey=True)
    settings = [
        ("linear", "Linear", 1, 2),
        ("poly", "Polynomial  ·  d = 3, γ = 1", 1, 3),
        ("rbf", "RBF  ·  γ = 2", 2, 2),
    ]
    for ax, (k, title, gamma, degree) in zip(axes, settings):
        svm = KernelSVM(k, 4, gamma, degree).fit(points, labels)
        scores = svm.decision_function(grid).reshape(xx.shape)
        ax.contourf(xx, yy, scores, levels=[-np.inf, 0, np.inf], colors=["#dceafa", "#fce7d6"])
        ax.contour(xx, yy, scores, levels=[0], colors="#162e47", linewidths=1.7)
        for sign, color, marker in [(-1, "#175993", "o"), (1, "#ae441d", "^")]:
            ax.scatter(*points[labels == sign].T, c=color, s=29, marker=marker,
                       edgecolor="white", linewidth=0.5, label=f"Lớp {sign:+d}")
        ax.set(title=title, xlabel="Tọa độ 1", aspect="equal")
    axes[0].set_ylabel("Tọa độ 2")
    axes[0].legend(loc="lower left", fontsize=8)
    return fig
