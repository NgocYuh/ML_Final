import numpy as np

from .kernels import kernel_matrix


class KernelSVM:
    def __init__(self, k, C, g, d=2, tol=1e-4):
        self.k, self.C, self.g, self.d, self.tol = k, C, g, d, tol

    def fit(self, x, y):
        if set(y) != {-1, 1} or self.C <= 0 or self.g <= 0 or self.d < 1:
            raise ValueError("Kiểm tra nhãn ±1, C, gamma và degree")
        if len(x) != len(y) or not np.isfinite(x).all():
            raise ValueError("Dữ liệu chưa hợp lệ")
        K = kernel_matrix(x, x, self.k, self.g, self.d)
        diag = K.diagonal()
        alpha = np.zeros(len(y))
        h = y.astype(float).copy()  # y - K @ (alpha*y)
        pos = y > 0
        for step in range(200000):
            up = np.where(pos, self.C - alpha, alpha)
            down = np.where(pos, alpha, self.C - alpha)
            i = np.argmax(np.where(up > 1e-10, h, -np.inf))
            low = down > 1e-10
            gap = h[i] - h[low].min()
            if gap < self.tol:
                break
            # Mức tăng hàm mục tiêu là δ Δh − δ² η / 2.
            eta = np.maximum(diag[i] + diag - 2 * K[i], 1e-12)
            diff = h[i] - h
            amount = np.minimum(np.minimum(up[i], down), np.maximum(diff, 0) / eta)
            j = np.argmax(np.where(low, amount * (diff - 0.5 * amount * eta), -np.inf))
            delta = amount[j]
            alpha[i] += delta * y[i]
            alpha[j] -= delta * y[j]
            h -= delta * (K[i] - K[j])
        else:
            raise RuntimeError("SMO chưa hội tụ")
        assert (
            abs(alpha @ y) < 1e-6
            and alpha.min() > -1e-8
            and alpha.max() <= self.C + 1e-8
        )
        self.alpha = alpha.copy()
        self.b = h[i] - gap / 2
        sv = alpha > 1e-10
        self.support, self.coef = x[sv], alpha[sv] * y[sv]
        self.steps, self.gap = step, gap
        return self

    def decision_function(self, x):
        return (
            kernel_matrix(x, self.support, self.k, self.g, self.d) @ self.coef + self.b
        )

    def predict(self, x):
        return np.where(self.decision_function(x) >= 0, 1, -1)
