import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .metrics import evaluate
from .preprocessing import folds, scale_pair, split_indices
from .svm_smo import KernelSVM


def configurations():
    for kernel in ["linear", "poly", "rbf"]:
        for C in [0.25, 1.0, 4.0]:
            for gamma in [1 / 16] if kernel == "linear" else [1 / 64, 1 / 16]:
                for degree in [2, 3] if kernel == "poly" else [2]:
                    yield kernel, C, gamma, degree


def search(A, y, train, n=650):
    # Tất cả cấu hình dùng chung mẫu con và cùng 5 fold.
    sub = train[split_indices(y[train], n)[0]]
    batches = []
    for a, b in folds(y[sub]):
        i, j = sub[a], sub[b]
        u, v = scale_pair(A[i], A[j])
        batches.append((u, y[i], v, y[j]))
    rows = []
    with threadpool_limits(limits=1):
        for cfg in configurations():
            scores = []
            for u, t, v, q in batches:
                model = KernelSVM(*cfg, tol=1e-3).fit(u, t)
                scores.append(evaluate(q, model.predict(v)))
            f = pd.DataFrame(scores)
            k, c, g, d = cfg
            rows.append(
                dict(
                    kernel=k,
                    C=c,
                    gamma=g,
                    degree=d,
                    SD=f.MacroF1.std(),
                    **f.mean().to_dict(),
                )
            )
    cv = pd.DataFrame(rows).sort_values(["MacroF1", "Accuracy"], ascending=False)
    w = cv.iloc[0]
    return cv, (w.kernel, float(w.C), float(w.gamma), int(w.degree))


def final_models(U, V, yt, cfg):
    with threadpool_limits(limits=1):
        model = KernelSVM(*cfg).fit(U, yt)
        pred = model.predict(V)
        majority = 1 if (yt == 1).sum() > len(yt) / 2 else -1
        runs = {"Luôn chọn lớp đa số": np.full(len(V), majority), "Đủ 16 biến": pred}
        for label, sl in [("Chỉ tuổi", slice(0, 1)), ("Bỏ tuổi", slice(1, None))]:
            runs[label] = KernelSVM(*cfg).fit(U[:, sl], yt).predict(V[:, sl])
    return model, runs
