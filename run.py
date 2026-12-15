"""Chạy từ Final_Project. Dùng RWAS_ZIP khi có bản lưu ngoại tuyến."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.boundaries import plot_boundaries
from src.data_loader import load_raw
from src.experiments import final_models, search
from src.export_data import export_processed
from src.metrics import class_report, confusion, evaluate, roc
from src.preprocessing import clean, scale_pair, split_indices
from src.validation import validate
from src.visualization import plot_cv, plot_eda, plot_results, plot_roc, plot_toy

if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results"
    for part in ("tables", "figures"):
        (out / part).mkdir(exist_ok=True, parents=True)
    raw, book, source = load_raw(os.getenv("RWAS_ZIP"))
    X, y, audit = clean(raw)
    A = X.to_numpy(float)
    train, test = split_indices(y, int(0.8 * len(y)))
    keys = pd.util.hash_pandas_object(X, index=False).to_numpy()
    assert not np.isin(keys[train], keys[test]).any()
    U, V = scale_pair(A[train], A[test])
    yt, ye = y[train], y[test]
    print(export_processed(out / "processed", X, y, train, test, U, V))
    cv, cfg = search(A, y, train)
    model, runs = final_models(U, V, yt, cfg)
    pred = runs["Đủ 16 biến"]
    agreement = validate(U, yt, V, ye, model, pred)
    cm = confusion(ye, pred)
    summary = pd.DataFrame({k: evaluate(ye, p) for k, p in runs.items()}).T
    report = pd.DataFrame(class_report(ye, pred)).set_index("Class")
    report.to_csv(out / "tables" / "per_class.csv", encoding="utf-8-sig")
    curve = roc(ye, model.decision_function(V))
    details = pd.DataFrame(
        [
            {
                "source": source,
                "kernel": model.k,
                "C": model.C,
                "gamma": model.g,
                "degree": model.d,
                "steps": model.steps,
                "gap": model.gap,
                "support": len(model.support),
                "agreement": agreement,
                "auc": curve[2],
            }
        ]
    )
    for name, table in [
        ("audit", audit),
        ("cv", cv),
        ("summary", summary),
        ("confusion", pd.DataFrame(cm, index=[-1, 1], columns=[-1, 1])),
        ("model", details),
    ]:
        table.to_csv(
            out / "tables" / (name + ".csv"),
            encoding="utf-8-sig",
            index=name not in ("cv", "model"),
        )
    for name, fig in [
        ("eda", plot_eda(X, y)),
        ("toy", plot_toy()),
        ("boundaries", plot_boundaries()),
        ("cv", plot_cv(cv)),
        ("test", plot_results(cm, summary)),
        ("roc", plot_roc(curve)),
    ]:
        fig.savefig(out / "figures" / (name + ".png"), dpi=150)
        plt.close(fig)
    print(details.to_string(), summary.to_string(), cm, sep="\n")
