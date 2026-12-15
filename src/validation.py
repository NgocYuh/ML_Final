"""Đối chứng sau khi mô hình tự viết đã hoàn thành dự đoán."""

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.svm import SVC

from .metrics import class_report, confusion, evaluate, roc


def validate(U, yt, V, ye, model, pred):
    ref = SVC(
        kernel=model.k, C=model.C, gamma=model.g, degree=model.d, coef0=1, tol=model.tol
    )
    control = ref.fit(U, yt).predict(V)
    assert np.array_equal(
        confusion(ye, pred), confusion_matrix(ye, pred, labels=[-1, 1])
    )
    score = model.decision_function(V)
    assert np.isclose(roc(ye, score)[2], roc_auc_score(ye, score))
    assert np.isclose(
        evaluate(ye, pred)["MacroF1"], f1_score(ye, pred, average="macro")
    )
    expected = precision_recall_fscore_support(
        ye, pred, labels=[-1, 1], zero_division=0
    )
    rows = class_report(ye, pred)
    for key, values in zip(("Precision", "Recall", "F1", "Support"), expected):
        assert np.allclose([row[key] for row in rows], values)
    assert np.isclose(evaluate(ye, pred)["Balanced"], balanced_accuracy_score(ye, pred))
    return np.mean(control == pred)
