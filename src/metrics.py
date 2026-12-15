import numpy as np


def evaluate(y, p):
    tn, fp, fn, tp = [
        int(((y == a) & (p == b)).sum()) for a in [-1, 1] for b in [-1, 1]
    ]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    fn_class = 2 * tn / max(2 * tn + fp + fn, 1)
    return {
        "Accuracy": (tp + tn) / len(y),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "MacroF1": (f1 + fn_class) / 2,
        "Balanced": (recall + tn / max(tn + fp, 1)) / 2,
    }


def confusion(y, p):
    return np.array([[np.sum((y == i) & (p == j)) for j in [-1, 1]] for i in [-1, 1]])


def roc(y, score):
    # Nhóm các điểm bằng nhau trước khi hạ ngưỡng.
    idx = np.argsort(-score)
    ends = np.r_[np.diff(score[idx]) != 0, True]
    tp = np.r_[0, np.cumsum(y[idx] == 1)[ends]]
    fp = np.r_[0, np.cumsum(y[idx] == -1)[ends]]
    tpr, fpr = tp / tp[-1], fp / fp[-1]
    auc = np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2)
    return fpr, tpr, auc


def class_report(y, p):
    """Tính lần lượt từng lớp như lớp đích, theo thứ tự -1, +1."""
    rows = []
    for label, name in [(-1, "Chưa từng kết hôn"), (1, "Đã từng kết hôn")]:
        actual, predicted = y == label, p == label
        hits = int(np.count_nonzero(actual & predicted))
        support, chosen = int(actual.sum()), int(predicted.sum())
        rows.append(
            {
                "Class": name,
                "Support": support,
                "Predicted": chosen,
                "Correct": hits,
                "Precision": hits / max(chosen, 1),
                "Recall": hits / max(support, 1),
                "F1": 2 * hits / max(support + chosen, 1),
            }
        )
    return rows
