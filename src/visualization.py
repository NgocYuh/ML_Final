import matplotlib.pyplot as plt
import numpy as np

from .svm_smo import KernelSVM

names = ["Chưa từng", "Đã từng"]
colors = ["#265681", "#ba572e"]


def plot_eda(X, y):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    counts = np.array([(y == i).sum() for i in [-1, 1]])
    bars = ax[0].barh(names, counts, color=colors)
    ax[0].bar_label(
        bars, labels=[f"{n:,} ({n / len(y):.1%})" for n in counts], padding=5
    )
    ax[0].set(xlim=(0, 7400), xlabel="Số người", title="Số người theo nhóm hôn nhân")
    for i, label, color in zip([-1, 1], names, colors):
        ax[1].hist(
            X.age[y == i],
            bins=np.arange(18, 105, 5),
            histtype="step",
            lw=2,
            color=color,
            label=label,
        )
    ax[1].set(title="Phân bố tuổi theo nhóm", xlabel="Tuổi", ylabel="Số người")
    ax[1].legend()
    return fig


def plot_toy():
    toy = np.array([[1.0, 1.0], [3.0, 1.0]])
    labels = np.array([-1, 1])
    demo = KernelSVM("linear", 1, 1).fit(toy, labels)
    assert np.allclose(demo.coef, [-0.5, 0.5]) and np.isclose(demo.b, -2)
    assert demo.predict(np.array([[4.0, 2.0]]))[0] == 1
    fig, ax = plt.subplots(figsize=(7, 2.6), layout="constrained")
    ax.axvspan(1, 3, color="#e3eef5")
    for t in [1, 2, 3]:
        ax.axvline(t, ls="-" if t == 2 else "--", color="#265681")
    ax.scatter(*toy.T, c=colors, s=130, edgecolors="black", label="Hai support vectors")
    ax.scatter(4, 2, marker="*", s=190, color=colors[1], label="Điểm mới (+1)")
    ax.set(
        xlim=(0, 5),
        ylim=(0, 3),
        xlabel="Tọa độ 1",
        ylabel="Tọa độ 2",
        title="Biên quyết định x₁ = 2 và hai lề",
    )
    ax.legend(loc="upper left")
    return fig


def plot_results(cm, summary):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    left.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            left.text(
                j,
                i,
                f"{[['TN', 'FP'], ['FN', 'TP']][i][j]} = {cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() * 0.55 else "black",
                fontsize=12,
            )
    left.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=names,
        yticklabels=names,
        xlabel="Dự đoán",
        ylabel="Thực tế",
        title="Ma trận nhầm lẫn",
    )
    bars = right.barh(
        summary.index,
        summary.MacroF1,
        color=["#92a1ab", colors[0], colors[1], colors[1]],
    )
    right.bar_label(bars, fmt="%.3f", padding=4)
    right.set(xlim=(0, 1), title="Macro F1 khi thay đổi đầu vào")
    return fig


def plot_cv(cv):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained", sharey=True)
    for ax, k in zip(axes, ["linear", "poly", "rbf"]):
        for (g, d), part in cv[cv.kernel == k].groupby(["gamma", "degree"]):
            label = "Linear" if k == "linear" else f"γ={g:.4f}"
            if k == "poly":
                label += f", d={d}"
            line = part.sort_values("C")
            ax.plot(line.C, line.MacroF1, "o-", label=label)
        ax.set(xscale="log", title=k.upper(), xlabel="C")
        ax.minorticks_off()
        ax.set_xticks([0.25, 1, 4], ["0.25", "1", "4"])
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Macro F1 trung bình")
    return fig


def plot_roc(points):
    fpr, tpr, auc = points
    fig, ax = plt.subplots(figsize=(5, 3.4), layout="constrained")
    ax.plot(fpr, tpr, color=colors[0], label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(
        xlabel="Tỷ lệ dương giả", ylabel="Tỷ lệ dương thật", title="ROC trên tập test"
    )
    ax.legend()
    return fig
