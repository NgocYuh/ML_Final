"""Xuất dữ liệu đúng thứ tự đưa vào mô hình cuối cùng."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


def export_processed(folder, X, y, train, test, U, V):
    indices = np.r_[train, test]
    if not np.array_equal(np.sort(indices), np.arange(len(X))):
        raise ValueError("Các tập phải rời nhau và bao phủ toàn bộ dữ liệu")
    medians = X.iloc[train].median()
    filled = X.fillna(medians)
    fit = filled.iloc[train]
    mean = fit.mean()
    scale = fit.std(ddof=0).replace(0, 1)
    stats = pd.DataFrame({"median": medians, "mean": mean, "scale": scale})
    cleaned = filled.iloc[indices].reset_index(drop=True)
    assert np.isfinite(cleaned.to_numpy()).all()
    np.testing.assert_allclose(
        ((cleaned - mean) / scale).values, np.vstack([U, V]), atol=1e-10
    )
    cleaned["married_binary"] = y[indices]
    cleaned["split"] = np.where(np.arange(len(indices)) < len(train), "train", "test")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "RWAS_processed.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:

        def save(name, frame):
            archive.writestr(name, frame.to_csv(index=False).encode("utf-8-sig"))

        save("cleaned.csv", cleaned)
        save(
            "train_scaled.csv",
            pd.DataFrame(U, columns=X.columns).assign(married_binary=y[train]),
        )
        save(
            "test_scaled.csv",
            pd.DataFrame(V, columns=X.columns).assign(married_binary=y[test]),
        )
        save("preprocessing.csv", stats.rename_axis("feature").reset_index())
        archive.writestr(
            "README.txt",
            """RWAS • Nhóm 13
cleaned.csv gồm 16 biến sau điền thiếu, nhãn và cột phân tập. Không dùng split hay married_binary làm biến đầu vào.
-1 = chưa từng kết hôn, +1 = đã từng kết hôn.
train_scaled.csv và test_scaled.csv là đầu vào đã chuẩn hóa cùng nhãn của mô hình cuối.
preprocessing.csv lưu trung vị, trung bình và độ lệch chuẩn tính trên train.
Để đánh giá chéo, chạy lại quy trình từ RWAS.zip để tính các tham số riêng cho mỗi fold.
""",
        )
    return target
