import numpy as np
import pandas as pd

SEED = 42
limits = dict(
    education=4,
    urban=3,
    engnat=2,
    familysize=30,
    voted=2,
    **{f"TIPI{i}": 7 for i in range(1, 11)},
)
cols = ["age", *limits]


def clean(raw):
    valid = raw.married.isin([1, 2, 3])
    adult = raw.age.between(18, 100)
    sample = raw.loc[valid & adult].drop_duplicates().copy()
    print(
        "Nhãn không hợp lệ",
        (~valid).sum(),
        "· Loại theo tuổi sau lọc nhãn",
        (valid & ~adult).sum(),
    )
    print(
        "Tuổi gốc",
        raw.age.min(),
        "đến",
        raw.age.max(),
        "· Dòng trùng đã loại",
        (valid & adult).sum() - len(sample),
    )
    X = sample[cols].copy()
    before = X.copy()
    for col, upper in limits.items():
        X[col] = X[col].where(X[col].between(1, upper))
    audit = pd.DataFrame(
        {
            "NaN gốc": before.isna().sum(),
            "Mã 0": before.eq(0).sum(),
            "Cần điền": X.isna().sum(),
        }
    )
    print("Tổng số ô cần điền", audit["Cần điền"].sum())

    assert len(X) == 8198 and X.isna().sum().sum() == 787
    y = np.where(sample.married.to_numpy() == 1, -1, 1)
    return X, y, audit


def split_indices(y, size, seed=42):
    # Lấy theo tỷ lệ từng lớp, trộn riêng từng tập.
    rng = np.random.RandomState(seed)
    train, test = [], []
    for label in (-1, 1):
        idx = rng.permutation(np.flatnonzero(y == label))
        n = round(len(idx) * size / len(y))
        train.extend(idx[:n])
        test.extend(idx[n:])
    return rng.permutation(train), rng.permutation(test)


def folds(y, k=5):
    rng = np.random.default_rng(SEED)
    parts = [
        np.array_split(rng.permutation(np.flatnonzero(y == label)), k)
        for label in (-1, 1)
    ]
    for blocks in zip(*parts):
        val = np.concatenate(blocks)
        yield np.setdiff1d(np.arange(len(y)), val), val


def scale_pair(a, b):
    median = np.nanmedian(a, axis=0)
    u, v = [np.where(np.isnan(m), median, m) for m in (a, b)]
    mean, std = u.mean(axis=0), u.std(axis=0)
    std[std == 0] = 1
    return (u - mean) / std, (v - mean) / std
