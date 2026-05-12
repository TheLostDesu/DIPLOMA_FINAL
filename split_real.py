from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

REAL_IN = "data/real_dataset_v2.csv"
REAL_TRAIN = "data/real_train_v2.csv"
REAL_HOLDOUT = "data/real_holdout_v2.csv"
SEED = 42


def main():
    df = pd.read_csv(REAL_IN)
    key = df["label"].astype(str) + "|" + df["scenario"].fillna("?")
    train_df, holdout_df = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=key
    )
    train_df.to_csv(REAL_TRAIN, index=False)
    holdout_df.to_csv(REAL_HOLDOUT, index=False)
    print(f"train  : {len(train_df)} rows -> {REAL_TRAIN}")
    print(f"holdout: {len(holdout_df)} rows -> {REAL_HOLDOUT}")
    for sc in sorted(df["scenario"].dropna().unique()):
        t = (train_df["scenario"] == sc).sum()
        h = (holdout_df["scenario"] == sc).sum()
        print(f"  {sc:<25} train={t:>4} holdout={h:>4}")


if __name__ == "__main__":
    main()
