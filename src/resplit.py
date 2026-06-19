"""Stratyfikowany podzial train/test z jednego rozkladu.

Pierwotne foldery bazy (dataset_train* / dataset_test*) sa z roznych sesji
nagraniowych, co daje covariate shift miedzy zbiorami. Skrypt skleja obie
czesci (zachowane jako data/_bysource_{train,test}.csv) i robi nowy losowy
podzial stratyfikowany po klasach. Zdjecia sa niezalezne i nie ma duplikatow
miedzy zbiorami, wiec nie ma wycieku danych.

Podzial "wg zrodla" zostaje na potrzeby raportu cross-domain (train.py --bysource).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

TEST_SIZE = 0.25
SEED = 42


def main() -> None:
    src_train = DATA / "_bysource_train.csv"
    src_test = DATA / "_bysource_test.csv"
    if not (src_train.exists() and src_test.exists()):
        src_train.write_bytes((DATA / "train.csv").read_bytes())
        src_test.write_bytes((DATA / "test.csv").read_bytes())

    a = pd.read_csv(src_train)
    b = pd.read_csv(src_test)
    pool = pd.concat([a, b], ignore_index=True)

    feats = [c for c in pool.columns if c != "label"]
    before = len(pool)
    pool = pool.drop_duplicates(subset=feats).reset_index(drop=True)
    if len(pool) != before:
        print(f"Usunięto {before - len(pool)} zduplikowanych wierszy.")

    train_df, test_df = train_test_split(
        pool, test_size=TEST_SIZE, stratify=pool["label"], random_state=SEED
    )

    train_df.to_csv(DATA / "train.csv", index=False)
    test_df.to_csv(DATA / "test.csv", index=False)

    print(f"Pula: {len(pool)} próbek -> train {len(train_df)} / test {len(test_df)}")
    print("Rozkład klas w teście:")
    print(test_df["label"].value_counts().to_string())
    print(f"\nZapisano: {DATA / 'train.csv'} oraz {DATA / 'test.csv'}")


if __name__ == "__main__":
    main()
