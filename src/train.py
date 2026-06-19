"""Trening i ocena klasyfikatora przysiadu.

Bierze cechy z data/train.csv, trenuje Random Forest, ocenia na data/test.csv
(accuracy, raport per klasa, confusion matrix) i zapisuje model do models/model.pkl.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

CLASSES = ["good", "bad_back", "bad_heel"]


def load(split: str):
    df = pd.read_csv(DATA / f"{split}.csv")
    X = df.drop(columns=["label"]).values
    y = df["label"].values
    return X, y, list(df.columns[:-1])


def make_clf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=8,          # plytkie drzewa, zeby mniej przeuczac
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced",
    )


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)

    bysource = "--bysource" in sys.argv
    train_split = "_bysource_train" if bysource else "train"
    test_split = "_bysource_test" if bysource else "test"

    X_train, y_train, feature_names = load(train_split)
    X_test, y_test, _ = load(test_split)
    mode = "WG ŹRÓDŁA (cross-domain)" if bysource else "STRATYFIKOWANY (jeden rozkład)"
    print(f"Podział: {mode}")
    print(f"Trening: {len(X_train)} próbek | Test: {len(X_test)} próbek")

    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(make_clf(), X_all, y_all, cv=cv)
    print(f"\n5-fold CV accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    clf = make_clf()
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n=== WYNIKI NA ZBIORZE TESTOWYM ===")
    print(f"Accuracy: {acc:.4f}\n")
    print(classification_report(y_test, y_pred, labels=CLASSES, digits=3))

    print("Confusion matrix (wiersze = prawda, kolumny = predykcja):")
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
    print("            " + "  ".join(f"{c:>9s}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"{c:>10s}  " + "  ".join(f"{v:9d}" for v in cm[i]))

    print("\nWażność cech (feature importance):")
    for name, imp in sorted(zip(feature_names, clf.feature_importances_), key=lambda t: -t[1]):
        print(f"  {name:16s} {imp:.3f}")

    if bysource:
        print("\n[--bysource] Tryb raportowy — model i wykres NIE zostały zapisane.")
        return


    joblib.dump(
        {"model": clf, "feature_names": feature_names, "classes": CLASSES},
        MODELS / "model.pkl",
    )
    print(f"\nZapisano model: {MODELS / 'model.pkl'}")

    # confusion matrix jako obrazek do dokumentacji
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
        disp.plot(cmap="Blues", values_format="d")
        plt.title(f"Confusion matrix (acc={acc:.3f})")
        plt.tight_layout()
        out_png = DOCS / "confusion_matrix.png"
        plt.savefig(out_png, dpi=120)
        print(f"Zapisano wykres: {out_png}")
    except Exception as e:  # noqa: BLE001
        print(f"(Pominięto wykres: {e})")


if __name__ == "__main__":
    main()
