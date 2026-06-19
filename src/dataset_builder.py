"""Budowa zbioru cech z bazy zdjec.

Leci po folderach w database/, dla kazdego zdjecia wykrywa poze i liczy
wektor cech, a wynik zapisuje do CSV.

Mapowanie folderow na 3 klasy:
    good      -> poprawny przysiad
    bad_back  -> zgiety kregoslup
    bad_heel  -> oderwana pieta

Tworzy dwa pliki: data/train.csv i data/test.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

from features import FEATURE_NAMES, compute_features
from pose_extraction import extract_pose

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "database"
OUT = ROOT / "data"

TRAIN_SOURCES = [
    ("good", DB / "dataset_train1" / "train" / "Good"),
    ("bad_back", DB / "dataset_train2" / "Bad back"),
    ("bad_heel", DB / "dataset_train2" / "Bad heel"),
]
TEST_SOURCES = [
    ("good", DB / "dataset_test2" / "Good"),
    ("bad_back", DB / "dataset_test1" / "Bad Back"),
    ("bad_heel", DB / "dataset_test1" / "Bad Heel"),
]

IMG_EXT = {".jpg", ".jpeg", ".png"}

def build_split(sources, out_csv: Path) -> dict:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    stats = {"total": 0, "ok": 0, "no_pose": 0, "per_class": {}}

    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURE_NAMES + ["label"])

        for label, folder in sources:
            if not folder.exists():
                print(f"  UWAGA: brak folderu {folder}")
                continue
            files = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG_EXT]
            cls_ok = 0
            for p in files:
                stats["total"] += 1
                pose = extract_pose(str(p))
                if pose is None:
                    stats["no_pose"] += 1
                    continue
                feats = compute_features(pose)
                if feats is None:
                    # poza wykryta, ale za malo punktow zeby policzyc cechy
                    stats["no_pose"] += 1
                    continue
                writer.writerow([f"{v:.5f}" for v in feats] + [label])
                stats["ok"] += 1
                cls_ok += 1
            stats["per_class"][label] = {"files": len(files), "ok": cls_ok}
            print(f"  {label:9s}: {cls_ok}/{len(files)} z wykrytą pozą")

    return stats


def main() -> None:
    print("== Zbiór treningowy ==")
    tr = build_split(TRAIN_SOURCES, OUT / "train.csv")
    print(f"  RAZEM: {tr['ok']}/{tr['total']} (brak pozy: {tr['no_pose']})\n")

    print("== Zbiór testowy ==")
    te = build_split(TEST_SOURCES, OUT / "test.csv")
    print(f"  RAZEM: {te['ok']}/{te['total']} (brak pozy: {te['no_pose']})")

    print(f"\nZapisano: {OUT / 'train.csv'} oraz {OUT / 'test.csv'}")


if __name__ == "__main__":
    main()
