"""Testy zachowania zewnętrznego cech geometrycznych.

Sprawdzamy, że cechy poprawnie separują jednoznaczne przypadki z bazy:
- na zdjęciu "Bad heel" cecha uniesienia pięty przekracza próg,
- na zdjęciu "Bad back" kąt tułowia jest wyraźnie większy niż w "Good".

Uruchomienie:
    python -m pytest tests/ -v
(lub bez pytest:  python tests/test_features.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import FEATURE_NAMES, compute_features  # noqa: E402
from pose_extraction import extract_pose  # noqa: E402
from rules import HEEL_LIFT_MAX, TRUNK_ANGLE_MAX  # noqa: E402

DB = ROOT / "database"
SAMPLES = ROOT / "samples"


def _feat(path: Path, name: str) -> float:
    pose = extract_pose(str(path))
    assert pose is not None, f"Nie wykryto pozy na {path}"
    feats = compute_features(pose)
    assert feats is not None
    return float(feats[FEATURE_NAMES.index(name)])


def test_bad_heel_lift_above_threshold():
    p = DB / "dataset_train2" / "Bad heel" / "Bad Heel (1).jpg"
    assert _feat(p, "heel_lift") > HEEL_LIFT_MAX


def test_bad_back_trunk_angle_above_good():
    good = _feat(DB / "dataset_train1" / "train" / "Good" / "Good (1).jpg", "trunk_angle")
    bad = _feat(DB / "dataset_train2" / "Bad back" / "Bad Back (1).jpg", "trunk_angle")
    assert bad > good
    assert bad > TRUNK_ANGLE_MAX


def test_orientation_robust_to_rotation():
    """Obrócone zdjęcie (telefon w poziomie) ma dać tę samą predykcję co pionowe.

    Bez auto-orientacji obrót łamie cechy geometryczne (fałszywy bad_heel/bad_back).
    """
    import cv2  # noqa: PLC0415

    from predict import predict_image  # noqa: PLC0415

    img = cv2.imread(str(SAMPLES / "good_1.jpg"))
    assert img is not None
    base = predict_image(img)
    assert base is not None and base.label == "good"

    for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
        pred = predict_image(cv2.rotate(img, rot))
        assert pred is not None
        assert pred.label == base.label, f"obrót {rot}: {pred.label} != {base.label}"


if __name__ == "__main__":
    test_bad_heel_lift_above_threshold()
    test_bad_back_trunk_angle_above_good()
    test_orientation_robust_to_rotation()
    print("OK — testy cech przeszły.")
