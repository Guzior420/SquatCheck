"""Spiecie calego pipeline'u: obraz/cechy -> predykcja + wyjasnienie + rysunek.

Wspoldzielone przez apke Streamlit i testy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np

from features import _body_height, _pick_side, _side_heel_lift, compute_features
from pose_extraction import PoseResult, extract_pose_upright
from rules import HEEL_LIFT_MAX, Explanation, explain

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.pkl"

SKELETON_CHAIN = [
    ("shoulder", "hip"),
    ("hip", "knee"),
    ("knee", "ankle"),
    ("ankle", "heel"),
    ("heel", "foot_index"),
    ("ankle", "foot_index"),
]

LEG_CHAIN = [
    ("hip", "knee"),
    ("knee", "ankle"),
    ("ankle", "heel"),
    ("heel", "foot_index"),
    ("ankle", "foot_index"),
]
LEG_JOINTS = ["knee", "ankle", "heel", "foot_index"]

# tylna noga rysowana tylko gdy jej najslabszy staw jest pewnie wykryty.
# w czystym profilu tylne kolano ma niska widocznosc (~0.3) -> noga sie nie
# rysuje. gdy tylna noga jest rozstawiona i wszystkie stawy sa pewne -> rysujemy.
BACK_LEG_VIS_MIN = 0.6


@dataclass
class Prediction:
    label: str
    confidence: float
    explanation: Explanation
    annotated_bgr: np.ndarray


_bundle = None


def _load_model():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Brak modelu {MODEL_PATH}. Uruchom najpierw: python train.py"
            )
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def _draw_skeleton(image_bgr: np.ndarray, pose: PoseResult, label: str) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    out = image_bgr.copy()

    side = _pick_side(pose)

    def px(name: str):
        x, y = pose.point(name)
        return int(x * w), int(y * h)

    for a, b in SKELETON_CHAIN:
        try:
            cv2.line(out, px(f"{side}_{a}"), px(f"{side}_{b}"), (0, 200, 0), 2)
        except KeyError:
            pass
    for joint in ("shoulder", "hip", "knee", "ankle", "heel", "foot_index"):
        try:
            cv2.circle(out, px(f"{side}_{joint}"), 4, (0, 200, 0), -1)
        except KeyError:
            pass

    back = "right" if side == "left" else "left"
    back_vis_min = min(pose.visibility(f"{back}_{j}") for j in LEG_JOINTS)
    if back_vis_min >= BACK_LEG_VIS_MIN:
        for a, b in LEG_CHAIN:
            try:
                cv2.line(out, px(f"{back}_{a}"), px(f"{back}_{b}"), (0, 200, 0), 2)
            except KeyError:
                pass
        for joint in LEG_JOINTS:
            try:
                cv2.circle(out, px(f"{back}_{joint}"), 4, (0, 200, 0), -1)
            except KeyError:
                pass

    if label == "bad_heel":
        marked = False
        for sd in ("left", "right"):
            lift = _side_heel_lift(pose, sd, _body_height(pose))
            if lift is not None and lift > HEEL_LIFT_MAX:
                try:
                    cv2.circle(out, px(f"{sd}_heel"), 12, (0, 0, 255), 3)
                    marked = True
                except KeyError:
                    pass
        if not marked:
            try:
                cv2.circle(out, px(f"{side}_heel"), 12, (0, 0, 255), 3)
            except KeyError:
                pass
    elif label == "bad_back":
        try:
            cv2.line(out, px(f"{side}_shoulder"), px(f"{side}_hip"), (0, 0, 255), 4)
        except KeyError:
            pass

    return out


def predict_from_pose(image_bgr: np.ndarray, pose: PoseResult, features: np.ndarray) -> Prediction:
    bundle = _load_model()
    model = bundle["model"]

    proba = model.predict_proba([features])[0]
    classes = list(model.classes_)
    best_i = int(np.argmax(proba))
    label = classes[best_i]
    conf = float(proba[best_i])

    exp = explain(label, features)
    annotated = _draw_skeleton(image_bgr, pose, label)
    return Prediction(label=label, confidence=conf, explanation=exp, annotated_bgr=annotated)


def predict_image(image_bgr: np.ndarray) -> "Prediction | None":
    oriented = extract_pose_upright(image_bgr)
    if oriented is None:
        return None
    upright_bgr, pose = oriented
    feats = compute_features(pose)
    if feats is None:
        return None
    return predict_from_pose(upright_bgr, pose, feats)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Użycie: python predict.py <ścieżka_do_zdjęcia>")
        sys.exit(1)

    from pose_extraction import _imread_exif

    img = _imread_exif(sys.argv[1])
    pred = predict_image(img)
    if pred is None:
        print("Nie wykryto sylwetki.")
    else:
        print(f"{pred.explanation.title}  (pewność {pred.confidence:.0%})")
        print(f"  {pred.explanation.reason}")
        print(f"  Wskazówka: {pred.explanation.advice}")
