"""Liczenie cech geometrycznych z punktow pozy.

Z 33 landmarkow MediaPipe robimy maly wektor liczb (katy, proporcje),
ktory nie zalezy od rozdzielczosci zdjecia ani gdzie stoi czlowiek w kadrze.

Cechy celuja w dwa bledy przysiadu:
- plecy (kat tulowia, krzywizna) -> klasa bad_back
- pieta (oderwana od podlogi)    -> klasa bad_heel
reszta (kat kolana, podudzia, glebokosc) to cechy pomocnicze.
"""

from __future__ import annotations

import numpy as np

from pose_extraction import PoseResult

FEATURE_NAMES = [
    "trunk_angle",       # kat tulowia od pionu (0 = pionowo, 90 = poziomo)
    "back_curvature",    # roznica katow gornej i dolnej czesci plecow
    "heel_lift",         # uniesienie piety nad palce (+ = pieta w gorze)
    "knee_angle",        # kat w kolanie (biodro-kolano-kostka)
    "shin_angle",        # kat podudzia od pionu
    "hip_knee_ratio",    # stosunek wysokosci bioder do kolan = glebokosc
]

def _angle_to_vertical(v: np.ndarray) -> float:
    """Kat wektora wzgledem pionu (stopnie). 0 = pionowo, 90 = poziomo."""
    vx, vy = float(v[0]), float(v[1])
    return float(np.degrees(np.arctan2(abs(vx), abs(vy) + 1e-9)))

def _angle_three_points(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Kat w punkcie b dla trojki a-b-c (stopnie)."""
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))

def _pick_side(pose: PoseResult) -> str:
    left_keys = ["left_hip", "left_knee", "left_ankle", "left_heel", "left_foot_index"]
    right_keys = ["right_hip", "right_knee", "right_ankle", "right_heel", "right_foot_index"]
    left_vis = np.mean([pose.visibility(k) for k in left_keys])
    right_vis = np.mean([pose.visibility(k) for k in right_keys])
    return "left" if left_vis >= right_vis else "right"

def _body_height(pose: PoseResult) -> float:
    ys = pose.landmarks[:, 1]
    return float(ys.max() - ys.min()) + 1e-9

# ponizej tego progu widocznosci uznajemy stope za niepewna
FOOT_VIS_MIN = 0.5

def _side_heel_lift(pose: PoseResult, side: str, height: float) -> "float | None":
    """Uniesienie piety dla jednej stopy (+ = pieta w gorze) albo None.

    None gdy pieta/palce sa za slabo widoczne (zaslonieta stopa).
    """
    if pose.visibility(f"{side}_heel") < FOOT_VIS_MIN or pose.visibility(f"{side}_foot_index") < FOOT_VIS_MIN:
        return None
    heel = pose.point(f"{side}_heel")
    toe = pose.point(f"{side}_foot_index")
    # y rosnie w dol: uniesiona pieta ma mniejsze y niz palce -> wynik dodatni
    return float((toe[1] - heel[1]) / height)


def heel_lift_worst(pose: PoseResult, height: float, fallback_side: str) -> float:
    """Najwieksze uniesienie piety z obu stop (z bramka widocznosci).

    Dzieki temu lapiemy blad nawet jak oderwana jest tylko dalsza stopa.
    Jak obie stopy slabo widoczne, liczymy na stronie fallback_side.
    """
    lifts = [
        v
        for v in (
            _side_heel_lift(pose, "left", height),
            _side_heel_lift(pose, "right", height),
        )
        if v is not None
    ]
    if lifts:
        return max(lifts)

    heel = pose.point(f"{fallback_side}_heel")
    toe = pose.point(f"{fallback_side}_foot_index")
    return float((toe[1] - heel[1]) / height)


def compute_features(pose: PoseResult) -> "np.ndarray | None":
    """Zwraca wektor cech (dlugosc == len(FEATURE_NAMES)) albo None jak brakuje danych."""
    side = _pick_side(pose)
    s = side

    try:
        shoulder = pose.point(f"{s}_shoulder")
        hip = pose.point(f"{s}_hip")
        knee = pose.point(f"{s}_knee")
        ankle = pose.point(f"{s}_ankle")
        heel = pose.point(f"{s}_heel")
        toe = pose.point(f"{s}_foot_index")
        nose = pose.point("nose")
    except KeyError:
        return None

    height = _body_height(pose)

    # kat tulowia: wektor biodro = bark wzgledem pionu
    trunk_angle = _angle_to_vertical(shoulder - hip)

    # 2. krzywizna plecow: roznica kata gornego odcinka (bark-glowa)
    #    i dolnego (biodro-bark). duza roznica = zaokraglone plecy
    upper = _angle_to_vertical(nose - shoulder)
    lower = _angle_to_vertical(shoulder - hip)
    back_curvature = abs(upper - lower)

    # 3. uniesienie piety - najgorsza wartosc z obu stop
    heel_lift = heel_lift_worst(pose, height, fallback_side=s)

    # 4. kat kolana (biodro-kolano-kostka)
    knee_angle = _angle_three_points(hip, knee, ankle)

    # 5. kat podudzia (kostka-kolano) od pionu
    shin_angle = _angle_to_vertical(knee - ankle)

    # 6. glebokosc - jak nisko biodra wzgledem kolan
    hip_knee_ratio = float((hip[1] - knee[1]) / height)

    return np.array(
        [trunk_angle, back_curvature, heel_lift, knee_angle, shin_angle, hip_knee_ratio],
        dtype=np.float32,
    )


if __name__ == "__main__":
    import sys

    from pose_extraction import extract_pose

    if len(sys.argv) < 2:
        print("Uzycie: python features.py <sciezka_do_zdjecia>")
        sys.exit(1)

    pose = extract_pose(sys.argv[1])
    if pose is None:
        print("Nie wykryto sylwetki.")
        sys.exit(0)

    feats = compute_features(pose)
    for name, val in zip(FEATURE_NAMES, feats):
        print(f"  {name:16s} = {val:7.3f}")
