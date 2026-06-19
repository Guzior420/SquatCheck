"""Pomost zdjecie -> wideo.

Model jest trenowany na zdjeciach z dolnej fazy przysiadu. Dla nagrania
przelatujemy klatki, liczymy w kazdej kat kolana i wybieramy klatke
najglebszego przysiadu (najmniejszy kat kolana = najwieksze zgiecie),
na ktorej potem odpalamy klasyfikator.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from features import FEATURE_NAMES, compute_features
from pose_extraction import extract_pose


@dataclass
class DeepestFrame:
    frame_index: int
    image_bgr: np.ndarray
    features: np.ndarray
    knee_angle: float


def _knee_angle(features) -> float:
    return float(features[FEATURE_NAMES.index("knee_angle")])


def select_deepest_frame(video_path: str, sample_every: int = 3) -> "DeepestFrame | None":
    """Znajduje klatke najglebszego przysiadu.

    sample_every: co ktora klatka jest analizowana (zeby bylo szybciej).
    Zwraca DeepestFrame albo None jak nigdzie nie wykryto pozy.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    best: "DeepestFrame | None" = None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % sample_every == 0:
                pose = extract_pose(frame)
                if pose is not None:
                    feats = compute_features(pose)
                    if feats is not None:
                        ka = _knee_angle(feats)
                        # najglebszy przysiad = najmniejszy kat kolana
                        if best is None or ka < best.knee_angle:
                            best = DeepestFrame(
                                frame_index=idx,
                                image_bgr=frame.copy(),
                                features=feats,
                                knee_angle=ka,
                            )
            idx += 1
    finally:
        cap.release()

    return best


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Użycie: python video.py <ścieżka_do_wideo>")
        sys.exit(1)

    res = select_deepest_frame(sys.argv[1])
    if res is None:
        print("Nie wykryto pozy w żadnej klatce.")
    else:
        print(f"Najgłębsza klatka: #{res.frame_index}, kąt kolana = {res.knee_angle:.1f}°")
