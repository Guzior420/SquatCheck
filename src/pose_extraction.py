"""Wyciaganie pozy czlowieka ze zdjecia (MediaPipe Pose).

Wejscie: obraz (sciezka albo tablica BGR z OpenCV).
Wyjscie: 33 landmarki (x, y, z, visibility) znormalizowane do [0,1],
albo None jak nie udalo sie wykryc sylwetki.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose

# indeksy landmarkow ktorych uzywamy (numeracja wg MediaPipe Pose)
LANDMARK = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}


@dataclass
class PoseResult:
    landmarks: np.ndarray

    def point(self, name: str) -> np.ndarray:
        """(x, y) wybranego punktu w znormalizowanych wspolrzednych."""
        idx = LANDMARK[name]
        return self.landmarks[idx, :2]

    def visibility(self, name: str) -> float:
        idx = LANDMARK[name]
        return float(self.landmarks[idx, 3])


def extract_pose(image: "str | np.ndarray", min_detection_confidence: float = 0.5) -> "PoseResult | None":
    if isinstance(image, str):
        bgr = cv2.imread(image)
        if bgr is None:
            return None
    else:
        bgr = image

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=min_detection_confidence,
    ) as pose:
        result = pose.process(rgb)

    if not result.pose_landmarks:
        return None

    pts = result.pose_landmarks.landmark
    arr = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in pts], dtype=np.float32)
    return PoseResult(landmarks=arr)


# --- Orientacja zdjecia (te z telefonu lubia byc obrocone) ---------------------
#
# Cechy zakladaja ze czlowiek stoi pionowo (os y = grawitacja). Telefon zapisuje
# piksele w orientacji sensora + znacznik EXIF, ktorego cv2.imread olewa. Na
# obroconym zdjeciu _body_height i katy sie sypia -> falszywe predykcje.
# Dlatego przy inferencji: 1) honorujemy EXIF, 2) na wszelki wypadek probujemy
# obrotu 0/90/180/270 i bierzemy ten gdzie sylwetka stoi pionowo.

_ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]

_TOP_KEYS = ["nose", "left_shoulder", "right_shoulder"]
_BOTTOM_KEYS = ["left_ankle", "right_ankle", "left_heel", "right_heel",
                "left_foot_index", "right_foot_index"]

def _imread_exif(path: str) -> "np.ndarray | None":
    try:
        from PIL import Image, ImageOps

        pil = ImageOps.exif_transpose(Image.open(path))
        rgb = np.array(pil.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:  # noqa: BLE001 — fallback bez EXIF
        return cv2.imread(path)

def imdecode_exif(buf: bytes) -> "np.ndarray | None":
    try:
        import io

        from PIL import Image, ImageOps

        pil = ImageOps.exif_transpose(Image.open(io.BytesIO(buf)))
        rgb = np.array(pil.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)


def _orientation_score(pose: "PoseResult") -> float:
    # im wyzej glowa (mniejsze y) i im nizej stopy (wieksze y), tym wiekszy wynik.
    # dla sylwetki pionowej wynik jest maksymalny -> tak wybieramy wlasciwy obrot
    top = np.mean([pose.point(k)[1] for k in _TOP_KEYS])
    bottom = np.mean([pose.point(k)[1] for k in _BOTTOM_KEYS])
    return float(bottom - top)


def extract_pose_upright(image: "str | np.ndarray", min_detection_confidence: float = 0.5
) -> "tuple[np.ndarray, PoseResult] | None":
    if isinstance(image, str):
        bgr = _imread_exif(image)
        if bgr is None:
            return None
    else:
        bgr = image

    best = None
    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=min_detection_confidence,
    ) as pose_model:
        for rot in _ROTATIONS:
            rimg = bgr if rot is None else cv2.rotate(bgr, rot)
            result = pose_model.process(cv2.cvtColor(rimg, cv2.COLOR_BGR2RGB))
            if not result.pose_landmarks:
                continue
            arr = np.array(
                [[lm.x, lm.y, lm.z, lm.visibility] for lm in result.pose_landmarks.landmark],
                dtype=np.float32,
            )
            pr = PoseResult(landmarks=arr)
            score = _orientation_score(pr)
            if best is None or score > best[0]:
                best = (score, rimg, pr)

    if best is None:
        return None
    return best[1], best[2]


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Użycie: python pose_extraction.py <ścieżka_do_zdjęcia>")
        sys.exit(1)

    res = extract_pose(sys.argv[1])
    if res is None:
        print("Nie wykryto sylwetki.")
    else:
        print("Wykryto pozę. Przykładowe punkty (znormalizowane x,y):")
        for name in ("left_hip", "left_knee", "left_ankle", "left_heel", "left_foot_index"):
            x, y = res.point(name)
            print(f"  {name:16s} x={x:.3f} y={y:.3f} vis={res.visibility(name):.2f}")
