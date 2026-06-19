"""Warstwa wyjasnialnosci - progi i wskazowki korekcyjne.

Niezaleznie od tego co powie klasyfikator, na podstawie cech generujemy
czytelne wyjasnienie "czemu to blad" plus wskazowke jak poprawic.
Progi sa dobrane na rozkladzie cech klasy good.
"""

from __future__ import annotations

from dataclasses import dataclass

from features import FEATURE_NAMES

# progi (kalibrowane na polaczonej puli, patrz resplit.py).
# HEEL_LIFT_MAX siedzi w luce miedzy good (p95 ~ 0.033) a bad_heel (p10 ~ 0.047)
TRUNK_ANGLE_MAX = 40.0     # powyzej = tulow za bardzo pochylony (blad plecow)
HEEL_LIFT_MAX = 0.045      # powyzej = pieta uniesiona (blad piety)

LABEL_PL = {
    "good": "Przysiad poprawny",
    "bad_back": "Błąd: pozycja kręgosłupa",
    "bad_heel": "Błąd: ułożenie pięty",
}

ADVICE = {
    "good": "Świetnie! Plecy proste, pięty na ziemi.",
    "bad_back": "Wyprostuj plecy i wypchnij klatkę do przodu — nie zaokrąglaj kręgosłupa.",
    "bad_heel": "Dociśnij pięty do podłogi — ciężar trzymaj na całej stopie, nie na palcach.",
}

@dataclass
class Explanation:
    label: str
    title: str
    advice: str
    reason: str

def _feat(features, name: str) -> float:
    return float(features[FEATURE_NAMES.index(name)])

def explain(label: str, features) -> Explanation:
    trunk = _feat(features, "trunk_angle")
    heel = _feat(features, "heel_lift")

    if label == "bad_back":
        reason = f"kąt tułowia {trunk:.0f}° (próg {TRUNK_ANGLE_MAX:.0f}°) — tułów zbyt pochylony."
    elif label == "bad_heel":
        reason = f"uniesienie pięty {heel:+.3f} (próg {HEEL_LIFT_MAX:.3f}) — pięta oderwana od podłoża."
    else:
        reason = f"kąt tułowia {trunk:.0f}° i pięta {heel:+.3f} w normie."

    return Explanation(
        label=label,
        title=LABEL_PL[label],
        advice=ADVICE[label],
        reason=reason,
    )

