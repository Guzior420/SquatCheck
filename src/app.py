"""
User wgrywa zdjecie albo krotkie wideo przysiadu (profil boczny).
Apka ocenia poprawnosc, pokazuje blad na obrazie i daje wskazowke.

Uruchomienie:
    streamlit run src/app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import streamlit as st

from features import compute_features
from pose_extraction import extract_pose_upright, imdecode_exif
from predict import predict_from_pose, predict_image
from video import select_deepest_frame

st.set_page_config(page_title="SquatCheck", page_icon="🏋️", layout="centered")

BADGE = {"good": "✅", "bad_back": "⚠️", "bad_heel": "⚠️"}


def _show(pred, caption: str) -> None:
    rgb = cv2.cvtColor(pred.annotated_bgr, cv2.COLOR_BGR2RGB)
    st.image(rgb, caption=caption, use_container_width=True)

    badge = BADGE.get(pred.label, "")
    if pred.label == "good":
        st.success(f"{badge} {pred.explanation.title}  ·  pewność {pred.confidence:.0%}")
    else:
        st.error(f"{badge} {pred.explanation.title}  ·  pewność {pred.confidence:.0%}")

    st.write(f"**Dlaczego:** {pred.explanation.reason}")
    st.info(f"💡 {pred.explanation.advice}")


def main() -> None:
    st.title("🏋️ SquatCheck")
    st.caption("AI ocena poprawności przysiadu — nagraj się z **profilu bocznego**.")

    mode = st.radio("Co chcesz przeanalizować?", ["Zdjęcie", "Wideo"], horizontal=True)

    if mode == "Zdjęcie":
        up = st.file_uploader("Wgraj zdjęcie (dolna faza przysiadu)", type=["jpg", "jpeg", "png"])
        if up is not None:
            img = imdecode_exif(up.read())  # honoruje orientacje EXIF
            with st.spinner("Analizuję pozę..."):
                pred = predict_image(img)
            if pred is None:
                st.warning("Nie wykryto sylwetki. Spróbuj wyraźniejsze zdjęcie z profilu.")
            else:
                _show(pred, "Wykryty szkielet + zaznaczony błąd")

    else:
        up = st.file_uploader("Wgraj krótkie wideo przysiadu", type=["mp4", "mov", "avi", "m4v"])
        if up is not None:
            suffix = Path(up.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(up.read())
                tmp_path = tmp.name
            with st.spinner("Szukam najgłębszej klatki przysiadu..."):
                deepest = select_deepest_frame(tmp_path)
            if deepest is None:
                st.warning("Nie wykryto pozy w nagraniu. Spróbuj inne wideo z profilu.")
            else:
                # wyprostuj sylwetke na najglebszej klatce i przepusc przez model
                oriented = extract_pose_upright(deepest.image_bgr)
                if oriented is None:
                    st.warning("Nie wykryto pozy w nagraniu. Spróbuj inne wideo z profilu.")
                else:
                    up_bgr, pose = oriented
                    feats = compute_features(pose)
                    pred = predict_from_pose(up_bgr, pose, feats)
                    _show(
                        pred,
                        f"Najgłębsza klatka #{deepest.frame_index} (kąt kolana {deepest.knee_angle:.0f}°)",
                    )

    with st.expander("ℹ️ Jak to działa?"):
        st.markdown(
            "1. **MediaPipe Pose** wykrywa 33 punkty ciała.\n"
            "2. Liczymy cechy geometryczne: kąt tułowia, uniesienie pięty, kąt kolana.\n"
            "3. **Klasyfikator** ocenia: poprawnie / błąd kręgosłupa / błąd pięty.\n"
            "4. Reguły progowe tłumaczą **dlaczego** to błąd."
        )


if __name__ == "__main__":
    main()
