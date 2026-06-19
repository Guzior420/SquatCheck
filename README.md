# SquatCheck – ocena poprawności wykonywanego przysiadu z obrazu

Aplikacja, która na podstawie zdjęcia lub nagrania wideo (profil boczny) ocenia poprawność przysiadu i wskazuje konkretny błąd: **oderwaną piętę** lub **nadmiernie pochylony tułów**.

> Model rozpoznaje, czy przysiad jest poprawny, czy ma błąd. Na zdjęciach testowych trafia w **98,9%** przypadków. Szczegóły wyników: [`docs/confusion_matrix.png`](docs/confusion_matrix.png).

---

## 1. Opis rzeczywistego problemu

**Cel:** Automatyczna ocena techniki przysiadu i wskazanie gdzie wystąpił błąd, bez udziału trenera.

**Motywacja:** Przysiad to jedno z najpopularniejszych ćwiczeń domowych, a zarazem łatwe do wykonania błędnie. Dwa najczęstsze i najbardziej kontuzjogenne błędy to:
- **oderwanie pięty** od podłoża (przeniesienie ciężaru na palce = przeciążenie kolan),
- **nadmierne pochylenie tułowia / zgięcie kręgosłupa** (= przeciążenie odcinka lędźwiowego).

Osoba ćwicząca sama nie widzi tych błędów i je utrwala. Automatyczna informacja zwrotna pozwala korygować technikę w domu.

**Dane wejściowe:** Zdjęcie lub krótkie wideo sylwetki z **profilu bocznego**. Mierzona jest geometria ciała w najniższej fazie przysiadu – kąty stawów oraz wzajemne położenie pięty i palców.

**Związek z AI:** Rozwiązanie łączy **computer vision** (rozpoznawanie sylwetki człowieka na zdjęciu) z **uczeniem maszynowym** (klasyfikator trenowany na cechach) oraz wyjaśnialnym wnioskowaniem regułowym.

## 2. State of the art

Trzy różne podejścia AI do oceny techniki ćwiczenia z obrazu:

| Koncepcja | Metoda AI | Mocne strony | Słabe strony |
|---|---|---|---|
| **A. Estymacja pozy + cechy geometryczne** *(wybrana)* | Sieć do estymacji pozy (MediaPipe / OpenPose) + klasyfikator na kątach | Wyjaśnialna, wymaga mało danych, lekka, łatwa lokalizacja błędu | Zależna od jakości detekcji punktów |
| **B. Klasyfikacja obrazu (CNN, transfer learning)** | MobileNetV2 / ResNet douczony na zdjęciach | Wysoka dokładność, „widzi" kształt ciała | „Czarna skrzynka", słaba lokalizacja błędu, ryzyko przeuczenia, cięższa obliczeniowo |
| **C. Modele sekwencyjne na szkielecie** | LSTM / ST-GCN na strumieniu punktów z wideo | Ujmuje dynamikę całego ruchu | Wymaga etykietowanych danych wideo, złożona, kosztowna w treningu |

## 3. Opis wybranej koncepcji

Wybrano koncepcję **A**: estymacja pozy + cechy geometryczne + lekki klasyfikator.

**Potrzebne dane.** Baza ~3800 zdjęć przysiadu z profilu bocznego w trzech klasach (poprawny / błąd pięty / błąd tułowia), zbalansowana. Pochodna publicznie dostępnych zbiorów zdjęć przysiadu; w repozytorium znajduje się gotowy wytrenowany model, sama baza obrazów (~800 MB) jest poza repozytorium.

**Wyjście algorytmu.** Etykieta `good` / `bad_back` / `bad_heel`, pewność predykcji, tekstowe wyjaśnienie z wartością liczbową, wskazówka korekcyjna oraz obraz z naniesionym szkieletem i podświetlonym miejscem błędu.

**Metoda.** MediaPipe Pose wykrywa 33 punkty ciała, liczy z nich 6 cech geometrycznych, klasyfikator Random Forest przypisuje klasę. Reguły progowe generują wyjaśnienie „dlaczego".

**Co jest potrzebne w praktyce.** Telefon albo kamera, zdjęcie z boku i komputer (działa bez karty graficznej).

**Procedura testowania.** Sprawdziliśmy program na osobnych zdjęciach, których nie widział podczas uczenia (943 zdjęcia): accuracy, precision/recall/F1 per klasa, confusion matrix. Dodatkowo walidacja krzyżowa 5-fold dla oceny wariancji oraz osobny raport generalizacji „cross-domain" (`train.py --bysource`).

**Zidentyfikowane problemy.** Metoda mierzy *pochylenie* tułowia, a nie *zaokrąglenie* kręgosłupa (brak punktów pośrednich kręgosłupa w modelu pozy) — szczegóły w sekcji *Ograniczenia*.

## 4. Architektura

```
Obraz ──▶ [1] MediaPipe Pose ──▶ 33 punkty ciała
                                     │
                       [2] Cechy geometryczne (6 liczb):
                       trunk_angle, back_curvature, heel_lift,
                       knee_angle, shin_angle, hip_knee_ratio
                                     │
                       [3] Random Forest ──▶ klasa + pewność
                                     │
                       [4] Reguły progowe ──▶ wyjaśnienie „dlaczego"
```

**Cechy geometryczne** są niezmiennicze względem skali i położenia w kadrze (odległości normalizowane wysokością sylwetki):
- `trunk_angle` – kąt linii bark-biodro względem pionu (pochylenie tułowia),
- `heel_lift` – uniesienie pięty względem palców (liczone z obu stóp, brana najgorsza widoczna),
- `knee_angle`, `shin_angle` – kąty kolana i podudzia,
- `hip_knee_ratio` – głębokość przysiadu,
- `back_curvature` – pomocniczy wskaźnik załamania linii pleców.

**Narzędzia:** `mediapipe`, `opencv-python`, `scikit-learn`, `streamlit`, `pandas`.

## 5. Przygotowanie danych

- Etykiety wynikają ze struktury folderów bazy – bez ręcznego labelingu.
- `dataset_builder.py` przechodzi po wszystkich zdjęciach i ekstrahuje cechy do plików CSV.
- Zdjęcia bez wykrytej pozy są pomijane (odpada ~1%).
- `resplit.py` tworzy podział train/test z jednego rozkładu, niwelując różnice między pierwotnymi folderami pochodzącymi z różnych sesji nagraniowych.
- Augmentacja nie jest konieczna – cechy są niezmiennicze względem skali i przesunięcia, a baza jest duża i zbalansowana.

## 6. Trening i wyniki

- **Model:** `RandomForestClassifier` (200 drzew, `max_depth=8`, `min_samples_leaf=5`, `class_weight="balanced"`).
- **Przeciwdziałanie przeuczeniu:** płytkie drzewa, minimalna liczba próbek w liściu, mało cech (6), duży zbiór (2827 próbek treningowych).
- **Wyniki:** accuracy **98,9%**, walidacja krzyżowa 5-fold **98,9% ±0,5%**.
- **Najważniejsze cechy:** `shin_angle` (0,38), `trunk_angle` (0,37), `heel_lift` (0,15).
- **Generalizacja cross-domain** (trening i test z rozłącznych sesji): 92,4% — niższa, co pokazuje wrażliwość na zmianę warunków nagrania.

## 7. Analiza wideo

Model uczony jest na zdjęciach z dolnej fazy przysiadu. Dla nagrania (`video.py`):
1. przetwarzamy klatki i w każdej liczymy kąt kolana,
2. wybieramy **klatkę najgłębszego przysiadu** (minimalny kąt kolana),
3. na niej uruchamiamy klasyfikator.

Pozwala to ocenić nagranie bez potrzeby etykietowanych danych wideo do treningu.

## 8. Proof of concept — demo

Aplikacja **Streamlit** ([`src/app.py`](src/app.py)) działa w przeglądarce, także na telefonie:
- upload zdjęcia lub wideo,
- werdykt + pewność predykcji,
- obraz ze szkieletem i podświetlonym miejscem błędu (np. czerwone kółko na uniesionej pięcie),
- wyjaśnienie liczbowe i wskazówka korekcyjna.

Przykładowe wyniki działania: [`docs/example_good.jpg`](docs/example_good.jpg), [`docs/example_bad_heel.jpg`](docs/example_bad_heel.jpg).

## 9. Ograniczenia i kierunki rozwoju

- **Wykrywa pochylenie, nie garbienie.** Cecha `trunk_angle` to kąt linii bark-biodro. Ponieważ model pozy nie ma punktów pośrednich kręgosłupa, nie odróżnia prostych pleców pochylonych do przodu od pleców zaokrąglonych przy tym samym nachyleniu. Rozróżnienie garbienia wymagałoby modelu z punktami kręgosłupa albo klasyfikatora obrazowego (CNN).
- **Zakres: profil boczny.** System zakłada ujęcie z boku przy czytelnym tle. Zdjęcia z innych kątów lub z dużą różnorodnością (siłownia, luźne ubrania) wychodzą poza rozkład danych treningowych i bywają oceniane błędnie.
- **Poza zakresem:** Liczenie powtórzeń, ocena pełnej serii, analiza w czasie rzeczywistym, inne ćwiczenia.
- **Kierunki rozwoju:** Różnorodniejsza baza danych, dokładniejszy model pozy, wariant CNN „widzący" kształt pleców, wdrożenie natywne na telefon.

---

## Uruchomienie

```bash
# Środowisko (zalecany Python 3.11)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Demo (działa z gotowym modelem models/model.pkl)
streamlit run src/app.py            # http://localhost:8501
```

Do przetestowania bez własnych zdjęć służy folder [`samples/`](samples/) (po 2 zdjęcia na klasę).

## Struktura projektu

```
src/
  pose_extraction.py   # MediaPipe: obraz -> 33 punkty ciała
  features.py          # punkty -> 6 cech geometrycznych
  dataset_builder.py   # baza zdjęć -> cechy (CSV)
  resplit.py           # podział train/test
  train.py             # trening + ewaluacja + zapis modelu
  rules.py             # progi + wyjaśnienia + wskazówki
  video.py             # wybór najgłębszej klatki z nagrania
  predict.py           # pipeline predykcji + wizualizacja
  app.py               # demo Streamlit
tests/                 # testy cech
models/model.pkl       # wytrenowany klasyfikator
docs/                  # confusion matrix, przykłady działania
samples/               # przykładowe zdjęcia do demo
```
