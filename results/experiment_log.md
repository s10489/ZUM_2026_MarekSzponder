# Dziennik eksperymentów

Wpisy z Zadań 2 do 4 dotyczą wyłącznie validation.

## Wpis: trivial baseline (DummyClassifier)

* Data: 2026-11-28
* Zadanie: 2
* Poziom (A, B albo C): trivial
* Cel albo hipoteza: dolna granica, czyli wynik bez patrzenia na zdjęcie. Spodziewam się, że `most_frequent` pokaże przyzwoite accuracy przy bliskim zera macro-F1, co potwierdzi wybór macro-F1 jako metryki głównej.
* Reprezentacja i preprocessing: bez znaczenia (model nie korzysta z cech).
* Model i hiperparametry: `DummyClassifier(strategy="most_frequent")` oraz `DummyClassifier(strategy="stratified")`.
* Co jest zamrożone, a co trenowane: uczony jest tylko rozkład klas z train.
* Sposób wyboru hiperparametrów: brak.
* Seed: 42
* Wynik na validation (metryka główna i pomocnicze): most_frequent: macro-F1 0.005, accuracy 0.172, balanced accuracy 0.016, weighted F1 0.051; stratified: macro-F1 0.014, accuracy 0.060, balanced accuracy 0.015, weighted F1 0.063.
* Koszt (czas, sprzęt, pamięć): poniżej 1 s, Colab CPU.
* Pliki z wynikami w `results/`: `task2/val_results.csv`
* Commit: `7d0d2c4` (notebook), `025b848` (wyniki)
* Wnioski: zgodnie z oczekiwaniem samo przewidywanie najczęstszej klasy (Tshirts) daje 17% accuracy i prawie zerowe macro-F1, więc accuracy jest tu mylące.

## Wpis: piksele 30×40 + histogram RGB + LogisticRegression

* Data: 2026-11-28
* Zadanie: 2
* Poziom (A, B albo C): A
* Cel albo hipoteza: sam kształt produktu w niskiej rozdzielczości wystarczy do rozpoznania większości typów; spodziewam się pomyłek między klasami o podobnym kształcie (Tshirts/Tops, Casual/Sports Shoes).
* Reprezentacja i preprocessing: konwersja do RGB, skala szarości 30×40 (1200 cech) + histogram RGB, 8 koszyków na kanał (24 cechy); `StandardScaler` w `Pipeline`, dopasowany tylko na train.
* Model i hiperparametry: `LogisticRegression(class_weight="balanced", max_iter=2000)`, C ∈ {0.01, 0.1, 1.0}, wybrane C=0.1 (zbieżność w 598 iteracjach).
* Co jest zamrożone, a co trenowane: reprezentacja stała, trenowane skaler i klasyfikator.
* Sposób wyboru hiperparametrów (na validation albo walidacją krzyżową w obrębie train): na validation, według macro-F1.
* Seed: 42
* Wynik na validation (metryka główna i pomocnicze): C=0.1: macro-F1 0.571, accuracy 0.698, balanced accuracy 0.641, weighted F1 0.713. Pozostałe C: 0.01 → macro-F1 0.535, 1.0 → macro-F1 0.566 (accuracy 0.706).
* Koszt (czas, sprzęt, pamięć): ekstrakcja cech 269 s, trening wybranego modelu 362 s (każde C 5–6 min), Google Colab, Intel Xeon 2.20 GHz, 2 rdzenie, 13.6 GB RAM, bez GPU.
* Pliki z wynikami w `results/`: `task2/val_results.csv`, `task2/val_classification_report.csv`, `task2/val_confusion_matrix.png`, `task2/val_confusion_matrix.csv`, `task2/val_top_confusions.csv`, `task2/val_error_examples.csv`, `task2/run_info.json`
* Commit: `7d0d2c4` (notebook), `025b848` (wyniki)
* Wnioski: hipoteza potwierdzona częściowo. Pomyłki zostają w obrębie grup produktów, ale ich źródło jest dwojakie: utrata detali w reprezentacji oraz klasy wyznaczone atrybutem niewidocznym na zdjęciu (płeć odbiorcy przy Tops/Tshirts, przeznaczenie przy Casual/Sports Shoes). Przy C=1.0 accuracy rośnie, a macro-F1 spada, więc wybór według metryki głównej faworyzuje rzadkie klasy. To jest punkt odniesienia dla CLIP w Zadaniu 3.

## Wpis: CLIP ViT-B/32 zero-shot

* Data: 2026-12-20
* Zadanie: 3
* Poziom (A, B albo C): B
* Cel albo hipoteza: sprawdzić, ile daje sam pretraining, bez żadnego treningu na moich etykietach. Spodziewam się wyniku poniżej linear probe, bo nazwy klas pochodzą z taksonomii katalogu, a nie z języka, jakim produkty opisuje internet.
* Reprezentacja i preprocessing: embedding obrazu CLIP (jak w linear probe) i embedding tekstu dla opisu `a product photo of {klasa}`, oba znormalizowane L2; klasa o największym podobieństwie cosinusowym.
* Model i hiperparametry: `openai/clip-vit-base-patch32`, rewizja `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`; szablon opisu ustalony z góry.
* Co jest zamrożone, a co trenowane: wszystko zamrożone, nic nie jest trenowane.
* Sposób wyboru hiperparametrów (na validation albo walidacją krzyżową w obrębie train): brak; szablonu i nazw klas nie stroiłem.
* Seed: 42
* Wynik na validation (metryka główna i pomocnicze): macro-F1 0.465, accuracy 0.564, balanced accuracy 0.531, weighted F1 0.603.
* Koszt (czas, sprzęt, pamięć): 0.2 s na predykcję validation przy gotowych embeddingach obrazu; Tesla T4.
* Pliki z wynikami w `results/`: `task3/val_results.csv`, `task3/run_info.json`
* Commit: commit oznaczony tagiem `task-3`
* Wnioski: hipoteza potwierdzona. Zero-shot jest gorszy nawet od prostego baseline (0.571), więc sama wiedza z pretrainingu nie zna kategorii mojego katalogu.

## Wpis: zamrożony CLIP ViT-B/32 + LogisticRegression (linear probe)

* Data: 2026-12-20
* Zadanie: 3
* Poziom (A, B albo C): B
* Cel albo hipoteza: reprezentacja z modelu trenowanego na 400 mln par zdjęcie–tekst rozpozna typ produktu lepiej niż piksele 30×40. Spodziewam się poprawy w parach rozróżnianych szczegółem (np. Flats/Heels, Casual/Formal Shoes), a braku poprawy tam, gdzie klasę wyznacza atrybut niewidoczny na zdjęciu (Tops/Tshirts, Casual/Sports Shoes).
* Reprezentacja i preprocessing: RGB, dopełnienie do kwadratu białym tłem, `CLIPImageProcessor` (skalowanie do 224×224, normalizacja stałymi CLIP); token `[CLS]` po końcowej normalizacji (`pooler_output`, 768) → `visual_projection` (512) → normalizacja L2; `StandardScaler` w `Pipeline`, dopasowany tylko na train.
* Model i hiperparametry: `LogisticRegression(class_weight="balanced", max_iter=2000)`, C ∈ {0.01, 0.1, 1.0} (ta sama siatka co w baseline), wybrane C=0.1 (zbieżność w 127 iteracjach).
* Co jest zamrożone, a co trenowane: cały CLIP zamrożony (151.3 mln parametrów, w tym 87.8 mln w encoderze obrazu z projekcją); trenowane tylko skaler i klasyfikator (32 319 parametrów).
* Sposób wyboru hiperparametrów (na validation albo walidacją krzyżową w obrębie train): na validation, według macro-F1.
* Seed: 42
* Wynik na validation (metryka główna i pomocnicze): C=0.1: macro-F1 0.786, accuracy 0.858, balanced accuracy 0.826, weighted F1 0.865. Pozostałe C: 0.01 → macro-F1 0.779 (balanced accuracy 0.837), 1.0 → macro-F1 0.778. Różnica względem odtworzonego baseline (0.571): +0.216, 95% przedział bootstrap po rodzinach [+0.191, +0.243].
* Koszt (czas, sprzęt, pamięć): embeddingi train + validation 387 s na Tesla T4 (10.9 ms na zdjęcie, szczytowo 1.44 GB pamięci GPU), na CPU 95.5 ms na zdjęcie; trening klasyfikatora 40 s; wczytanie modelu 16.6 s, wagi 605 MB. Google Colab, Intel Xeon 2.00 GHz, 2 rdzenie, 13.6 GB RAM.
* Pliki z wynikami w `results/`: `task3/val_results.csv`, `task3/val_classification_report.csv`, `task3/val_confusion_matrix.png` i `.csv`, `task3/per_class_f1_comparison.csv`, `task3/val_agreement.csv`, `task3/val_pair_confusions.csv`, `task3/val_top_confusions.csv`, `task3/val_examples_*.csv`, `task3/cost.csv`, `task3/flats_heels_check.csv`, `task3/flats_heels_families.csv`, `task3/run_info.json`, `task3/clip_probe_logreg.joblib`
* Commit: commit oznaczony tagiem `task-3`
* Wnioski: duża i stabilna poprawa (F1 wyższe w 60 z 63 klas). Hipoteza potwierdzona częściowo. CLIP pomaga w parach rozróżnianych szczegółem kształtu (Tshirts → Shirts: 121 → 17 pomyłek) i nie pomaga przy Tops/Tshirts (97 → 103). Przy Flats/Heels nie pomógł (45 → 48), ale ręczny przegląd pokazał, że przyczyną nie jest utrata detali, tylko niespójne etykiety: jedna rodzina produktów ma w validation 31 produktów Flats i 11 Heels i odpowiada za 22 z 48 pomyłek. Zero-shot (0.465) wypada gorzej od baseline, więc zysk pochodzi z połączenia reprezentacji pretrained z klasyfikatorem uczonym na moich etykietach.
