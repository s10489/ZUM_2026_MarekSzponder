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
