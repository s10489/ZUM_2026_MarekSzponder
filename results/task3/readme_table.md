| Model | Poziom | Macro-F1 | Accuracy | Balanced accuracy | Weighted F1 | Czas |
|---|---|---|---|---|---|---|
| piksele + histogram + LogReg, C=0.1 (Zadanie 2, odtworzony) | A | 0.571 | 0.697 | 0.640 | 0.712 | cechy 57 s (CPU), trening 326 s |
| CLIP ViT-B/32 zero-shot | B | 0.465 | 0.564 | 0.531 | 0.603 | bez treningu |
| CLIP ViT-B/32 zamrożony + LogReg, C=0.01 | B | 0.779 | 0.855 | 0.837 | 0.864 | embeddingi 387 s (Tesla T4), trening 39 s |
| CLIP ViT-B/32 zamrożony + LogReg, C=0.1 (wybrany) | B | 0.786 | 0.858 | 0.826 | 0.865 | embeddingi 387 s (Tesla T4), trening 40 s |
| CLIP ViT-B/32 zamrożony + LogReg, C=1.0 | B | 0.778 | 0.856 | 0.801 | 0.861 | embeddingi 387 s (Tesla T4), trening 69 s |
