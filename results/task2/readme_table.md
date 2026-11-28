| model | level | macro_f1 | accuracy | balanced_accuracy | weighted_f1 | fit_time_s |
|---|---|---|---|---|---|---|
| dummy_most_frequent | trivial | 0.0047 | 0.1721 | 0.0159 | 0.0505 | 0.04 |
| dummy_stratified | trivial | 0.0145 | 0.0598 | 0.0148 | 0.0627 | 0.04 |
| pixels_hist_logreg (C=0.01) | A | 0.5350 | 0.6667 | 0.6273 | 0.6877 | 360.6 |
| pixels_hist_logreg (C=0.1) | A | 0.5712 | 0.6978 | 0.6408 | 0.7127 | 362.3 |
| pixels_hist_logreg (C=1.0) | A | 0.5662 | 0.7058 | 0.6087 | 0.7162 | 306.2 |
