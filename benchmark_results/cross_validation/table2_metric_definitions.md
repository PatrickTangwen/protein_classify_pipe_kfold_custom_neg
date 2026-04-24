# Table 2 Metric Definitions

- Accuracy: one-vs-all accuracy with negative controls, computed in each fold as (TP + TN) / (TP + TN + FP + FN), then averaged across the 3 folds.
- Precision: computed in each fold from aggregated TP and FP as TP / (TP + FP), then averaged across the 3 folds.
- Recall: computed in each fold from aggregated TP and FN as TP / (TP + FN), then averaged across the 3 folds.
- F1-Score: computed in each fold from aggregated TP, FP, and FN as 2TP / (2TP + FP + FN), then averaged across the 3 folds.
- AUC: for each fold, build one-vs-all binary labels for every class using the class-specific positive set and negative controls, compute ROC AUC from that class score, macro-average across valid classes, then average across the 3 folds.
- Original Test Accuracy: conventional positive-only test accuracy, tracked separately for context and not used in the Table 2 main columns.
