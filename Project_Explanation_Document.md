# Project Explanation Document

## 1. Project Goal

This project benchmarks TCDB protein classification at both the family and subfamily levels. The currently maintained workflow lives in `benchmark_scripts/`. Its purpose is to compare multiple models under the same feature representation, the same data split rules, and the same true negative control rules.

The recommended evaluation mode is deterministic classwise 3-fold cross-validation. The current paper-facing Table 2 results and Figure 1/2 benchmark plots use negative-control-aware one-vs-all metrics from the cross-validation outputs.

## 2. Current Entry Point

The maintained entry point is:

```bash
python benchmark_scripts/run_benchmark.py
```

Common commands:

```bash
python benchmark_scripts/run_benchmark.py --level family --model all --evaluation-mode cross_validation
python benchmark_scripts/run_benchmark.py --level subfamily --model all --evaluation-mode cross_validation
```

Arguments:

- `--level family` uses TCDB family labels.
- `--level subfamily` uses TCDB subfamily labels.
- `--model all` runs all models in the current `MODELS` registry.
- `--evaluation-mode cross_validation` runs deterministic classwise cross-validation.

The older single-split mode is still available:

```bash
python benchmark_scripts/run_benchmark.py --level family --model all --evaluation-mode single_split
python benchmark_scripts/run_benchmark.py --level subfamily --model all --evaluation-mode single_split
```

Run one model only:

```bash
python benchmark_scripts/run_benchmark.py --level family --model random_forest --evaluation-mode single_split
```

For the current paper and latest benchmark interpretation, prefer the `cross_validation` outputs.

## 3. Current Model List

Models are registered in the `MODELS` dictionary in `benchmark_scripts/models.py`.

Current model keys:

- Random Forest: `random_forest`
- Neural Network: `neural_network`
- Logistic Regression: `logistic_regression`
- Extra Trees: `extra_trees`
- K-Nearest Neighbor: `knn`
- Naive Bayes: `naive_bayes`
- XGBoost: `xgboost`, enabled only when xgboost is installed

SVM is not part of the current benchmark scripts. Summary tables and benchmark plots only read models from the current `MODELS` registry, so historical output folders from removed models are not included in the current Table 2 summaries or plots.

## 4. Data Inputs

The main input files are:

- `data_source/data_new.csv`
- `data_source/fam2supefamily.csv`

`data_new.csv` currently contains 5173 protein records with the following fields:

- `Accession`: protein accession.
- `Length`: protein length.
- `Family`: TCDB family label.
- `Subfamily`: TCDB subfamily label.
- `Domains`: domain hit list.
- `separator`: separator intervals between domains.

`fam2supefamily.csv` maps TCDB family IDs to superfamily labels and contains:

- `family`
- `label`

For subfamily-level evaluation, the code derives the family ID from the first three components of the subfamily ID. For example, `1.A.1.1` maps to family `1.A.1`, which is then looked up in `fam2supefamily.csv`.

## 5. Feature Engineering

Feature construction is implemented in `benchmark_scripts/feature_engineering.py`.

Each protein is encoded as a fixed-length vector with:

- Domain presence indicators.
- Normalized domain start and end positions.
- Domain scores transformed as `-log10(score)`.
- Separator start, end, and length features, keeping up to 20 separators for 60 values.
- Ordered domain indices, keeping up to `MAX_DOMAINS` domains.
- Normalized domain count.

If the domain vocabulary size is `V` and `MAX_DOMAINS = 50`, the final feature dimension is:

```text
V + 2V + V + 60 + 50 + 1 = 4V + 111
```

For each split or fold, the feature scaler is fit only on the training set and then applied to the validation set. This prevents validation statistics from leaking into feature normalization.

## 6. Data Splitting Logic

The split logic is implemented in `benchmark_scripts/data_splitting.py`.

### 6.1 Single Split

Single-split mode keeps the original deterministic classwise split rule:

- A class with 1 sample uses that sample in both train and test.
- A class with 2 samples uses the first sample for train and the second sample for test.
- A class with 3 or more samples uses the first approximately 80% for train and the remaining approximately 20% for test.

In single split, each model is trained and evaluated once. All models share the same train indices, positive test indices, and negative control mapping, so they can be compared under the same test conditions.

Single split is useful for:

- Reproducing older historical results.
- Quickly checking whether a model can run end to end.
- Generating reports under `benchmark_results/family/` and `benchmark_results/subfamily/`.

Its limitation is that the result depends on one fixed split and does not measure stability across folds. For paper-facing results, cross-validation is the preferred mode.

### 6.2 Cross-Validation

Cross-validation mode uses deterministic classwise folds:

- A class with 1 sample appears in both train and test in every fold.
- A class with 2 samples rotates one sample into the test set in fold 1 and the other sample into the test set in fold 2. In fold 3, both samples are used for training.
- A class with 3 or more samples is assigned to folds in stable round-robin order.

This is not intended to simulate random sampling. It is designed to make evaluation stable for a highly imbalanced classification problem with many small classes.

## 7. Negative Controls

Both single split and cross-validation first build the original positive test proteins, then generate negative controls for each target class.

For each target family or subfamily:

- Positive samples are test proteins from that target class in the current split or fold.
- Negative samples are selected from other superfamilies.
- The number of negative controls is `max(n_positive_test, 5)`.
- Negative controls are not drawn from the training set.
- Negative controls cannot belong to the target class.
- If the target class has no superfamily assignment, negatives are drawn only from other classes that do have a superfamily assignment.

The final validation set is the union of all positive test proteins and negative control proteins. The code also stores `target_test_mapping`, which records the positive and negative indices for each target class and is used during one-vs-all evaluation.

## 8. One-vs-All Evaluation

The trained model is a multiclass classifier, but evaluation converts each target class into a binary problem:

```text
target class vs. not target class
```

For each target class:

- TP: a positive test protein is predicted as the target class.
- FN: a positive test protein is predicted as another class.
- TN: a negative control is not predicted as the target class.
- FP: a negative control is incorrectly predicted as the target class.

Therefore, the main accuracy is not traditional positive-only multiclass accuracy. It is negative-control-aware one-vs-all accuracy:

```text
(TP + TN) / (TP + TN + FP + FN)
```

This is the Accuracy reported in the current Table 2 and benchmark plots.

## 9. Cross-Validation Metric Aggregation

Each fold first computes:

- `accuracy`
- `precision`
- `recall`
- `f1_score`
- `auc`
- `original_test_accuracy`

Then `summarize_cross_validation_metrics()` takes the ordinary mean across the 3 folds:

```text
mean(fold_1_metric, fold_2_metric, fold_3_metric)
```

Therefore, the accuracy values in the current Figure 1 and Figure 2 are 3-fold average one-vs-all accuracies. They are not a single fold result, and they are not computed by pooling all fold samples and recalculating one global accuracy.

`original_test_accuracy` is the positive-only original test set accuracy. It is tracked for interpretation and comparison but is not the main Table 2 accuracy.

## 10. Single Split Metric Calculation

Single split does not average across folds. Each model is evaluated once on one fixed train/test split.

Important single-split summary fields:

- `one_vs_all_accuracy`: one-vs-all accuracy with negative controls.
- `overall_accuracy_original_set`: traditional accuracy on original positive test proteins only.
- `total_tp`, `total_fp`, `total_tn`, `total_fn`: aggregated binary one-vs-all counts across classes.

The main single-split accuracy is still:

```text
(TP + TN) / (TP + TN + FP + FN)
```

However, it corresponds to one split only. It should be described as single-split one-vs-all accuracy, not cross-validation accuracy.

## 11. AUC Calculation

In cross-validation mode, for each fold and each target class:

1. Take the positive test proteins for that target class.
2. Take the negative controls for that target class.
3. Use the model probability for the target class as the score.
4. Construct binary labels: positives are 1 and negatives are 0.
5. Compute ROC AUC for that target class.

Within one fold, valid class-level AUC values are macro-averaged. The final cross-validation AUC is then averaged across folds.

Single-split mode also outputs ROC and sensitivity/specificity plots, but they correspond to one validation set and are not fold-averaged.

## 12. Output Structure

Current cross-validation outputs are stored in:

```text
benchmark_results/cross_validation/
```

Key files:

```text
benchmark_results/cross_validation/table2_summary.csv
benchmark_results/cross_validation/table2_summary.md
benchmark_results/cross_validation/table2_metric_definitions.md
benchmark_results/cross_validation/accuracy_context_comparison.csv
benchmark_results/cross_validation/benchmark_plots/model_performance_benchmark_family_level_cross_validation.pdf
benchmark_results/cross_validation/benchmark_plots/model_performance_benchmark_subfamily_level_cross_validation.pdf
```

Per-model cross-validation structure:

```text
benchmark_results/cross_validation/family/random_forest/
├── fold_1/
├── fold_2/
├── fold_3/
├── fold_metrics.csv
└── cross_validation_summary.json
```

Each fold directory contains:

- `summary_metrics.json`
- `classification_report*.txt`
- `classification_stats*.txt`
- `detailed_classification_results*.csv`
- `binary_classification_metrics*.csv`
- `traditional_roc_curve_{level}_level.pdf`
- `sensitivity_vs_specificity_{level}_level.pdf`

Family-level files usually use a `_family` suffix. Subfamily-level files usually do not.
Model artifacts are not saved by the maintained benchmark pipeline.

Single-split outputs are stored in:

```text
benchmark_results/family/
benchmark_results/subfamily/
benchmark_results/benchmark_plots/
```

A single-split model directory looks like:

```text
benchmark_results/family/random_forest/
├── classification_report_family.txt
├── classification_stats_family.txt
├── detailed_classification_results_family.csv
├── binary_classification_metrics_family.csv
├── summary_metrics.json
├── traditional_roc_curve_family_level.pdf
└── sensitivity_vs_specificity_family_level.pdf
```

For the neural network, the directory also includes:

- `training_log.txt`
- `training_loss_accuracy_history.pdf`

Single split does not create:

- `fold_metrics.csv`
- `cross_validation_summary.json`
- `table2_summary.csv`
- `table2_summary.md`
- `accuracy_context_comparison.csv`

Those files are specific to the cross-validation summary workflow.

## 13. Current Table 2 Result Overview

The current `benchmark_results/cross_validation/table2_summary.md` contains:

| Method | Family Accuracy (%) | Family AUC (%) | Subfamily Accuracy (%) | Subfamily AUC (%) |
|:--|--:|--:|--:|--:|
| Extra Trees | 98.51 | 98.96 | 96.35 | 98.36 |
| K-Nearest Neighbor | 93.19 | 97.91 | 91.37 | 97.26 |
| Logistic Regression | 98.33 | 99.90 | 96.08 | 98.44 |
| Naive Bayes | 98.36 | 98.97 | 96.00 | 94.71 |
| Neural Network | 98.32 | 99.78 | 95.62 | 99.62 |
| Random Forest | 98.58 | 99.07 | 96.54 | 98.94 |
| XGBoost | 91.49 | 97.93 | 87.92 | 91.54 |

These values are 3-fold average one-vs-all metrics. Because accuracy includes negative controls, it should not be described as traditional multiclass accuracy.

Historical single-split results should not replace Table 2 when the manuscript describes 3-fold cross-validation. They can be used for sanity checks, historical reproduction, or model debugging. Paper-facing values should come from `benchmark_results/cross_validation/`.

## 14. Interpreting Single-Split Plots

Single-split benchmark plots can be regenerated with:

```bash
python benchmark_scripts/generate_benchmark_plot.py --level family --evaluation-mode single_split
python benchmark_scripts/generate_benchmark_plot.py --level subfamily --evaluation-mode single_split
```

Output location:

```text
benchmark_results/benchmark_plots/
```

Each bar comes from the model's `summary_metrics.json`. If `one_vs_all_accuracy` exists, the plotter uses it first; otherwise it falls back to `overall_accuracy_original_set`.

Therefore, a single-split plot shows model performance on one fixed classwise split while identifying positive test proteins and rejecting negative controls. It is not a 3-fold average result.

## 15. Main Code Modules

`benchmark_scripts/config.py`

Stores paths, random seed, fold count, maximum domain count, and PyTorch training parameters.

`benchmark_scripts/data_loader.py`

Loads `data_new.csv` and `fam2supefamily.csv`. For family-level tasks, it derives family labels from subfamily IDs.

`benchmark_scripts/feature_engineering.py`

Builds domain architecture features, label encoders, and train-only feature scaling.

`benchmark_scripts/data_splitting.py`

Implements single split, deterministic classwise folds, and negative control generation.

`benchmark_scripts/models.py`

Maintains the current benchmark model registry and defines the neural network architecture.

`benchmark_scripts/training.py`

Trains scikit-learn and PyTorch models for immediate evaluation. Model artifacts are not saved; the neural network still writes training logs and training history plots.

`benchmark_scripts/evaluation.py`

Handles prediction extraction, one-vs-all statistics, per-class reports, summary metrics, ROC/AUC, and output files.

`benchmark_scripts/generate_benchmark_plot.py`

Reads single-split or cross-validation summaries and generates family/subfamily benchmark bar plots.

`benchmark_scripts/generate_roc_plot.py`

Regenerates sensitivity/specificity curves from existing single-split detailed classification results. This script mainly supports historical outputs and figure regeneration.

## 16. Interpreting Figure 1 and Figure 2

The current Figure 1 and Figure 2 correspond to:

- Figure 1: family-level cross-validation benchmark accuracy.
- Figure 2: subfamily-level cross-validation benchmark accuracy.

Each bar is the 3-fold average one-vs-all accuracy for one model:

```text
mean(fold_1_accuracy, fold_2_accuracy, fold_3_accuracy)
```

The accuracy includes negative controls:

```text
(TP + TN) / (TP + TN + FP + FN)
```

The figure therefore measures how well each model identifies positive test proteins and rejects negative controls from other superfamilies for each target family or subfamily.

If a single-split plot is used instead, it should not be described as a 3-fold cross-validation result. It should be explicitly described as a single-split benchmark.

## 17. Environment Notes

On the current machine, use:

```bash
source /Users/tangwenhua/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_env
```

If conda is already initialized in the shell, this is enough:

```bash
conda activate pytorch_env
```

If Seaborn prints a future warning about `palette` while generating plots, it does not affect the generated images.

## 18. Current Project Status

Current status:

- The maintained entry point is `benchmark_scripts/run_benchmark.py`.
- The stale `run_automl.py` entry point has been removed.
- Cross-validation outputs have been generated.
- Table 2 summary files have been generated.
- Cross-validation benchmark plots have been generated.
- SVM has been removed from the current benchmark scripts.

Future manuscript edits should use `benchmark_results/cross_validation/` as the current result source.
