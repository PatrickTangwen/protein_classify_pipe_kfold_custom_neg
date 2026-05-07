# Protein Classification Benchmark Pipeline

This repository contains a benchmark pipeline for TCDB protein family and subfamily classification. It compares several classical machine learning models and a feed-forward neural network under the same feature representation, deterministic data splits, and negative-control-aware one-vs-all evaluation.

The current maintained entrypoint is:

```bash
python benchmark_scripts/run_benchmark.py
```

Legacy notebooks and older scripts are still present for reference, but the active benchmark code lives in `benchmark_scripts/`.

## Current Models

The active model registry is defined in `benchmark_scripts/models.py`.

Available model keys:

- `random_forest`
- `neural_network`
- `logistic_regression`
- `extra_trees`
- `knn`
- `naive_bayes`
- `xgboost`, only when XGBoost is installed

SVM is not part of the current benchmark registry.

## Data Inputs

Required files are stored under `data_source/`:

- `data_source/data_new.csv`: protein records and parsed domain architecture data.
- `data_source/fam2supefamily.csv`: mapping from TCDB family ID to superfamily label.

`data_new.csv` is expected to include:

- `Accession`
- `Length`
- `Family`
- `Subfamily`
- `Domains`
- `separator`

`Domains` and `separator` are stored as Python-literal list strings and parsed by `ast.literal_eval`.

## Environment

Minimum runtime dependencies include:

- Python 3.10+
- pandas
- numpy
- scikit-learn
- PyTorch
- matplotlib
- seaborn
- tabulate
- joblib
- xgboost, optional but required for the `xgboost` model

## Running Cross-Validation

The recommended evaluation mode is deterministic classwise cross-validation.

Run all current models at family level:

```bash
python benchmark_scripts/run_benchmark.py --level family --model all --evaluation-mode cross_validation
```

Run all current models at subfamily level:

```bash
python benchmark_scripts/run_benchmark.py --level subfamily --model all --evaluation-mode cross_validation
```

Run one model only:

```bash
python benchmark_scripts/run_benchmark.py --level family --model random_forest --evaluation-mode cross_validation
```

The default number of folds is controlled by `CV_FOLDS` in `benchmark_scripts/config.py` and is currently 3. You can override it:

```bash
python benchmark_scripts/run_benchmark.py --level family --model all --evaluation-mode cross_validation --folds 3
```

## Running the Original Single Split

The older single-split mode is still available and uses the original deterministic classwise train/test split. It is useful for reproducing older result folders, debugging one model quickly, or generating the historical single-split reports.

```bash
python benchmark_scripts/run_benchmark.py --level family --model all --evaluation-mode single_split
python benchmark_scripts/run_benchmark.py --level subfamily --model all --evaluation-mode single_split
```

Run one model only:

```bash
python benchmark_scripts/run_benchmark.py --level subfamily --model extra_trees --evaluation-mode single_split
```

Single-split classwise splitting rules:

- A class with 1 sample uses that sample in both train and test.
- A class with 2 samples uses the first sample for train and the second for test.
- A class with 3 or more samples uses the first 80% for train and the remaining 20% for test.

After this positive test set is built, the same negative-control generation rule is applied: for each target family or subfamily, negative controls are selected from other superfamilies with size `max(n_positive_test, 5)`.

Single-split outputs are written to:

```text
benchmark_results/family/
benchmark_results/subfamily/
```

Each model directory contains a `summary_metrics.json` file. In single-split mode, that file stores the one-vs-all accuracy under `one_vs_all_accuracy` and the positive-only test accuracy under `overall_accuracy_original_set`.

## Regenerating Plots

Cross-validation benchmark plots:

```bash
python benchmark_scripts/generate_benchmark_plot.py --level family --evaluation-mode cross_validation
python benchmark_scripts/generate_benchmark_plot.py --level subfamily --evaluation-mode cross_validation
```

Single-split benchmark plots:

```bash
python benchmark_scripts/generate_benchmark_plot.py --level family --evaluation-mode single_split
python benchmark_scripts/generate_benchmark_plot.py --level subfamily --evaluation-mode single_split
```

Single-split plots are saved to:

```text
benchmark_results/benchmark_plots/
```

Cross-validation plots are saved to:

```text
benchmark_results/cross_validation/benchmark_plots/
```

## Output Structure

Important cross-validation outputs:

```text
benchmark_results/cross_validation/
├── family/
│   ├── random_forest/
│   │   ├── fold_1/
│   │   ├── fold_2/
│   │   ├── fold_3/
│   │   ├── fold_metrics.csv
│   │   └── cross_validation_summary.json
│   └── ...
├── subfamily/
│   └── ...
├── benchmark_plots/
│   ├── model_performance_benchmark_family_level_cross_validation.pdf
│   └── model_performance_benchmark_subfamily_level_cross_validation.pdf
├── table2_summary.csv
├── table2_summary.md
├── table2_metric_definitions.md
└── accuracy_context_comparison.csv
```

Per-fold model output directories include:

- `classification_report*.txt`
- `classification_stats*.txt`
- `detailed_classification_results*.csv`
- `binary_classification_metrics*.csv`
- `summary_metrics.json`
- `traditional_roc_curve_{level}_level.pdf`
- `sensitivity_vs_specificity_{level}_level.pdf`
- `training_log.txt` and `training_loss_accuracy_history.pdf` for the neural network

Model artifacts are not saved by the maintained benchmark pipeline.

Family-level files use a `_family` suffix where needed.

Important single-split outputs:

```text
benchmark_results/
├── family/
│   ├── random_forest/
│   │   ├── classification_report_family.txt
│   │   ├── classification_stats_family.txt
│   │   ├── detailed_classification_results_family.csv
│   │   ├── binary_classification_metrics_family.csv
│   │   ├── summary_metrics.json
│   │   ├── traditional_roc_curve_family_level.pdf
│   │   └── sensitivity_vs_specificity_family_level.pdf
│   └── ...
├── subfamily/
│   └── ...
└── benchmark_plots/
    ├── model_performance_benchmark_family_level_classification.pdf
    └── model_performance_benchmark_subfamily_level_classification.pdf
```

Single-split mode does not create `fold_metrics.csv`, `cross_validation_summary.json`, or the cross-validation Table 2 summary files. Those are specific to `--evaluation-mode cross_validation`.

## Evaluation Summary

The benchmark uses a negative-control-aware one-vs-all evaluation.

For each target family or subfamily:

- Positive samples are fold-specific test proteins from that target class.
- Negative controls are selected from other superfamilies.
- The model is evaluated as target class vs. not target class.

Main Table 2 metrics are computed per fold and then averaged across folds:

- Accuracy: `(TP + TN) / (TP + TN + FP + FN)`
- Precision: `TP / (TP + FP)`
- Recall: `TP / (TP + FN)`
- F1-score: `2TP / (2TP + FP + FN)`
- AUC: macro-average of one-vs-all class AUC values within each fold, then averaged across folds

`accuracy_context_comparison.csv` also records positive-only original test accuracy for interpretation. That value is not the main negative-control-aware Table 2 accuracy.

In single-split mode, the same one-vs-all formulas are applied once on the single validation set. The benchmark plotter reads `summary_metrics.json` from each model directory and plots `one_vs_all_accuracy` when available.

## Feature Representation

Feature engineering is implemented in `benchmark_scripts/feature_engineering.py`.

The feature vector includes:

- Domain presence indicators.
- Normalized domain start/end positions.
- Domain scores transformed as `-log10(score)`.
- Separator start/end/length features, padded or truncated to 60 values.
- Ordered domain indices, padded or truncated to `MAX_DOMAINS`.
- Normalized domain count.

For a domain vocabulary of size `V` and `MAX_DOMAINS = 50`, the final feature length is:

```text
4V + 111
```

Feature scaling is fit only on the training partition for each split or fold, then applied to validation data.

## Key Configuration

Edit `benchmark_scripts/config.py` to change paths or training parameters:

- `PROTEIN_DATA_PATH`
- `SUPERFAMILY_MAP_PATH`
- `RESULTS_DIR`
- `CROSS_VALIDATION_RESULTS_DIR`
- `RANDOM_SEED`
- `CV_FOLDS`
- `MAX_DOMAINS`
- `PYTORCH_EPOCHS`
- `PYTORCH_PATIENCE`
- `PYTORCH_BATCH_SIZE`
- `PYTORCH_LR`

## Code Map

- `benchmark_scripts/run_benchmark.py`: main pipeline entrypoint.
- `benchmark_scripts/data_loader.py`: CSV loading and family/superfamily preprocessing.
- `benchmark_scripts/feature_engineering.py`: feature matrix and label encoding.
- `benchmark_scripts/data_splitting.py`: deterministic folds and negative control selection.
- `benchmark_scripts/models.py`: model registry and neural network architecture.
- `benchmark_scripts/training.py`: scikit-learn and PyTorch training logic.
- `benchmark_scripts/evaluation.py`: one-vs-all evaluation, metrics, reports, ROC plots.
- `benchmark_scripts/generate_benchmark_plot.py`: model comparison bar plots.
- `benchmark_scripts/generate_roc_plot.py`: standalone sensitivity/specificity plot generator for existing single-split outputs.

## Notes

- Current benchmark plots use only models registered in `MODELS`, so old result directories from removed models are ignored by the current plotter and Table 2 summary builder.
- The repository still contains historical outputs and notebooks. Use `benchmark_scripts/` and `benchmark_results/cross_validation/` as the current benchmark source of truth.
