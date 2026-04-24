import argparse
import json
import os

import pandas as pd

import config
from data_loader import load_protein_data, load_superfamily_map
from data_splitting import (
    create_cross_validation_splits_with_negatives,
    custom_split_dataset_with_negatives,
)
from evaluation import (
    compute_fold_summary_metrics,
    evaluate_model_detailed,
    generate_roc_curve,
    get_prediction_outputs,
    save_reports,
    summarize_cross_validation_metrics,
)
from feature_engineering import (
    apply_feature_scaler,
    build_domain_vocab,
    build_raw_feature_matrix,
    encode_labels,
    fit_feature_scaler,
    fit_label_encoder,
)
from generate_benchmark_plot import generate_benchmark_plots
from models import MODELS, MODEL_DISPLAY_NAMES
from seed_utils import set_global_seed
from training import train_and_evaluate_model


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def get_models_to_run(model_name):
    if model_name == 'all':
        return list(MODELS.keys())
    if model_name not in MODELS:
        raise ValueError(
            f"Model '{model_name}' not found in available models: {list(MODELS.keys())}"
        )
    return [model_name]


def clone_model_if_needed(model_info):
    cloned_model_info = model_info.copy()
    if cloned_model_info['type'] == 'sklearn':
        from sklearn.base import clone
        cloned_model_info['model'] = clone(cloned_model_info['model'])
    return cloned_model_info


def prepare_data_arrays(raw_X, y, train_indices, val_indices):
    X_train_raw = raw_X[train_indices]
    X_val_raw = raw_X[val_indices]
    feature_stats = fit_feature_scaler(X_train_raw)
    X_train = apply_feature_scaler(X_train_raw, feature_stats)
    X_val = apply_feature_scaler(X_val_raw, feature_stats)
    y_train = y[train_indices]
    y_val = y[val_indices]
    return X_train, y_train, X_val, y_val, feature_stats


def count_negative_control_assignments(target_test_mapping):
    return sum(len(mapping['negative']) for mapping in target_test_mapping.values())


def run_single_split(
    df,
    raw_X,
    y,
    label_encoder,
    superfamily_map,
    level,
    model_name,
    model_info,
):
    print("\n=== Step 3: Data Splitting and Negative Control Generation ===")
    train_indices, val_indices, is_negative_control, target_test_mapping = (
        custom_split_dataset_with_negatives(df, superfamily_map, level=level)
    )

    X_train, y_train, X_val, y_val, _ = prepare_data_arrays(
        raw_X,
        y,
        train_indices,
        val_indices,
    )

    print(f"Train set size: {len(X_train)}")
    print(f"Validation set size: {len(X_val)} (includes negative controls)")
    print(
        "Number of negative control assignments: "
        f"{count_negative_control_assignments(target_test_mapping)}"
    )

    model_output_dir = os.path.join(config.RESULTS_DIR, level, model_name)
    ensure_dir(model_output_dir)
    print(f"Output directory: {model_output_dir}")

    trained_model = train_and_evaluate_model(
        model_name,
        clone_model_if_needed(model_info),
        {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'num_classes': len(label_encoder.classes_),
            'input_dim': raw_X.shape[1],
        },
        model_output_dir,
    )

    predictions, confidences, probabilities = get_prediction_outputs(
        trained_model,
        model_info['type'],
        X_val,
    )
    report, results_df = evaluate_model_detailed(
        df,
        predictions,
        confidences,
        label_encoder,
        val_indices,
        train_indices,
        is_negative_control,
        target_test_mapping,
        level,
        superfamily_map,
    )
    summary_metrics = compute_fold_summary_metrics(
        report,
        probabilities,
        label_encoder,
        target_test_mapping,
        val_indices,
    )
    save_reports(
        df,
        report,
        results_df,
        target_test_mapping,
        train_indices,
        model_output_dir,
        level,
        summary_metrics=summary_metrics,
    )
    generate_roc_curve(results_df, model_output_dir, level)

    print(f"Model {model_name} completed!")
    print(f"One-vs-All Accuracy (incl. Negative Controls): {summary_metrics['accuracy'] * 100:.2f}%")


def save_cross_validation_model_outputs(model_output_dir, fold_metrics):
    fold_metrics_df = pd.DataFrame(fold_metrics)
    fold_metrics_df.to_csv(
        os.path.join(model_output_dir, 'fold_metrics.csv'),
        index=False,
    )

    summary_metrics = summarize_cross_validation_metrics(fold_metrics)
    with open(os.path.join(model_output_dir, 'cross_validation_summary.json'), 'w') as f:
        json.dump(summary_metrics, f, indent=2)

    return summary_metrics


def build_table2_outputs():
    cv_dir = config.CROSS_VALIDATION_RESULTS_DIR
    ensure_dir(cv_dir)

    per_level_frames = {}
    for level in ['family', 'subfamily']:
        level_dir = os.path.join(cv_dir, level)
        if not os.path.exists(level_dir):
            continue

        rows = []
        for model_name in sorted(MODELS):
            summary_path = os.path.join(level_dir, model_name, 'cross_validation_summary.json')
            if not os.path.exists(summary_path):
                continue

            with open(summary_path) as f:
                metrics = json.load(f)

            rows.append({
                'model_key': model_name,
                'Method': MODEL_DISPLAY_NAMES.get(model_name, model_name.replace('_', ' ').title()),
                'Accuracy (%)': metrics['accuracy'] * 100,
                'Precision (%)': metrics['precision'] * 100,
                'Recall (%)': metrics['recall'] * 100,
                'F1-Score (%)': metrics['f1_score'] * 100,
                'AUC (%)': metrics['auc'] * 100,
                'Original Test Accuracy (%)': metrics['original_test_accuracy'] * 100,
            })

        if not rows:
            continue

        level_df = pd.DataFrame(rows).sort_values('Method')
        per_level_frames[level] = level_df
        level_df.to_csv(
            os.path.join(level_dir, f'table2_summary_{level}.csv'),
            index=False,
        )

    if not per_level_frames:
        return

    all_method_keys = sorted({
        row['model_key']
        for level_df in per_level_frames.values()
        for _, row in level_df.iterrows()
    })

    combined_rows = []
    for model_key in all_method_keys:
        row = {
            'Method': MODEL_DISPLAY_NAMES.get(model_key, model_key.replace('_', ' ').title()),
        }
        for level in ['family', 'subfamily']:
            level_df = per_level_frames.get(level)
            if level_df is None:
                for metric_name in [
                    'Accuracy (%)',
                    'Precision (%)',
                    'Recall (%)',
                    'F1-Score (%)',
                    'AUC (%)',
                ]:
                    row[f'{level.capitalize()} {metric_name}'] = None
                continue

            match = level_df[level_df['model_key'] == model_key]
            if match.empty:
                for metric_name in [
                    'Accuracy (%)',
                    'Precision (%)',
                    'Recall (%)',
                    'F1-Score (%)',
                    'AUC (%)',
                ]:
                    row[f'{level.capitalize()} {metric_name}'] = None
            else:
                match_row = match.iloc[0]
                for metric_name in [
                    'Accuracy (%)',
                    'Precision (%)',
                    'Recall (%)',
                    'F1-Score (%)',
                    'AUC (%)',
                ]:
                    row[f'{level.capitalize()} {metric_name}'] = match_row[metric_name]
        combined_rows.append(row)

    combined_df = pd.DataFrame(combined_rows)
    combined_csv_path = os.path.join(cv_dir, 'table2_summary.csv')
    combined_df.to_csv(combined_csv_path, index=False)

    markdown_df = combined_df.copy()
    for col in markdown_df.columns:
        if col != 'Method':
            markdown_df[col] = markdown_df[col].map(
                lambda value: "" if pd.isna(value) else f"{value:.2f}"
            )
    with open(os.path.join(cv_dir, 'table2_summary.md'), 'w', encoding='utf-8') as f:
        f.write(markdown_df.to_markdown(index=False))
        f.write("\n")

    with open(os.path.join(cv_dir, 'table2_metric_definitions.md'), 'w', encoding='utf-8') as f:
        f.write("# Table 2 Metric Definitions\n\n")
        f.write("- Accuracy: one-vs-all accuracy with negative controls, computed in each fold as (TP + TN) / (TP + TN + FP + FN), then averaged across the 3 folds.\n")
        f.write("- Precision: computed in each fold from aggregated TP and FP as TP / (TP + FP), then averaged across the 3 folds.\n")
        f.write("- Recall: computed in each fold from aggregated TP and FN as TP / (TP + FN), then averaged across the 3 folds.\n")
        f.write("- F1-Score: computed in each fold from aggregated TP, FP, and FN as 2TP / (2TP + FP + FN), then averaged across the 3 folds.\n")
        f.write("- AUC: for each fold, build one-vs-all binary labels for every class using the class-specific positive set and negative controls, compute ROC AUC from that class score, macro-average across valid classes, then average across the 3 folds.\n")
        f.write("- Original Test Accuracy: conventional positive-only test accuracy, tracked separately for context and not used in the Table 2 main columns.\n")

    accuracy_rows = []
    for level, level_df in per_level_frames.items():
        accuracy_rows.extend([
            {
                'Level': level.capitalize(),
                'Method': row['Method'],
                'One-vs-All Accuracy (%)': row['Accuracy (%)'],
                'Original Test Accuracy (%)': row['Original Test Accuracy (%)'],
            }
            for _, row in level_df.iterrows()
        ])
    pd.DataFrame(accuracy_rows).to_csv(
        os.path.join(cv_dir, 'accuracy_context_comparison.csv'),
        index=False,
    )


def run_cross_validation(
    df,
    raw_X,
    y,
    label_encoder,
    superfamily_map,
    level,
    model_name,
    model_info,
    n_folds,
):
    fold_splits = create_cross_validation_splits_with_negatives(
        df,
        superfamily_map,
        level=level,
        n_folds=n_folds,
    )

    model_output_dir = os.path.join(config.CROSS_VALIDATION_RESULTS_DIR, level, model_name)
    ensure_dir(model_output_dir)
    fold_metrics = []

    for fold in fold_splits:
        fold_number = fold['fold_index'] + 1
        print("\n" + "-" * 50)
        print(f"Fold {fold_number}/{n_folds}")
        print("-" * 50)

        fold_output_dir = os.path.join(model_output_dir, f'fold_{fold_number}')
        ensure_dir(fold_output_dir)

        train_indices = fold['train_indices']
        val_indices = fold['val_indices']
        is_negative_control = fold['is_negative_control']
        target_test_mapping = fold['target_test_mapping']

        X_train, y_train, X_val, y_val, _ = prepare_data_arrays(
            raw_X,
            y,
            train_indices,
            val_indices,
        )

        print(f"Train set size: {len(X_train)}")
        print(f"Validation set size: {len(X_val)} (includes negative controls)")
        print(
            "Number of negative control assignments: "
            f"{count_negative_control_assignments(target_test_mapping)}"
        )

        trained_model = train_and_evaluate_model(
            model_name,
            clone_model_if_needed(model_info),
            {
                'X_train': X_train,
                'y_train': y_train,
                'X_val': X_val,
                'y_val': y_val,
                'num_classes': len(label_encoder.classes_),
                'input_dim': raw_X.shape[1],
            },
            fold_output_dir,
        )

        predictions, confidences, probabilities = get_prediction_outputs(
            trained_model,
            model_info['type'],
            X_val,
        )
        report, results_df = evaluate_model_detailed(
            df,
            predictions,
            confidences,
            label_encoder,
            val_indices,
            train_indices,
            is_negative_control,
            target_test_mapping,
            level,
            superfamily_map,
        )
        summary_metrics = compute_fold_summary_metrics(
            report,
            probabilities,
            label_encoder,
            target_test_mapping,
            val_indices,
        )
        summary_metrics['fold'] = fold_number
        fold_metrics.append(summary_metrics)

        save_reports(
            df,
            report,
            results_df,
            target_test_mapping,
            train_indices,
            fold_output_dir,
            level,
            summary_metrics=summary_metrics,
        )
        generate_roc_curve(results_df, fold_output_dir, level)

        print(
            f"Fold {fold_number} one-vs-all accuracy: "
            f"{summary_metrics['accuracy'] * 100:.2f}%"
        )

    summary = save_cross_validation_model_outputs(model_output_dir, fold_metrics)
    print(
        f"Cross-validation summary for {model_name}: "
        f"Accuracy={summary['accuracy'] * 100:.2f}%, "
        f"Precision={summary['precision'] * 100:.2f}%, "
        f"Recall={summary['recall'] * 100:.2f}%, "
        f"F1={summary['f1_score'] * 100:.2f}%, "
        f"AUC={summary['auc'] * 100:.2f}%"
    )


def main():
    parser = argparse.ArgumentParser(description="Run benchmarks for protein classification.")
    parser.add_argument(
        '--level',
        type=str,
        required=True,
        choices=['subfamily', 'family'],
        help="The classification level to run.",
    )
    parser.add_argument(
        '--model',
        type=str,
        default='all',
        help="The model to run. Use 'all' or a specific model key from models.py.",
    )
    parser.add_argument(
        '--evaluation-mode',
        type=str,
        default='single_split',
        choices=['single_split', 'cross_validation'],
        help="Run the original single split or deterministic classwise cross-validation.",
    )
    parser.add_argument(
        '--folds',
        type=int,
        default=config.CV_FOLDS,
        help="Number of folds for cross-validation mode.",
    )

    args = parser.parse_args()

    print("=" * 80)
    print(f"AutoML Protein Classification - {args.level.capitalize()} Level")
    print(f"Evaluation mode: {args.evaluation_mode}")
    print("=" * 80)

    set_global_seed(config.RANDOM_SEED)
    print(f"Using global random seed: {config.RANDOM_SEED}")

    print("\n=== Step 1: Loading Data ===")
    df = load_protein_data(config.PROTEIN_DATA_PATH, level=args.level)
    superfamily_map = load_superfamily_map(config.SUPERFAMILY_MAP_PATH)
    print(f"Data loaded for {args.level}-level classification.")
    print(f"Dataset shape: {df.shape}")

    print("\n=== Step 2: Building Features ===")
    label_encoder = fit_label_encoder(df, args.level)
    domain_vocab = build_domain_vocab(df)
    raw_X = build_raw_feature_matrix(df, domain_vocab, max_domains=config.MAX_DOMAINS)
    y = encode_labels(df, label_encoder, args.level)
    print(f"Raw feature matrix shape: {raw_X.shape}")
    print(f"Number of classes: {len(label_encoder.classes_)}")

    models_to_run = get_models_to_run(args.model)
    print("\n=== Step 4: Model Training and Evaluation ===")
    print(f"Models to run: {models_to_run}")

    for model_name in models_to_run:
        print("\n" + "=" * 50)
        print(f"Processing model: {model_name}")
        print("=" * 50)
        model_info = MODELS[model_name]

        if args.evaluation_mode == 'single_split':
            run_single_split(
                df,
                raw_X,
                y,
                label_encoder,
                superfamily_map,
                args.level,
                model_name,
                model_info,
            )
        else:
            run_cross_validation(
                df,
                raw_X,
                y,
                label_encoder,
                superfamily_map,
                args.level,
                model_name,
                model_info,
                args.folds,
            )

    if args.evaluation_mode == 'single_split' and len(models_to_run) > 1:
        print("\n" + "=" * 50)
        print("Step 5: Generating Performance Benchmark")
        print("=" * 50)
        print(f"Generating performance benchmark plot for {args.level} level...")
        generate_benchmark_plots(args.level)
    elif args.evaluation_mode == 'cross_validation':
        build_table2_outputs()
        if len(models_to_run) > 1:
            print("\n" + "=" * 50)
            print("Step 5: Generating Cross-Validation Performance Benchmark")
            print("=" * 50)
            print(f"Generating cross-validation benchmark plot for {args.level} level...")
            generate_benchmark_plots(
                args.level,
                evaluation_mode='cross_validation',
            )
        print("\nCross-validation outputs updated:")
        print(f"  - {os.path.join(config.CROSS_VALIDATION_RESULTS_DIR, 'table2_summary.csv')}")
        print(f"  - {os.path.join(config.CROSS_VALIDATION_RESULTS_DIR, 'table2_summary.md')}")
        print(f"  - {os.path.join(config.CROSS_VALIDATION_RESULTS_DIR, 'table2_metric_definitions.md')}")

    print("\n" + "=" * 80)
    print("Benchmark Pipeline Completed Successfully!")
    print("=" * 80)

    if args.evaluation_mode == 'single_split':
        print(f"Results saved to: {os.path.join(config.RESULTS_DIR, args.level)}")
    else:
        print(
            f"Results saved to: "
            f"{os.path.join(config.CROSS_VALIDATION_RESULTS_DIR, args.level)}"
        )


if __name__ == "__main__":
    main()
