import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, roc_auc_score, roc_curve
from tabulate import tabulate


def get_prediction_outputs(model, model_type, X_val):
    """
    Get predicted labels, max confidence, and full class probabilities.
    """
    if model_type == 'pytorch':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        with torch.no_grad():
            features = torch.FloatTensor(X_val).to(device)
            outputs = model(features)
            probabilities = torch.nn.functional.softmax(outputs, dim=1).cpu().numpy()
    elif model_type == 'sklearn':
        probabilities = model.predict_proba(X_val)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    predictions = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1)
    return predictions, confidences, probabilities


def analyze_misclassification(true_class, pred_class, level, family_to_superfamily_map):
    if level == 'subfamily':
        true_family = '.'.join(str(true_class).split('.')[:3])
        pred_family = '.'.join(str(pred_class).split('.')[:3])
        return 'same_family' if true_family == pred_family else 'different_family'

    if level == 'family':
        true_superfamily = family_to_superfamily_map.get(str(true_class), 'Unknown')
        pred_superfamily = family_to_superfamily_map.get(str(pred_class), 'Unknown')
        if true_superfamily != 'Unknown' and true_superfamily == pred_superfamily:
            return 'same_superfamily'
        return 'different_superfamily'

    return 'unknown'


def evaluate_model_detailed(
    df,
    predictions,
    confidences,
    label_encoder,
    val_indices,
    train_indices,
    is_negative_control,
    target_test_mapping,
    level,
    family_to_superfamily_map,
):
    """
    Perform per-class detailed evaluation using the one-vs-all setup with negative controls.
    """
    target_col = 'Family' if level == 'family' else 'Subfamily'

    results_df = pd.DataFrame({
        'Protein': df.loc[val_indices, 'Accession'].values,
        'True_Label': df.loc[val_indices, target_col].values,
        'Predicted_Label': label_encoder.inverse_transform(predictions),
        'Confidence': confidences,
        'Index': val_indices,
    })
    results_df['is_negative_control'] = results_df['Index'].apply(
        lambda x: is_negative_control.get(x, False)
    )

    report_metrics = defaultdict(lambda: {
        'train_count': 0,
        'test_count': 0,
        'correct': 0,
        'size': 0,
        'misclassified': [],
        'same_level_errors': 0,
        'diff_level_errors': 0,
        'TP': 0,
        'FP': 0,
        'TN': 0,
        'FN': 0,
        'negative_count': 0,
    })

    class_counts = df[target_col].value_counts()
    for class_name, count in class_counts.items():
        report_metrics[class_name]['size'] = count

    train_counts = df.iloc[train_indices][target_col].value_counts()
    for class_name, count in train_counts.items():
        report_metrics[class_name]['train_count'] = count

    for class_name, mapping in target_test_mapping.items():
        report_metrics[class_name]['negative_count'] = len(mapping['negative'])

    for _, row in results_df.iterrows():
        true_label = row['True_Label']
        pred_label = row['Predicted_Label']
        data_idx = row['Index']

        if not row['is_negative_control']:
            report_metrics[true_label]['test_count'] += 1
            if true_label == pred_label:
                report_metrics[true_label]['correct'] += 1
            else:
                error_type = analyze_misclassification(
                    true_label,
                    pred_label,
                    level,
                    family_to_superfamily_map,
                )
                if 'same' in error_type:
                    report_metrics[true_label]['same_level_errors'] += 1
                else:
                    report_metrics[true_label]['diff_level_errors'] += 1
                report_metrics[true_label]['misclassified'].append({
                    'Protein': row['Protein'],
                    'Predicted_as': pred_label,
                    'Confidence': row['Confidence'],
                    'Error_Type': error_type,
                })

        for class_name, mapping in target_test_mapping.items():
            if data_idx in mapping['positive']:
                if pred_label == class_name:
                    report_metrics[class_name]['TP'] += 1
                else:
                    report_metrics[class_name]['FN'] += 1
            elif data_idx in mapping['negative']:
                if pred_label != class_name:
                    report_metrics[class_name]['TN'] += 1
                else:
                    report_metrics[class_name]['FP'] += 1

    final_report = {}
    for class_name in class_counts.index:
        metrics = report_metrics[class_name]
        tp = metrics['TP']
        tn = metrics['TN']
        fp = metrics['FP']
        fn = metrics['FN']

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        binary_accuracy = (
            (tp + tn) / (tp + tn + fp + fn)
            if (tp + tn + fp + fn) > 0
            else 0
        )

        final_report[class_name] = metrics
        final_report[class_name].update({
            'Accuracy_Original_Test_Set': (
                metrics['correct'] / metrics['test_count'] * 100
                if metrics['test_count'] > 0
                else 0
            ),
            'Precision': precision,
            'Recall': recall,
            'Specificity': specificity,
            'F1_Score': f1,
            'Accuracy_incl_Negative_Controls': binary_accuracy * 100,
        })

    return final_report, results_df


def compute_fold_summary_metrics(report, probabilities, label_encoder, target_test_mapping, val_indices):
    total_tp = sum(metrics['TP'] for metrics in report.values())
    total_fp = sum(metrics['FP'] for metrics in report.values())
    total_tn = sum(metrics['TN'] for metrics in report.values())
    total_fn = sum(metrics['FN'] for metrics in report.values())
    total_test = sum(metrics['test_count'] for metrics in report.values())
    total_correct = sum(metrics['correct'] for metrics in report.values())

    accuracy = (
        (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn)
        if (total_tp + total_tn + total_fp + total_fn) > 0
        else 0
    )
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1_score = (
        2 * total_tp / (2 * total_tp + total_fp + total_fn)
        if (2 * total_tp + total_fp + total_fn) > 0
        else 0
    )
    original_accuracy = total_correct / total_test if total_test > 0 else 0

    index_to_position = {}
    for position, idx in enumerate(val_indices):
        index_to_position[idx] = position

    auc_values = []
    for class_name, mapping in target_test_mapping.items():
        positive_indices = mapping['positive']
        negative_indices = mapping['negative']
        if not positive_indices or not negative_indices:
            continue

        class_idx = label_encoder.transform([class_name])[0]
        selected_indices = positive_indices + negative_indices
        y_true = np.array([1] * len(positive_indices) + [0] * len(negative_indices))
        y_scores = np.array([
            probabilities[index_to_position[idx], class_idx]
            for idx in selected_indices
        ])

        if len(np.unique(y_true)) < 2:
            continue

        auc_values.append(roc_auc_score(y_true, y_scores))

    macro_auc = float(np.mean(auc_values)) if auc_values else 0.0

    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1_score),
        'auc': float(macro_auc),
        'original_test_accuracy': float(original_accuracy),
        'total_tp': int(total_tp),
        'total_fp': int(total_fp),
        'total_tn': int(total_tn),
        'total_fn': int(total_fn),
        'total_test_samples': int(total_test),
        'total_correct_predictions': int(total_correct),
    }


def summarize_cross_validation_metrics(fold_metrics):
    summary = {}
    metric_keys = ['accuracy', 'precision', 'recall', 'f1_score', 'auc', 'original_test_accuracy']
    for key in metric_keys:
        summary[key] = float(np.mean([metrics[key] for metrics in fold_metrics]))
    summary['fold_count'] = len(fold_metrics)
    return summary


def generate_verbose_report_text(df, report, target_test_mapping, level, train_indices):
    content = f"\n=== Detailed {level.capitalize()} Classification Report ===\n"
    content += "-" * 100 + "\n"

    target_col = 'Family' if level == 'family' else 'Subfamily'
    error_type_same = 'same_superfamily' if level == 'family' else 'same_family'
    error_type_diff = 'different_superfamily' if level == 'family' else 'different_family'

    for class_name, metrics in report.items():
        total_size = metrics['size']
        content += f"\n{target_col}: {class_name}\n"
        content += f"Total Size: {total_size} members\n"

        if total_size == 1:
            content += "Data Split: Single member (used in both training and testing)\n"
        elif total_size == 2:
            content += "Data Split: Two members (1 for training, 1 for testing)\n"
        else:
            content += f"Data Split: {total_size} members (split by the current evaluation protocol)\n"

        content += "\nTraining Set Statistics:\n"
        content += f"  - Number of training proteins: {metrics['train_count']}\n"

        training_proteins = []
        for idx in train_indices:
            protein = df.iloc[idx]
            if protein[target_col] == class_name:
                training_proteins.append((idx, protein))

        if training_proteins:
            content += "    Training Protein" + ("s:" if len(training_proteins) > 1 else ":") + "\n"
            for _, protein in training_proteins:
                content += (
                    f"      - Accession: {protein['Accession']} | "
                    f"Subfamily: {protein['Subfamily']} | Family: {protein['Family']}\n"
                )

        content += "\nTesting Set Statistics:\n"
        content += f"  - Number of test proteins: {metrics['test_count']}\n"

        if class_name in target_test_mapping:
            positive_indices = target_test_mapping[class_name]['positive']
            if positive_indices:
                content += "    Test Protein" + ("s:" if len(positive_indices) > 1 else ":") + "\n"
                for idx in positive_indices:
                    protein = df.iloc[idx]
                    content += (
                        f"      - Accession: {protein['Accession']} | "
                        f"Subfamily: {protein['Subfamily']} | Family: {protein['Family']}\n"
                    )

        content += f"  - Number of negative controls: {metrics['negative_count']}\n"

        if class_name in target_test_mapping:
            negative_indices = target_test_mapping[class_name]['negative']
            if negative_indices:
                content += "    Negative Controls:\n"
                for i, idx in enumerate(negative_indices, 1):
                    protein = df.iloc[idx]
                    content += (
                        f"      {i}. Accession: {protein['Accession']} | "
                        f"Subfamily: {protein['Subfamily']} | Family: {protein['Family']}\n"
                    )

        content += f"  - Correct predictions: {metrics['correct']}\n"
        content += f"  - Accuracy (Original Test Set): {metrics['Accuracy_Original_Test_Set']:.2f}%\n"

        content += "\nBinary Classification Metrics (with negative controls):\n"
        content += f"  - True Positives (TP): {metrics['TP']}\n"
        content += f"  - False Positives (FP): {metrics['FP']}\n"
        content += f"  - True Negatives (TN): {metrics['TN']}\n"
        content += f"  - False Negatives (FN): {metrics['FN']}\n"
        content += f"  - Precision: {metrics['Precision']:.4f}\n"
        content += f"  - Recall/Sensitivity: {metrics['Recall']:.4f}\n"
        content += f"  - Specificity: {metrics['Specificity']:.4f}\n"
        content += f"  - F1 Score: {metrics['F1_Score']:.4f}\n"
        content += f"  - Accuracy (incl. Negative Controls): {metrics['Accuracy_incl_Negative_Controls']:.4f}\n"

        misclassified_count = len(metrics['misclassified'])
        if misclassified_count > 0:
            content += "\nMisclassification Analysis:\n"
            content += f"  - Total misclassifications: {misclassified_count}\n"
            content += f"  - {error_type_same.replace('_', ' ').title()} errors: {metrics['same_level_errors']}\n"
            content += f"  - {error_type_diff.replace('_', ' ').title()} errors: {metrics['diff_level_errors']}\n"

            content += "\nMisclassified Proteins Details:\n"
            for misc in metrics['misclassified']:
                content += f"  - Protein: {misc['Protein']}\n"
                content += f"    Predicted as: {misc['Predicted_as']}\n"
                content += f"    Confidence: {misc['Confidence']:.4f}\n"
                content += f"    Error Type: {misc['Error_Type']}\n"

        content += "-" * 100 + "\n"

    return content


def save_reports(
    df,
    report,
    results_df,
    target_test_mapping,
    train_indices,
    output_dir,
    level,
    summary_metrics=None,
):
    print(f"Saving reports to {output_dir}")
    suffix = f"_{level}" if level == 'family' else ""

    verbose_content = generate_verbose_report_text(
        df,
        report,
        target_test_mapping,
        level,
        train_indices,
    )
    report_filename = f'classification_report{suffix}.txt'
    with open(os.path.join(output_dir, report_filename), 'w', encoding='utf-8') as f:
        f.write(verbose_content)

    results_filename = f'detailed_classification_results{suffix}.csv'
    results_output = results_df.rename(columns={
        'True_Label': f'True_{level.capitalize()}',
        'Predicted_Label': f'Predicted_{level.capitalize()}',
    })
    results_output.to_csv(os.path.join(output_dir, results_filename), index=False)

    binary_metrics_data = []
    for class_name, metrics in report.items():
        binary_metrics_data.append({
            level.capitalize(): class_name,
            'TP': metrics['TP'],
            'FP': metrics['FP'],
            'TN': metrics['TN'],
            'FN': metrics['FN'],
            'Precision': metrics['Precision'],
            'Recall': metrics['Recall'],
            'Specificity': metrics['Specificity'],
            'F1_Score': metrics['F1_Score'],
            'Accuracy_Original_Test_Set': f"{metrics['Accuracy_Original_Test_Set']:.2f}%",
            'Accuracy_incl_Negative_Controls': f"{metrics['Accuracy_incl_Negative_Controls']:.4f}",
            'Test_Samples': metrics['test_count'],
            'Negative_Controls': metrics['negative_count'],
        })
    binary_metrics_filename = f'binary_classification_metrics{suffix}.csv'
    pd.DataFrame(binary_metrics_data).to_csv(
        os.path.join(output_dir, binary_metrics_filename),
        index=False,
    )

    stats_filename = f'classification_stats{suffix}.txt'
    stats_content = generate_classification_stats(results_df, report, target_test_mapping, level)
    with open(os.path.join(output_dir, stats_filename), 'w', encoding='utf-8') as f:
        f.write(stats_content)

    if summary_metrics is None:
        total_test = sum(metrics['test_count'] for metrics in report.values())
        total_correct = sum(metrics['correct'] for metrics in report.values())
        total_tp = sum(metrics['TP'] for metrics in report.values())
        total_fp = sum(metrics['FP'] for metrics in report.values())
        total_tn = sum(metrics['TN'] for metrics in report.values())
        total_fn = sum(metrics['FN'] for metrics in report.values())
        summary_metrics = {
            'accuracy': (
                (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn)
                if (total_tp + total_tn + total_fp + total_fn) > 0
                else 0
            ),
            'precision': total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0,
            'recall': total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0,
            'f1_score': (
                2 * total_tp / (2 * total_tp + total_fp + total_fn)
                if (2 * total_tp + total_fp + total_fn) > 0
                else 0
            ),
            'auc': None,
            'original_test_accuracy': total_correct / total_test if total_test > 0 else 0,
            'total_tp': total_tp,
            'total_fp': total_fp,
            'total_tn': total_tn,
            'total_fn': total_fn,
            'total_test_samples': total_test,
            'total_correct_predictions': total_correct,
        }

    with open(os.path.join(output_dir, 'summary_metrics.json'), 'w') as f:
        json.dump(summary_metrics, f, indent=2)


def generate_classification_stats(results_df, report, target_test_mapping, level):
    content = ""
    content += "=== Confidence Threshold Analysis ===\n\n"

    original_test_df = results_df[~results_df['is_negative_control']]
    total_original = len(original_test_df)
    confidence_data = []

    total_tp = sum(metrics['TP'] for metrics in report.values())
    total_fp = sum(metrics['FP'] for metrics in report.values())
    total_tn = sum(metrics['TN'] for metrics in report.values())
    total_fn = sum(metrics['FN'] for metrics in report.values())

    thresholds = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    for threshold in thresholds:
        if threshold == 0.0:
            original_test_retained = original_test_df
            threshold_label = "0.0 (Full Test Set)"
            accuracy = (
                (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn) * 100
                if (total_tp + total_tn + total_fp + total_fn) > 0
                else 0
            )
        else:
            original_test_retained = original_test_df[original_test_df['Confidence'] >= threshold]
            threshold_label = f"{threshold:.1f}"
            all_samples_retained = results_df[results_df['Confidence'] >= threshold]

            if len(all_samples_retained) > 0:
                threshold_tp = 0
                threshold_tn = 0
                threshold_fp = 0
                threshold_fn = 0
                threshold_indices = set(all_samples_retained['Index'])

                for class_name, mapping in target_test_mapping.items():
                    positive_above_threshold = [
                        idx for idx in mapping['positive'] if idx in threshold_indices
                    ]
                    negative_above_threshold = [
                        idx for idx in mapping['negative'] if idx in threshold_indices
                    ]

                    for idx in positive_above_threshold:
                        sample_row = all_samples_retained[all_samples_retained['Index'] == idx]
                        if not sample_row.empty:
                            pred_label = sample_row.iloc[0]['Predicted_Label']
                            if pred_label == class_name:
                                threshold_tp += 1
                            else:
                                threshold_fn += 1

                    for idx in negative_above_threshold:
                        sample_row = all_samples_retained[all_samples_retained['Index'] == idx]
                        if not sample_row.empty:
                            pred_label = sample_row.iloc[0]['Predicted_Label']
                            if pred_label != class_name:
                                threshold_tn += 1
                            else:
                                threshold_fp += 1

                total_threshold_samples = threshold_tp + threshold_tn + threshold_fp + threshold_fn
                accuracy = (
                    (threshold_tp + threshold_tn) / total_threshold_samples * 100
                    if total_threshold_samples > 0
                    else 0
                )
            else:
                accuracy = 0.0

        samples_retained = len(original_test_retained)
        percent_retained = (samples_retained / total_original * 100) if total_original > 0 else 0
        confidence_data.append([
            threshold_label,
            samples_retained,
            f"{percent_retained:.1f}",
            f"{accuracy:.2f}",
        ])

    level_name = level.capitalize()
    headers = [
        "Confidence Threshold",
        "Original Test Proteins Above Threshold",
        "% of Original Test Set Retained",
        "One-vs-All Accuracy (%)",
    ]
    content += tabulate(confidence_data, headers=headers, tablefmt="grid")
    content += "\n\n"

    content += f"""
Column Definitions:
* Confidence Threshold: The threshold value applied. '0.0' indicates evaluation on the complete test set without filtering by confidence.
* Original Test Proteins Above Threshold: The number of original test proteins, excluding negative controls, with confidence >= the threshold.
* % of Original Test Set Retained: The percentage of original test proteins retained after thresholding.
* One-vs-All Accuracy (%): For each {level_name.lower()}, treats the classification as a binary problem with its target positives and class-specific negative controls. Accuracy is (TP + TN) / (TP + TN + FP + FN).
"""

    content += "\n\n"

    overall_accuracy_binary = (
        (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn) * 100
        if (total_tp + total_tn + total_fp + total_fn) > 0
        else 0
    )
    classification_stats_data = [
        ["Total Test Proteins (Original Set)", sum(metrics['test_count'] for metrics in report.values())],
        ["Total Negative Controls", sum(metrics['negative_count'] for metrics in report.values())],
        ["Total Test Samples (incl. Negative Controls)", total_tp + total_tn + total_fp + total_fn],
        ["Total Correct Predictions (Original Set)", sum(metrics['correct'] for metrics in report.values())],
        ["One-vs-All Accuracy (incl. Negative Controls)", f"{overall_accuracy_binary:.2f}%"],
    ]

    content += "=== Overall Classification Statistics (One-vs-All Approach) ===\n"
    content += tabulate(classification_stats_data, headers=["Metric", "Value"], tablefmt="grid")
    content += "\n\n"

    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    overall_specificity = total_tn / (total_tn + total_fp) if (total_tn + total_fp) > 0 else 0
    overall_f1 = (
        2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        if (overall_precision + overall_recall) > 0
        else 0
    )
    overall_accuracy_binary_decimal = (
        (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn)
        if (total_tp + total_tn + total_fp + total_fn) > 0
        else 0
    )

    binary_stats_data = [
        ["True Positives (TP)", total_tp],
        ["False Positives (FP)", total_fp],
        ["True Negatives (TN)", total_tn],
        ["False Negatives (FN)", total_fn],
        ["Precision", f"{overall_precision:.4f}"],
        ["Recall/Sensitivity", f"{overall_recall:.4f}"],
        ["Specificity", f"{overall_specificity:.4f}"],
        ["F1 Score", f"{overall_f1:.4f}"],
        ["One-vs-All Accuracy", f"{overall_accuracy_binary_decimal:.4f}"],
    ]

    content += "=== One-vs-All Binary Classification Metrics ===\n"
    content += (
        f"\nNote: These metrics treat each {level_name.lower()} as a separate binary problem "
        f"against its class-specific negative controls, then aggregate the counts across classes.\n\n"
    )
    content += tabulate(binary_stats_data, headers=["Metric", "Value"], tablefmt="grid")
    content += "\n\n"

    total_misclassifications = sum(len(metrics['misclassified']) for metrics in report.values())
    total_same_level_errors = sum(metrics['same_level_errors'] for metrics in report.values())
    total_diff_level_errors = sum(metrics['diff_level_errors'] for metrics in report.values())

    content += "=== Misclassification Statistics (Original Test Set) ===\n"
    if total_misclassifications > 0:
        error_type_same = 'Same Superfamily Errors' if level == 'family' else 'Same Family Errors'
        error_type_diff = 'Different Superfamily Errors' if level == 'family' else 'Different Family Errors'
        misclassification_data = [
            ["Total Misclassifications", total_misclassifications, "100%"],
            [error_type_same, total_same_level_errors, f"{(total_same_level_errors / total_misclassifications * 100):.2f}%"],
            [error_type_diff, total_diff_level_errors, f"{(total_diff_level_errors / total_misclassifications * 100):.2f}%"],
        ]
        content += tabulate(
            misclassification_data,
            headers=["Error Type", "Count", "Percentage"],
            tablefmt="grid",
        )
    else:
        content += "No misclassifications found."

    return content


def generate_roc_curve(results_df, output_dir, level):
    if 'Confidence' not in results_df.columns:
        print("Warning: 'Confidence' column not found. Cannot generate sensitivity/specificity curve.")
        return

    y_true_binary = (results_df['True_Label'] == results_df['Predicted_Label']).astype(int)
    y_scores = results_df['Confidence']

    if len(y_true_binary.unique()) < 2:
        print("Warning: Only one class present. Cannot generate sensitivity/specificity curve.")
        return

    thresholds = np.linspace(0, 1, 101)
    sensitivity_values = []
    specificity_values = []

    for threshold in thresholds:
        y_pred_binary = (y_scores >= threshold).astype(int)
        tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
        tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
        fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
        fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity_values.append(sensitivity)
        specificity_values.append(specificity)

    optimal_idx = np.argmax(np.array(sensitivity_values) + np.array(specificity_values))
    optimal_threshold = thresholds[optimal_idx]

    plt.figure(figsize=(10, 8))
    plt.plot(thresholds, sensitivity_values, 'o-', color='blue', linewidth=2, markersize=4, label='Sensitivity')
    plt.plot(thresholds, specificity_values, 'o-', color='darkred', linewidth=2, markersize=4, label='Specificity')
    plt.axvline(
        x=optimal_threshold,
        color='gray',
        linestyle='--',
        alpha=0.7,
        label=f'Optimal Threshold = {optimal_threshold:.2f}',
    )

    plt.xlabel('Probability cutoff', fontsize=12, fontweight='bold')
    plt.ylabel('Sensitivity/Specificity', fontsize=12, fontweight='bold')
    plt.title(
        f'Sensitivity vs Specificity ({level.capitalize()}-Level)',
        fontsize=14,
        fontweight='bold',
        pad=20,
    )
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.grid(True, alpha=0.3, which='major')
    plt.legend(loc='center right', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sensitivity_specificity_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()

    fpr, tpr, _ = roc_curve(y_true_binary, y_scores)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='darkorange', linewidth=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', linewidth=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Traditional ROC Curve ({level.capitalize()}-Level)')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curve_traditional.png'), dpi=300, bbox_inches='tight')
    plt.close()
