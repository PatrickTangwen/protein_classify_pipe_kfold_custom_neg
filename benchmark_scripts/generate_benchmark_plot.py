import argparse
import os
import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config
from models import MODELS, MODEL_DISPLAY_NAMES

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

def _resolve_plot_inputs(level, evaluation_mode):
    if evaluation_mode == 'cross_validation':
        return (
            os.path.join(config.CROSS_VALIDATION_RESULTS_DIR, level),
            'cross_validation_summary.json',
            os.path.join(config.CROSS_VALIDATION_RESULTS_DIR, 'benchmark_plots'),
        )
    return (
        os.path.join(config.RESULTS_DIR, level),
        'summary_metrics.json',
        os.path.join(config.RESULTS_DIR, 'benchmark_plots'),
    )


def _extract_accuracy(metrics, evaluation_mode):
    if evaluation_mode == 'cross_validation':
        accuracy = metrics.get('accuracy')
        if accuracy is None:
            return None
        return accuracy * 100 if accuracy <= 1 else accuracy
    return metrics.get('one_vs_all_accuracy', metrics.get('overall_accuracy_original_set'))


def generate_benchmark_plots(level, output_dir=None, evaluation_mode='single_split'):
    """
    Generates a vertical bar chart comparing the performance of all trained models.

    Args:
        level (str): The classification level ('family' or 'subfamily').
        output_dir (str): Custom output directory (optional).
        evaluation_mode (str): Which benchmark output tree to visualize.
    
    Returns:
        str: Path to the saved plot file, or None if failed.
    """
    results_level_dir, summary_filename, default_output_dir = _resolve_plot_inputs(
        level,
        evaluation_mode,
    )
    
    performance_data = []

    if not os.path.exists(results_level_dir):
        print(f"Error: Results directory for level '{level}' not found at '{results_level_dir}'.")
        print("Please run the `run_benchmark.py` script first.")
        return None

    # Scan for model result directories
    for model_name in MODELS:
        model_dir = os.path.join(results_level_dir, model_name)
        summary_file = os.path.join(model_dir, summary_filename)
        
        if os.path.isfile(summary_file):
            try:
                with open(summary_file, 'r') as f:
                    metrics = json.load(f)
                    accuracy = _extract_accuracy(metrics, evaluation_mode)
                    if accuracy is not None:
                        performance_data.append({
                            'Model': MODEL_DISPLAY_NAMES.get(
                                model_name,
                                model_name.replace('_', ' ').title(),
                            ),
                            'Accuracy': accuracy
                        })
                        print(f"  - Found {model_name}: {accuracy:.2f}% accuracy")
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Could not read or parse {summary_file}. Error: {e}")

    if not performance_data:
        print("Error: No valid model performance data found. Cannot generate plot.")
        print(
            f"Please ensure `{summary_filename}` files exist in subdirectories of: "
            f"{results_level_dir}"
        )
        return None

    # Create DataFrame and sort by accuracy for consistent plotting order
    perf_df = pd.DataFrame(performance_data).sort_values('Accuracy', ascending=False)
    
    # --- Visualization ---
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(8, 7))
    
    barplot = sns.barplot(
        x='Model',
        y='Accuracy',
        hue='Model',
        data=perf_df,
        palette='viridis',
        width=0.6,
        legend=False,
    )
    
    title_suffix = (
        'Cross-Validation'
        if evaluation_mode == 'cross_validation'
        else 'Classification'
    )
    plt.xlabel('Model', fontsize=12, fontweight='bold')
    plt.ylabel('One-vs-All Accuracy (incl. Negative Controls, %)', fontsize=12, fontweight='bold')
    plt.ylim(0, 100)
    plt.xticks(rotation=15, ha='center')

    # Add accuracy labels to the top of the bars
    for p in barplot.patches:
        barplot.annotate(f'{p.get_height():.2f}%', 
                           (p.get_x() + p.get_width() / 2., p.get_height()), 
                           ha='center', va='center', 
                           xytext=(0, 9), 
                           textcoords='offset points',
                           fontweight='bold',
                           fontsize=11)
    
    plt.tight_layout()

    # --- Save the plot ---
    if output_dir is None:
        benchmark_dir = default_output_dir
    else:
        benchmark_dir = output_dir
    
    os.makedirs(benchmark_dir, exist_ok=True)
    plot_name = (
        f'model_performance_benchmark_{level}_level_'
        f'{title_suffix.lower().replace("-", "_")}.pdf'
    )
    plot_path = os.path.join(benchmark_dir, plot_name)
    
    plt.savefig(plot_path, bbox_inches='tight')
    print(f"\nBenchmark plot saved to: {plot_path}")
    
    plt.close()
    
    return plot_path

def main():
    parser = argparse.ArgumentParser(
        description="Generate vertical benchmark plots for AutoML results.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--level', 
        type=str, 
        required=True, 
        choices=['subfamily', 'family'],
        help="The classification level to plot."
    )
    parser.add_argument(
        '--output', 
        type=str, 
        default=None,
        help="Custom output directory for the plot (optional)."
    )
    parser.add_argument(
        '--evaluation-mode',
        type=str,
        default='single_split',
        choices=['single_split', 'cross_validation'],
        help="Which benchmark result tree to plot.",
    )

    args = parser.parse_args()
    
    print("="*60)
    print(f"Generating Benchmark Plot for {args.level.capitalize()}-Level")
    print("="*60)
    
    plot_path = generate_benchmark_plots(
        level=args.level,
        output_dir=args.output,
        evaluation_mode=args.evaluation_mode,
    )
    
    if plot_path:
        print("\n" + "="*60)
        print("Benchmark plot generation completed successfully!")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("Failed to generate benchmark plot.")
        print("="*60)


if __name__ == "__main__":
    main() 
