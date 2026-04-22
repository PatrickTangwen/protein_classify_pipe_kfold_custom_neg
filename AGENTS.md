# AGENTS.md

## Intent

This repository is for protein family/subfamily classification with reproducible benchmarking. Work from the actual project structure and data flow, not from generic ML assumptions. If the requested change does not clearly map to a concrete scientific or engineering goal, stop and clarify the underlying objective before editing code.

## Non-negotiable rules

1. Use first-principles thinking. Do not assume the user already specified the right implementation or even the right problem framing.
2. Whenever Python or project tooling needs an environment, use `pytorch_env`.
3. If a required package is missing from `pytorch_env`, ask for permission before installing it.
4. Keep function argument type annotations minimal. Do not introduce complex signatures.
5. Avoid degradation handling, fallback logic, heuristics, local stabilizations, or post-processing bandages that are not faithful general algorithms.

## Environment

Activate Conda like this before running Python:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate pytorch_env
```

Do not silently switch to another environment.

## Repository map

- `benchmark_scripts/`: main maintained benchmark pipeline. Prefer this path for training, evaluation, plots, and config.
- `scripts/`: older neural-network-specific workflow and supporting notebooks/scripts.
- `data_source/`: source CSV/TSV inputs. Treat as source-of-truth data, not scratch space.
- `benchmark_results/` and `neural_network/model_results_*`: generated outputs. Do not hand-edit results unless the task is explicitly about result files.
- `context_doc/`: project notes, expectations, and documentation that may explain intended behavior.
- `run_automl.py`: currently points to `refactored_scripts/`, which is not present in this repo. Do not assume it is the correct entrypoint without fixing it first.

## Preferred entrypoints

Use the maintained benchmark runner unless there is a specific reason to touch the legacy scripts:

```bash
python benchmark_scripts/run_benchmark.py --level subfamily --model all
python benchmark_scripts/run_benchmark.py --level family --model all
python benchmark_scripts/run_benchmark.py --level subfamily --model random_forest
```

Useful follow-up commands:

```bash
python benchmark_scripts/generate_benchmark_plot.py --level subfamily
python benchmark_scripts/generate_benchmark_plot.py --level family
python benchmark_scripts/generate_roc_plot.py --level subfamily
```

## Data and modeling conventions

- The main data file is `data_source/data_new.csv`.
- The superfamily mapping file is `data_source/fam2supefamily.csv`.
- The canonical separator column name is `separator`. Keep code, docs, and data files aligned to this exact name.
- `family` tasks derive family labels from `Subfamily` by taking the first three dot-separated components.
- Negative controls are part of the evaluation design, not optional post-processing. Preserve that evaluation logic unless the user explicitly wants the metric definition changed.
- Prefer changes that keep train/eval semantics reproducible and comparable across models.

## Editing guidance

- Prefer modifying files under `benchmark_scripts/` when the task affects the main pipeline.
- Preserve existing file and output naming conventions unless the user asks to change them.
- Do not add ad hoc caching, threshold hacks, silent retries, or "best effort" repair code to make runs pass.
- Keep fixes structural and algorithmic. If there is a mismatch between docs and code, update whichever side is wrong instead of papering over it.
- When touching interfaces used across scripts, inspect all call sites first.

## Validation guidance

- Run the smallest faithful check that covers the change.
- For pipeline edits, prefer targeted commands such as a single model on one level before suggesting a full benchmark run.
- If validation requires a missing package or a long expensive run, explain that constraint clearly.

## Communication

- Be explicit about assumptions, especially when the science or evaluation contract is ambiguous.
- Flag stale or conflicting project docs when they disagree with executable code.
- Keep recommendations concrete and repo-specific.
