# Task 2: Tabular regression

Task 2: predict a continuous target from 53 anonymized numeric features using
RMSE for evaluation. This submission includes an executed EDA notebook, standalone
training and inference scripts, tests, a fitted model, and hidden-test predictions.

## Setup

Run commands from the `test-task-ds-engineer` repository root. The included
`train.csv` and `hidden_test.csv` are at that root, beside the three project
folders. See the [repository overview](../README.md) for shared setup.
Validated with Python 3.14.6 on macOS; use Python 3.14 for the pinned environment.

For this project alone, create a root-level environment and install its dependencies:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r regression/requirements.txt
```

If you already completed shared setup, reuse that environment and skip creation.
On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
The requirements snapshot includes transitive dependencies; `appnope` is
macOS-specific and has a platform marker. No GPU is required.

## Train and predict

```sh
python regression/train.py --input train.csv --output-dir regression/artifacts --seed 42
python regression/predict.py --input hidden_test.csv --model regression/artifacts/model.joblib --output regression/predictions.csv
```

Both scripts also work without arguments: defaults resolve relative to the script,
not the current directory. Training evaluates four fixed candidates on a seeded
80/20 split and then refits the engineered linear pipeline on all labeled rows.
The selected architecture is fixed from the documented EDA, not automatically
changed by a different seed. Outputs are overwritten when these commands rerun.

Inference requires precisely the 53 columns named `0` through `52`. Training also
requires `target`. Columns are reordered by name; missing or unexpected columns,
empty inputs, nonnumeric values, missing values, and infinities are rejected.
Feature values that overflow on squaring are rejected. Inputs are never modified.

`predictions.csv` contains **10,000 rows**, one column named `target`, no index,
and preserves the original hidden-test row order. There is no supplied ID column
or specified output schema, so this convention is used explicitly. Hidden-test
RMSE cannot be measured because labels were not supplied.

Only load trusted joblib files: model deserialization can execute Python code.
Use the same dependency versions for loading and training. `modeling.py` must
remain alongside the scripts because the saved pipeline references its transformer.

## Data and approach

- Training: 90,000 rows, 53 numeric features, and `target`.
- Hidden test: 10,000 rows and the same 53 features.
- Neither file contains missing/infinite values, duplicate rows, or constants.
- There are no exact shared feature rows between the two files.
- Basic feature-mean checks show small train/test differences; this is not proof
  that the distributions or generating processes are identical.

Every training row follows `target ≈ feature["6"] ** 2 + feature["7"]` to
floating-point precision. Raw linear correlations miss the quadratic relationship.
The notebook illustrates the relationship and checks its residual over every row.
The other features are not needed to explain the observed labels.

The final scikit-learn pipeline selects feature 6 squared and feature 7, then fits
linear regression. Transformation is saved inside the model, keeping training
and inference consistent. Full-data coefficients are approximately `[1, 1]` with
an intercept of approximately zero. No hard-coded prediction formula replaces
model fitting, and no extensive hyperparameter search is performed.

## Measured validation results

Seed 42; 72,000 fitting rows and 18,000 validation rows:

| Model | Validation RMSE |
| --- | ---: |
| Mean baseline | 29.003837 |
| Linear regression, original features | 29.015413 |
| Histogram gradient boosting | 0.021808 |
| Linear regression, engineered features | 1.26064e-13 |

Gradient boosting uses 100 iterations, learning rate 0.1, and at most 31 leaves.
Its default internal early-stopping behavior is retained. All candidates use the
same outer split. Tiny numerical residuals and timings may vary by platform.

**Validation limitation:** the feature relationship was discovered using the full
labeled dataset before splitting. These scores are therefore not an untouched
assessment after feature discovery. They demonstrate model behavior and correct
fitting; hidden labels are needed for independent final evaluation. Anonymized
features and absent provenance also limit interpretation of the generating process.

## Notebook and verification

`eda.ipynb` includes saved outputs and figures. To execute it from a fresh kernel
using the active Python environment, without registering a global kernel:

```sh
python regression/run_notebook.py
python -m unittest discover -s regression -p 'test_*.py' -v
```

The notebook runner requires permission to start a local Jupyter kernel. For
interactive editing, open the notebook in a notebook-capable editor and select
the project virtual environment. The runner does not require JupyterLab.

Tests cover learned behavior on held-out synthetic data, schema and value errors,
column reordering, serialization equivalence, output row ordering and schema,
input overwrite protection, and actual training/prediction CLI execution.

## Files

- `eda.ipynb`: executed exploration, plots, and model comparison.
- `modeling.py`: shared validation, transformer, pipelines, and evaluation.
- `train.py`, `predict.py`: terminal entry points.
- `run_notebook.py`: reproducible fresh-kernel notebook execution.
- `test_regression.py`: standard-library unittest suite.
- `requirements.txt`: verified environment versions.
- `artifacts/model.joblib`: final pipeline fitted on all 90,000 labeled rows.
- `artifacts/metrics.json`: split, scores, final coefficients, and runtime versions.
- `predictions.csv`: predictions for all 10,000 hidden-test rows.

The source datasets and original assignment are included at the repository root.
The executed notebook, model, metrics, and predictions belong to this project.
See the [repository overview](../README.md) for the full layout and all test commands.
