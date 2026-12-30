# test-task-ds-engineer

Three Python projects implementing a Data Science Engineer test assignment.
Each project has its own source code, tests, and detailed README.

| Project | Purpose | Documentation |
| --- | --- | --- |
| Task 1: Islands | Count four-directionally connected islands using iterative DFS | [Islands README](islands/README.md) |
| Task 2: Regression | Explore tabular data, train a regression pipeline, and predict hidden targets | [Regression README](regression/README.md) |
| Task 3: MNIST interface | Present one prediction interface for CNN, random forest, and random adapters | [MNIST README](mnist_classifier/README.md) |

## Repository layout and supplied inputs

```text
test-task-ds-engineer/
├── README.md
├── DS Engineer_Test Task.docx
├── train.csv
├── hidden_test.csv
├── islands/
├── regression/
│   ├── eda.ipynb
│   ├── artifacts/
│   └── predictions.csv
└── mnist_classifier/
```

The [original task document](DS%20Engineer_Test%20Task.docx) and both datasets
are included. [train.csv](train.csv) contains 90,000 rows, 53 numeric features,
and a target. [hidden_test.csv](hidden_test.csv) contains 10,000 rows with the
same features and no target. Keep them at the repository root so the regression
scripts and notebook can find them without configuration.

## Shared environment

After cloning, open a terminal in the `test-task-ds-engineer` folder. All shell
commands below run from that repository root. Use Python 3.14; the ML projects
were verified with Python 3.14.6 on macOS ARM64.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r regression/requirements.txt -r mnist_classifier/requirements.txt
```

On Windows PowerShell, create the environment with `py -3.14 -m venv .venv`
and activate it with `.venv\Scripts\Activate.ps1`. Dependency availability can
vary by platform. No GPU is required. Task 1 needs only the Python standard
library and can run independently without installing either requirements file.

Virtual environments are local and should not be committed. Recreate an
environment after moving or renaming its parent folder: activation scripts and
installed launchers can retain absolute paths to the previous location.
The README commands use a fresh root-level `.venv`; they do not depend on an
existing environment inside a project folder.

## Run the projects

### Task 1: Islands

```sh
python islands/islands.py <<'EOF'
3 3
0 1 0
0 0 0
0 1 1
EOF
```

Expected output: `2`. On shells without heredoc support, save the example to
`input.txt` and supply it through standard input as described in the project README.

### Task 2: Regression

```sh
python regression/train.py
python regression/predict.py
python regression/run_notebook.py
```

Training writes the fitted pipeline and evaluation metrics under
`regression/artifacts/`. Prediction writes
[regression/predictions.csv](regression/predictions.csv), preserving the original
10,000 hidden-test rows in a single `target` column without an index. The
[executed EDA notebook](regression/eda.ipynb), fitted model, metrics, and predictions
are included; rerunning these commands overwrites the corresponding outputs.
The notebook runner starts a local Jupyter kernel.

Recorded validation RMSE is approximately **1.26 × 10⁻¹³** using feature 6 squared
and feature 7. The relationship was discovered using all labeled data before
splitting, so this is not an untouched evaluation after feature discovery.
Hidden-test RMSE is unknown because target labels were not supplied.

### Task 3: MNIST classifier interface

```sh
python -m mnist_classifier.demo --algorithm rand
python -m mnist_classifier.demo --algorithm cnn
python -m mnist_classifier.demo --algorithm rf
```

These are interface demonstrations, not accuracy benchmarks. The default CNN is
untrained. The RF demo fits a tiny synthetic forest externally; normal RF usage
requires injection of a fitted model. Training methods on the public interface
raise `NotImplementedError`, as requested by the assignment.

## Run all tests

With the shared environment activated, run each suite from the repository root:

```sh
python -m unittest discover -s islands -p 'test_*.py' -v
python -m unittest discover -s regression -p 'test_*.py' -v
python -m unittest mnist_classifier.test_classifier -v
```

The latest review passed 27 test methods: 8 islands, 4 regression, and 15 MNIST.
In the verified Codex environment, PyTorch's native runtime required execution
outside the sandbox; see the MNIST README for details.

## Repository contents

Include the source code, tests, project READMEs, dependency files, supplied task
and data, executed notebook, regression artifacts, and predictions. Exclude local
virtual environments, Python/notebook caches, `.DS_Store`, and temporary files.
