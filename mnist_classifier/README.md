# Task 3: MNIST classifier interface

Task 3 provides one inference API over a CNN, random forest, and random classifier.
It demonstrates extensible object-oriented design, preprocessing, and consistent
outputs. It does not download MNIST or train an accurate digit recognition model.

## Setup

Run commands from the `test-task-ds-engineer` repository root (the parent of
this directory). See the [repository overview](../README.md) for shared setup.
The implementation was verified with Python 3.14.6 on macOS ARM64 using the
pinned direct dependencies in `requirements.txt`. No GPU is required.

For this project alone:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r mnist_classifier/requirements.txt
```

If you already completed shared setup, reuse that environment and skip creation.
On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
Dependency wheel availability may differ on other Python versions or platforms.

## Common API

```python
import numpy as np
from mnist_classifier import DigitClassifier

image = np.zeros((28, 28, 1), dtype=np.uint8)
classifier = DigitClassifier(algorithm='rand', seed=42)
digit = classifier.predict(image)
assert type(digit) is int and 0 <= digit <= 9
```

The input must be a NumPy array of shape `(28, 28, 1)` with either:

- `uint8` pixels in `[0, 255]`, normalized by dividing by 255; or
- floating-point pixels already in `[0, 1]`.

Both forms become a private float32 copy. Other integer types, booleans, complex
values, missing/infinite values, out-of-range floating pixels, and wrong shapes
are rejected with `TypeError` or `ValueError`. A float image on the 0–255 scale
must be normalized by the caller. No resize, threshold, centering, or mean/std
standardization is applied. The caller's array is not modified.

Every prediction returns a native Python `int` from 0 to 9. Invalid algorithm
names and malformed model outputs fail clearly. `train(...)` on the wrapper or
any adapter raises `NotImplementedError`; training is deliberately external.

## Architecture and input adaptation

`DigitClassificationInterface` is an abstract base class with an abstract
`predict(model_input)` method and an unsupported `train(...)` method. Three
concrete adapters implement it. `DigitClassifier` also implements the interface,
validates the public image, selects the native representation using a factory
mapping, delegates prediction, and verifies the returned digit.

| Adapter | Native adapter input | Library input |
| --- | --- | --- |
| `CNNClassifier` | Normalized NumPy `(28, 28, 1)` | PyTorch float32 `(1, 1, 28, 28)` |
| `RandomForestDigitClassifier` | Normalized NumPy `(784,)`, row-major order | scikit-learn `(1, 784)` |
| `RandomDigitClassifier` | Normalized NumPy `(10, 10)` | No external model |

The center crop is exactly `image[9:19, 9:19, 0]`: rows and columns 9 through 18.
The random adapter validates this crop but intentionally ignores its content.
Direct adapter callers must supply normalized arrays in the native shape; raw
uint8 normalization belongs to the public wrapper.

To add an algorithm, implement the abstract interface and add a factory/input
preparation entry to `_ALGORITHMS` in `classifier.py`. The public prediction
method does not need another algorithm-specific branch. Add contract tests for
the new adapter. PyTorch and scikit-learn imports are lazy: importing the package
and using `rand` requires only NumPy.

## CNN

```python
classifier = DigitClassifier('cnn')
digit = classifier.predict(image)
```

The default architecture is Conv2d(1→8, 3×3, padding 1), ReLU, 2×2 max pooling,
flatten, and a linear layer producing ten scores. **Weights are randomly
initialized, so these predictions have no demonstrated MNIST accuracy.**

Inject an externally prepared `torch.nn.Module` with
`DigitClassifier('cnn', model=trained_module)`. It must accept normalized float32
NCHW batches and return a finite floating tensor of shape `(1, 10)`. Output
columns correspond to digits 0 through 9; argmax chooses the digit (first index
wins ties). Logits or probabilities are both acceptable; softmax is unnecessary.

Inference runs on the module's existing device with `eval()` and
`torch.inference_mode()`. Parameters and buffers must share one device. Float32
input must be compatible with the injected model. Original training/evaluation
flags, including mixed submodule flags, are restored even if validation fails.
Concurrent use of the same model for training and prediction is not supported.

The wrapper's `seed` argument is for `rand` only. To reproduce default CNN
initialization, call `torch.manual_seed(...)` before construction.

## Random forest

```python
# fitted_forest is a sklearn RandomForestClassifier prepared by the caller.
classifier = DigitClassifier('rf', model=fitted_forest)
digit = classifier.predict(image)
```

The forest must already be fitted on 784 flattened, normalized pixel features
with integer digit labels. Constructing `DigitClassifier('rf')` is allowed, but
prediction explains that a fitted model is required. Unfitted forests and models
trained with the wrong feature count also produce clear errors. No hidden fit
occurs inside the adapter. String, floating-point, multioutput, or out-of-range
predicted labels are rejected rather than coerced silently.

## Random model

`DigitClassifier('rand', seed=42)` owns a local NumPy random generator and draws
uniform integers from 0 through 9. Two instances with the same seed produce the
same sequence for the verified NumPy version. Repeated calls advance the sequence.
Injected models are not supported for this algorithm.

## Demos

```sh
python -m mnist_classifier.demo --algorithm rand
python -m mnist_classifier.demo --algorithm cnn
python -m mnist_classifier.demo --algorithm rf
```

Each demo uses a synthetic image and prints the prediction and its Python type.
The random demo samples a digit. The CNN demo initializes untrained weights with
a fixed seed. The RF demo externally fits a tiny forest on synthetic data solely
to exercise inference. **None of these demos measures digit-recognition accuracy.**
They do not fetch any data or save trained model files. Use module invocation
(`python -m ...`) so package-relative imports resolve correctly.

## Tests

```sh
python -m unittest mnist_classifier.test_classifier -v
```

The suite covers the abstract interface, unsupported training, exact center crop
and flattening, pixel normalization, image immutability, invalid inputs and
algorithms, repeatable random sequences, lazy imports, invalid backend outputs,
CNN tensor layout and argmax, inference mode and state restoration, the real
default CNN, and a real forest fitted externally on tiny synthetic data.

All three framework dependencies are required to run the full suite. These are
behavioral and integration tests, not accuracy benchmarks.

Verification: all 15 test methods and all three demos passed in the prepared
environment, and `pip check` reported no broken requirements. On this machine,
PyTorch's native runtime aborted with an Xbyak initialization error inside the
Codex sandbox; the CNN demo and full suite passed when run outside that sandbox.

## Files

- `interfaces.py`: abstract model contract.
- `models.py`: three model adapters and native input/output validation.
- `classifier.py`: common input preprocessing and algorithm selection.
- `__init__.py`: public package exports.
- `demo.py`: runnable demonstrations for all algorithms.
- `test_classifier.py`: tests.
- `requirements.txt`: pinned direct dependencies.

This project is one of three in [test-task-ds-engineer](../README.md).
The original assignment is included at the repository root.
