"""Inference adapters. PyTorch and scikit-learn are imported only when needed."""
import numpy as np
from .interfaces import DigitClassificationInterface


def validate_normalized_array(value, shape):
    """Check an adapter's native input without changing caller-owned data."""
    if not isinstance(value, np.ndarray):
        raise TypeError('Input must be a NumPy array')
    if value.shape != shape:
        raise ValueError(f'Expected shape {shape}, got {value.shape}')
    if value.dtype.kind not in 'fiu':
        raise TypeError('Input must contain real numeric pixels')
    if not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1):
        raise ValueError('Adapter input must contain finite pixels in [0, 1]')
    return value


def validate_digit(value):
    """Accept integer scalars only; reject booleans, floats and invalid labels."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError('Model must return an integer digit')
    value = int(value)
    if not 0 <= value <= 9:
        raise ValueError('Model digit must be between 0 and 9')
    return value


class RandomDigitClassifier(DigitClassificationInterface):
    """Consume a normalized 10x10 crop and draw a digit uniformly at random."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def predict(self, model_input):
        validate_normalized_array(model_input, (10, 10))
        return int(self.rng.integers(0, 10))


class RandomForestDigitClassifier(DigitClassificationInterface):
    """Adapt a fitted sklearn RandomForestClassifier to one flattened image."""

    def __init__(self, model=None):
        from sklearn.ensemble import RandomForestClassifier
        if model is not None and not isinstance(model, RandomForestClassifier):
            raise TypeError('RF model must be a RandomForestClassifier')
        self.model = model

    def predict(self, model_input):
        from sklearn.exceptions import NotFittedError
        from sklearn.utils.validation import check_is_fitted
        values = validate_normalized_array(model_input, (784,))
        if self.model is None:
            raise ValueError('RF prediction requires a fitted RandomForestClassifier; supply model=...')
        try:
            check_is_fitted(self.model)
        except NotFittedError:
            raise ValueError('RF model is not fitted; fit it externally before injection') from None
        if self.model.n_features_in_ != 784:
            raise ValueError('RF model must be fitted on 784 normalized pixel features')
        # A private copy also protects direct callers against backend mutation.
        output = np.asarray(self.model.predict(values.reshape(1, 784).copy()))
        if output.shape != (1,):
            raise ValueError('RF model must return exactly one label')
        return validate_digit(output[0])


class CNNClassifier(DigitClassificationInterface):
    """Adapt a PyTorch module to a normalized HWC image; default CNN is untrained.

    Injected modules must accept float32 NCHW batches and return (batch, 10)
    finite scores. Inference uses the module's existing device; parameters and
    buffers must share a device. Training/evaluation flags are restored afterward.
    """

    def __init__(self, model=None):
        import torch
        from torch import nn
        if model is None:
            model = nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(),
                nn.MaxPool2d(2), nn.Flatten(), nn.Linear(8 * 14 * 14, 10),
            )
        if not isinstance(model, nn.Module):
            raise TypeError('CNN model must be a torch.nn.Module')
        self.model = model

    def predict(self, model_input):
        import torch
        values = validate_normalized_array(model_input, (28, 28, 1))
        state = list(self.model.parameters()) + list(self.model.buffers())
        devices = {item.device for item in state}
        if len(devices) > 1:
            raise ValueError('CNN parameters and buffers must share one device')
        device = next(iter(devices), torch.device('cpu'))
        tensor = torch.tensor(values.transpose(2, 0, 1).copy(), dtype=torch.float32,
                              device=device).unsqueeze(0)
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            with torch.inference_mode():
                scores = self.model(tensor)
                if not isinstance(scores, torch.Tensor) or scores.shape != (1, 10):
                    raise ValueError('CNN must return a tensor of shape (1, 10)')
                if not scores.is_floating_point() or not torch.isfinite(scores).all().item():
                    raise ValueError('CNN scores must be finite floating-point values')
                return int(scores.argmax(dim=1).item())
        finally:
            for module, training in modes:
                module.training = training
