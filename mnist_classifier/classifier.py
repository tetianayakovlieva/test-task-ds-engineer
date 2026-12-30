"""Uniform image validation, preprocessing, and model selection."""
import numpy as np
from .interfaces import DigitClassificationInterface
from .models import CNNClassifier, RandomDigitClassifier, RandomForestDigitClassifier, validate_digit


def normalize_image(image):
    """Copy uint8 [0,255] or floating [0,1] HWC pixels into float32 [0,1]."""
    if not isinstance(image, np.ndarray):
        raise TypeError('Image must be a NumPy array')
    if image.shape != (28, 28, 1):
        raise ValueError(f'Expected image shape (28, 28, 1), got {image.shape}')
    if image.dtype != np.uint8 and image.dtype.kind != 'f':
        raise TypeError('Image dtype must be uint8 or floating point')
    if not np.isfinite(image).all():
        raise ValueError('Image must contain only finite values')
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if np.any(image < 0) or np.any(image > 1):
        raise ValueError('Floating-point pixels must be in [0, 1]')
    return image.astype(np.float32, copy=True)


def _cnn(model, seed):
    return CNNClassifier(model)


def _rf(model, seed):
    return RandomForestDigitClassifier(model)


def _rand(model, seed):
    if model is not None:
        raise ValueError('rand does not accept an injected model')
    return RandomDigitClassifier(seed)


# Pair each factory with its native-input preparation. Add one entry per adapter.
_ALGORITHMS = {
    'cnn': (_cnn, lambda image: image),
    'rf': (_rf, lambda image: image.reshape(784)),
    'rand': (_rand, lambda image: image[9:19, 9:19, 0]),
}


class DigitClassifier(DigitClassificationInterface):
    """Predict one digit from a (28,28,1) image using cnn, rf, or rand.

    model injects an externally prepared backend. seed is supported only for
    rand; seed a CNN externally if reproducible weight initialization is needed.
    """

    def __init__(self, algorithm, model=None, seed=None):
        if not isinstance(algorithm, str) or algorithm not in _ALGORITHMS:
            raise ValueError('algorithm must be one of: cnn, rf, rand')
        if seed is not None and algorithm != 'rand':
            raise ValueError('seed is supported only for rand')
        factory, self._prepare = _ALGORITHMS[algorithm]
        self.adapter = factory(model, seed)
        self.algorithm = algorithm

    def predict(self, image):
        normalized = normalize_image(image)
        return validate_digit(self.adapter.predict(self._prepare(normalized)))
