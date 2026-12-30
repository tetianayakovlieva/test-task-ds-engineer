"""Uniform MNIST inference adapters (no training or dataset download)."""
from .classifier import DigitClassifier
from .interfaces import DigitClassificationInterface
from .models import CNNClassifier, RandomDigitClassifier, RandomForestDigitClassifier

__all__ = ['DigitClassifier', 'DigitClassificationInterface', 'CNNClassifier',
           'RandomDigitClassifier', 'RandomForestDigitClassifier']
