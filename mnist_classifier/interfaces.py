"""Shared prediction contract for digit model adapters."""
from abc import ABC, abstractmethod


class DigitClassificationInterface(ABC):
    """A model adapter returns one Python integer digit from its native input."""

    @abstractmethod
    def predict(self, model_input):
        """Predict a digit using the adapter-specific input shape."""
        raise NotImplementedError

    def train(self, *args, **kwargs):
        """Training belongs outside this inference-only interface."""
        raise NotImplementedError('Training is outside the scope of this interface')
