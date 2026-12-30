"""Unit contracts and real PyTorch/scikit-learn integration tests."""
import subprocess
import sys
import unittest
from unittest.mock import patch
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from mnist_classifier import (DigitClassifier, DigitClassificationInterface,
                              CNNClassifier, RandomDigitClassifier, RandomForestDigitClassifier)
from mnist_classifier.classifier import normalize_image


class RecordingCNN(torch.nn.Module):
    def forward(self, value):
        self.seen = value.clone()
        self.was_training = self.training
        self.inference = torch.is_inference_mode_enabled()
        scores = torch.zeros((1, 10), device=value.device)
        scores[0, 7] = 5
        return scores


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(784, dtype=np.uint16).reshape(28, 28, 1).astype(np.uint8)

    def test_interface_is_abstract_and_training_is_unimplemented(self):
        with self.assertRaises(TypeError):
            DigitClassificationInterface()
        adapters = [DigitClassifier('rand'), RandomDigitClassifier(),
                    RandomForestDigitClassifier(), CNNClassifier()]
        for adapter in adapters:
            with self.subTest(adapter=type(adapter).__name__):
                self.assertIsInstance(adapter, DigitClassificationInterface)
                with self.assertRaises(NotImplementedError):
                    adapter.train(self.image, 3)

    def test_normalization_copies_and_preserves_image(self):
        original = self.image.copy()
        normalized = normalize_image(self.image)
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_allclose(normalized, original.astype(np.float32) / 255)
        normalized[:] = 0
        np.testing.assert_array_equal(self.image, original)
        floating = original.astype(np.float64) / 255
        np.testing.assert_allclose(normalize_image(floating), floating, atol=1e-7)
        self.assertFalse(np.shares_memory(normalize_image(floating), floating))

    def test_invalid_images(self):
        variants = [self.image.tolist(), np.zeros((28, 28)), np.zeros((1, 28, 28, 1)),
                    np.zeros((28, 28, 3)), self.image.astype(int), self.image.astype(bool),
                    self.image.astype(complex), self.image.astype(str)]
        for value in [np.nan, np.inf, -np.inf, -0.1, 1.1]:
            variants.append(np.full((28, 28, 1), value))
        for image in variants:
            with self.subTest(dtype=getattr(image, 'dtype', None)):
                with self.assertRaises((ValueError, TypeError)):
                    DigitClassifier('rand').predict(image)

    def test_invalid_constructor(self):
        for algorithm in ['', 'CNN', 'unknown', None, []]:
            with self.subTest(algorithm=algorithm), self.assertRaises(ValueError):
                DigitClassifier(algorithm)
        with self.assertRaises(ValueError):
            DigitClassifier('rand', model=object())
        with self.assertRaises(ValueError):
            DigitClassifier('cnn', seed=3)
        with self.assertRaises(TypeError):
            DigitClassifier('cnn', model=object())
        with self.assertRaises(TypeError):
            DigitClassifier('rf', model=object())

    def test_exact_crop_and_flatten(self):
        expected = self.image.astype(np.float32) / 255
        for algorithm, native in [('rand', expected[9:19, 9:19, 0]), ('rf', expected.reshape(784))]:
            classifier = DigitClassifier(algorithm)
            with patch.object(classifier.adapter, 'predict', return_value=4) as predict:
                self.assertEqual(classifier.predict(self.image), 4)
                np.testing.assert_array_equal(predict.call_args.args[0], native)

    def test_seeded_random_sequence(self):
        first, second = DigitClassifier('rand', seed=42), DigitClassifier('rand', seed=42)
        sequence = [first.predict(self.image) for _ in range(30)]
        self.assertEqual(sequence, [second.predict(self.image) for _ in range(30)])
        self.assertTrue(all(type(value) is int and 0 <= value <= 9 for value in sequence))

    def test_wrapper_rejects_invalid_backend_labels(self):
        classifier = DigitClassifier('rand')
        for value in [-1, 10, 2.5, '3', True, np.array([3])]:
            with self.subTest(value=value), patch.object(classifier.adapter, 'predict', return_value=value):
                with self.assertRaises(ValueError):
                    classifier.predict(self.image)

    def test_adapters_enforce_native_input(self):
        for adapter in [RandomDigitClassifier(), RandomForestDigitClassifier(), CNNClassifier()]:
            with self.subTest(adapter=type(adapter).__name__), self.assertRaises(ValueError):
                adapter.predict(np.zeros((2, 2)))

    def test_import_and_random_prediction_do_not_load_frameworks(self):
        code = ('import sys, numpy as np; from mnist_classifier import DigitClassifier; '
                "DigitClassifier('rand').predict(np.zeros((28,28,1))); "
                "assert 'torch' not in sys.modules; assert 'sklearn' not in sys.modules")
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class CNNTests(unittest.TestCase):
    def test_tensor_layout_argmax_inference_and_state_restoration(self):
        model = RecordingCNN()
        image = np.arange(784, dtype=np.float32).reshape(28, 28, 1) / 783
        original = image.copy()
        output = DigitClassifier('cnn', model=model).predict(image)
        self.assertIs(type(output), int)
        self.assertEqual(output, 7)
        self.assertEqual(tuple(model.seen.shape), (1, 1, 28, 28))
        self.assertEqual(model.seen.dtype, torch.float32)
        np.testing.assert_array_equal(model.seen[0, 0].numpy(), image[:, :, 0])
        np.testing.assert_array_equal(image, original)
        self.assertFalse(model.was_training)
        self.assertTrue(model.inference)
        self.assertTrue(model.training)

    def test_real_default_cnn(self):
        classifier = DigitClassifier('cnn')
        digit = classifier.predict(np.zeros((28, 28, 1), dtype=np.uint8))
        self.assertIs(type(digit), int)
        self.assertIn(digit, range(10))

    def test_bad_outputs_restore_modes(self):
        for output in [torch.zeros(10), torch.full((1, 10), float('nan')),
                       torch.full((1, 10), float('inf')), torch.zeros((1, 10), dtype=torch.int64), [0] * 10]:
            model = torch.nn.Sequential(torch.nn.Dropout())
            model[0].eval()  # Preserve mixed training flags as well.
            with patch.object(model, 'forward', return_value=output):
                with self.assertRaises(ValueError):
                    DigitClassifier('cnn', model=model).predict(np.zeros((28, 28, 1)))
            self.assertTrue(model.training)
            self.assertFalse(model[0].training)


class ForestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X = np.vstack([np.zeros((4, 784)), np.ones((4, 784))])
        cls.y = np.array([0] * 4 + [9] * 4)
        cls.model = RandomForestClassifier(n_estimators=5, random_state=42).fit(cls.X, cls.y)

    def test_real_fitted_forest(self):
        classifier = DigitClassifier('rf', model=self.model)
        for pixel, label in [(0, 0), (255, 9)]:
            image = np.full((28, 28, 1), pixel, dtype=np.uint8)
            result = classifier.predict(image)
            self.assertIs(type(result), int)
            self.assertEqual(result, label)
            self.assertTrue((image == pixel).all())

    def test_missing_unfitted_and_wrong_feature_count(self):
        wrong = RandomForestClassifier(n_estimators=1).fit([[0, 1], [1, 0]], [0, 1])
        for model in [None, RandomForestClassifier(), wrong]:
            with self.subTest(model=model), self.assertRaises(ValueError):
                DigitClassifier('rf', model=model).predict(np.zeros((28, 28, 1)))

    def test_library_batch_shape_and_bad_output(self):
        classifier = DigitClassifier('rf', model=self.model)
        for output in [np.array([10]), np.array([-1]), np.array(['0']), np.array([1.0]), np.array([[1]]), np.array([0, 1])]:
            with self.subTest(output=output), patch.object(self.model, 'predict', return_value=output) as predict:
                with self.assertRaises(ValueError):
                    classifier.predict(np.zeros((28, 28, 1)))
                self.assertEqual(predict.call_args.args[0].shape, (1, 784))


if __name__ == '__main__':
    unittest.main()
