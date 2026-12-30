"""Regression contracts, serialization, and CLI integration tests."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from modeling import FEATURES, build_pipeline, validate_frame
from predict import predict

ROOT = Path(__file__).resolve().parent


class RegressionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.X = pd.DataFrame(rng.normal(size=(120, 53)), columns=FEATURES)
        self.y = self.X['6'] ** 2 + self.X['7']

    def test_learns_relationship_and_reordered_columns(self):
        model = build_pipeline().fit(self.X.iloc[:90], self.y.iloc[:90])
        X = self.X.iloc[90:]
        np.testing.assert_allclose(model.predict(X), self.y.iloc[90:], atol=1e-12)
        np.testing.assert_array_equal(model.predict(X), model.predict(X[FEATURES[::-1]]))

    def test_invalid_schema_and_values(self):
        variants = [self.X.drop(columns='0'), self.X.assign(extra=1), self.X.iloc[:0],
                    self.X.rename(columns={'1': '0'}), self.X.assign(target=1)]
        for value in [np.nan, np.inf, -np.inf, 'invalid']:
            variants.append(self.X.assign(**{'7': value}))
        variants.append(self.X.assign(**{'6': 1e300}))
        for frame in variants:
            with self.subTest(columns=list(frame.columns), shape=frame.shape):
                with self.assertRaises(ValueError):
                    validate_frame(frame)

    def test_serialization_predictions_order_and_protection(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = build_pipeline().fit(self.X, self.y)
            model_path = folder / 'model.joblib'
            joblib.dump(model, model_path)
            np.testing.assert_array_equal(model.predict(self.X), joblib.load(model_path).predict(self.X))
            shuffled = self.X.iloc[::-1]
            source, output = folder / 'input.csv', folder / 'predictions.csv'
            shuffled.to_csv(source, index=False)
            self.assertEqual(predict(source, model_path, output), len(shuffled))
            result = pd.read_csv(output)
            self.assertEqual(list(result.columns), ['target'])
            np.testing.assert_allclose(result.target, self.y.iloc[::-1], atol=1e-12)
            with self.assertRaises(ValueError):
                predict(source, model_path, source)

    def test_cli_training_prediction_and_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            train_path, test_path = folder / 'train.csv', folder / 'test.csv'
            self.X.assign(target=self.y).to_csv(train_path, index=False)
            self.X.to_csv(test_path, index=False)
            result = subprocess.run([sys.executable, str(ROOT / 'train.py'), '--input', str(train_path),
                                     '--output-dir', str(folder / 'artifacts')], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((folder / 'artifacts/metrics.json').is_file())
            command = [sys.executable, str(ROOT / 'predict.py'), '--input', str(test_path),
                       '--model', str(folder / 'artifacts/model.joblib'), '--output', str(folder / 'out.csv')]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            np.testing.assert_allclose(pd.read_csv(folder / 'out.csv').target, self.y, atol=1e-12)
            self.X.drop(columns='6').to_csv(test_path, index=False)
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('Schema mismatch', result.stderr)


if __name__ == '__main__':
    unittest.main()
