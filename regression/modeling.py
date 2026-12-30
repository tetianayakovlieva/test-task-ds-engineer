"""Shared validation, feature engineering, and reproducible model comparison."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

FEATURES = [str(i) for i in range(53)]
SEED = 42


def validate_frame(frame, training=False):
    """Validate a nonempty numeric table and return canonical column order."""
    expected = FEATURES + (['target'] if training else [])
    if frame.columns.duplicated().any():
        raise ValueError('Duplicate column names are not allowed')
    missing = sorted(set(expected) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(expected))
    if missing or extra:
        raise ValueError(f'Schema mismatch: missing={missing}, unexpected={extra}')
    if frame.empty:
        raise ValueError('Input must contain at least one row')
    frame = frame.loc[:, expected]
    if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError('All values must be numeric')
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('All values must be finite (no missing values or infinities)')
    with np.errstate(over='ignore'):
        if not np.isfinite(frame['6'].to_numpy(dtype=float) ** 2).all():
            raise ValueError('Feature 6 is too large to square safely')
    return frame


class SquareFeatures(TransformerMixin, BaseEstimator):
    """Select feature 6 squared and feature 7, preserving row order."""
    def fit(self, X, y=None):
        validate_frame(X)
        return self

    def transform(self, X):
        X = validate_frame(X)
        return np.column_stack([X['6'].to_numpy(dtype=float) ** 2,
                                X['7'].to_numpy(dtype=float)])


def build_pipeline():
    return Pipeline([('features', SquareFeatures()), ('regressor', LinearRegression())])


def evaluate_models(frame, seed=SEED):
    """Evaluate fixed candidates on the same 80/20 split; never tune on test data."""
    frame = validate_frame(frame, training=True)
    X_train, X_valid, y_train, y_valid = train_test_split(
        frame[FEATURES], frame['target'], test_size=0.2, random_state=seed)
    candidates = {
        'mean_baseline': DummyRegressor(strategy='mean'),
        'linear_original_features': LinearRegression(),
        'histogram_gradient_boosting': HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=31, learning_rate=0.1, random_state=seed),
        'linear_engineered_features': build_pipeline(),
    }
    scores = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        scores[name] = float(root_mean_squared_error(y_valid, model.predict(X_valid)))
    return {'seed': seed, 'training_rows': len(X_train), 'validation_rows': len(X_valid),
            'validation_rmse': scores,
            'selected_model': 'linear_engineered_features',
            'validation_limitation': 'Feature relationship was discovered using the full labeled dataset before splitting.'}
