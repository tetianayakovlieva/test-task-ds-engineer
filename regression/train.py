"""Train, evaluate, and persist the regression pipeline from the terminal."""
import argparse
import json
from pathlib import Path
import platform
import joblib
import pandas as pd
import sklearn
from modeling import FEATURES, SEED, build_pipeline, evaluate_models, validate_frame


def train(input_path, output_dir, seed=SEED):
    frame = validate_frame(pd.read_csv(input_path), training=True)
    metrics = evaluate_models(frame, seed)
    model = build_pipeline().fit(frame[FEATURES], frame['target'])
    metrics.update({
        'refit_rows': len(frame), 'feature_columns': FEATURES,
        'coefficients': model.named_steps['regressor'].coef_.tolist(),
        'intercept': float(model.named_steps['regressor'].intercept_),
        'python_version': platform.python_version(), 'sklearn_version': sklearn.__version__,
    })
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / 'model.joblib')
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent.parent / 'train.csv')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'artifacts')
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    try:
        metrics = train(args.input, args.output_dir, args.seed)
    except (ValueError, OSError) as error:
        parser.exit(2, f'Error: {error}\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
