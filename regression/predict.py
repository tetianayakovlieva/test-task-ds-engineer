"""Generate ordered target predictions using a trusted saved pipeline."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from modeling import validate_frame


def predict(input_path, model_path, output_path):
    input_path, model_path, output_path = map(Path, (input_path, model_path, output_path))
    if output_path.resolve() in (input_path.resolve(), model_path.resolve()):
        raise ValueError('Output must not overwrite the input or model')
    frame = validate_frame(pd.read_csv(input_path))
    model = joblib.load(model_path)
    predictions = np.asarray(model.predict(frame))
    if predictions.shape != (len(frame),) or not np.isfinite(predictions).all():
        raise ValueError('Model must return one finite prediction per row')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'target': predictions}).to_csv(output_path, index=False)
    return len(predictions)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=root.parent / 'hidden_test.csv')
    parser.add_argument('--model', type=Path, default=root / 'artifacts/model.joblib')
    parser.add_argument('--output', type=Path, default=root / 'predictions.csv')
    args = parser.parse_args()
    try:
        count = predict(args.input, args.model, args.output)
    except (ValueError, OSError) as error:
        parser.exit(2, f'Error: {error}\n')
    print(f'Wrote {count} predictions to {args.output}')


if __name__ == '__main__':
    main()
