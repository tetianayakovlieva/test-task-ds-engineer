"""Run interface-only demonstrations on a synthetic image, not MNIST accuracy."""
import argparse
import numpy as np
from .classifier import DigitClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=['cnn', 'rf', 'rand'], default='rand')
    args = parser.parse_args()
    image = np.zeros((28, 28, 1), dtype=np.uint8)
    image[4:24, 13:16, 0] = 255
    if args.algorithm == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        rng = np.random.default_rng(42)
        # Externally fit a tiny synthetic forest solely to exercise inference.
        X = rng.random((40, 784), dtype=np.float32)
        y = np.arange(40) % 10
        model = RandomForestClassifier(n_estimators=5, random_state=42).fit(X, y)
        classifier = DigitClassifier('rf', model=model)
        description = 'Forest fitted externally on synthetic data; no MNIST accuracy claim.'
    elif args.algorithm == 'cnn':
        import torch
        torch.manual_seed(42)
        classifier = DigitClassifier('cnn')
        description = 'Randomly initialized CNN; no MNIST accuracy claim.'
    else:
        classifier = DigitClassifier('rand', seed=42)
        description = 'Uniform random digit; image content does not affect the prediction.'
    print(description)
    digit = classifier.predict(image)
    print(f'Algorithm: {args.algorithm}; prediction: {digit}; type: {type(digit).__name__}')


if __name__ == '__main__':
    main()
