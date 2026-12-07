import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_data
from preprocessing import split_data, scale_dataset
from models import get_models
from evaluate import evaluate


def main(data_path: str):
    df = load_data(data_path)
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(df)

    X_train, y_train, scaler = scale_dataset(X_train, y_train, oversample=True)
    X_valid, y_valid, _ = scale_dataset(X_valid, y_valid, scaler=scaler)
    X_test, y_test, _ = scale_dataset(X_test, y_test, scaler=scaler)

    models = get_models()
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"=== {name} ===")
        evaluate(model, X_valid, y_valid, name=f"{name} (valid)")
        evaluate(model, X_test, y_test, name=f"{name} (test)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "./magic04.data.csv")
