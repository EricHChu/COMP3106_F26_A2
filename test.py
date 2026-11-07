"""Run the classifier on every supplied example with: python3 test.py."""

import ast
from pathlib import Path

from assignment2 import naive_bayes_classifier


examples_dir = Path(__file__).resolve().parent / "Examples"


def run_example(name, dataset_file, measurements_file):
    measurements = ast.literal_eval(measurements_file.read_text().strip())
    try:
        result = naive_bayes_classifier(str(dataset_file), measurements)
        print(f"{name}: {result}")
    except Exception as error:
        print(f"{name}: {type(error).__name__}: {error}")


run_example(
    "Example0",
    examples_dir / "Example0" / "dataset.csv",
    examples_dir / "Example0" / "snake_measurements.txt",
)
run_example(
    "Example1",
    examples_dir / "Example1" / "dataset.csv",
    examples_dir / "Example1" / "snake_measurements.txt",
)
run_example(
    "Example2",
    examples_dir / "Example2" / "dataset.csv",
    examples_dir / "Example2" / "snake_measurements.txt",
)
run_example(
    "Example3",
    examples_dir / "Example3" / "dataset.csv",
    examples_dir / "Example3" / "snake_measurements.txt",
)
