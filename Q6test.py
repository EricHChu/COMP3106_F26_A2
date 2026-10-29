from pathlib import Path

from assignment2 import naive_bayes_classifier


# Use Example0 as the training dataset for all four snakes.
project_folder = Path(__file__).resolve().parent

dataset_path = (
    project_folder
    / "Examples"
    / "Example0"
    / "dataset.csv"
)

cases = [
    ("a", [350, 40, 15], "Tie: anaconda and python"),
    ("b", [310, 20, 12], "python"),
    ("c", [392, 55, 19], "anaconda"),
    ("d", [315, 32, 18], "anaconda"),
]

for case_label, measurements, fuzzy_result in cases:
    predicted_class, probabilities = naive_bayes_classifier(
        str(dataset_path),
        measurements
    )

    print("=" * 65)
    print(f"Q5 case ({case_label})")
    print("=" * 65)

    print(f"Measurements [length, weight, speed]: {measurements}")
    print(f"Fuzzy result: {fuzzy_result}")
    print(f"Naive Bayes result: {predicted_class}")

    print()
    print("Naive Bayes probabilities:")
    print(f"  Anaconda: {probabilities[0]:.12g}")
    print(f"  Cobra:    {probabilities[1]:.12g}")
    print(f"  Python:   {probabilities[2]:.12g}")

    print()