"""
Run: python A2tester.py
"""
import ast
import csv
import math
from pathlib import Path

from assignment2 import naive_bayes_classifier


CLASSES = ("anaconda", "cobra", "python")
FEATURES = ("length", "weight", "speed")
RELATIVE_TOLERANCE = 1e-9
ABSOLUTE_TOLERANCE = 1e-12


def print_heading(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def read_list(filepath):
    with open(filepath, encoding="utf-8-sig") as file:
        value = ast.literal_eval(file.read().strip())

    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{filepath.name} must contain a three-element list.")

    return value


def find_measurements_file(example_folder):
    # Example3 may omit the .txt extension.
    candidates = ("snake_measurements.txt", "snake_measurements")

    for filename in candidates:
        filepath = example_folder / filename
        if filepath.is_file():
            return filepath

    raise FileNotFoundError("No snake_measurements file found.")


def probabilities_are_close(actual, expected):
    # A purely absolute tolerance could mistakenly accept zero for a tiny
    # expected probability, such as Example0's cobra probability.
    if expected == 0.0:
        return math.isclose(
            actual, expected, rel_tol=0.0, abs_tol=ABSOLUTE_TOLERANCE
        )

    return math.isclose(
        actual, expected, rel_tol=RELATIVE_TOLERANCE, abs_tol=0.0
    )


def display_reference_process(dataset_filepath, evidence):
    """Independently reconstruct the calculation; do not inspect internals."""
    dataset_by_class = {}
    for label in CLASSES:
        dataset_by_class[label] = []

    with open(dataset_filepath, newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):
            if not row or all(not value.strip() for value in row):
                continue

            if len(row) != 4:
                raise ValueError(f"CSV line {line_number}: expected four columns.")

            label = row[0].strip().lower()
            if label not in dataset_by_class:
                raise ValueError(f"CSV line {line_number}: unknown class {label!r}.")

            measurements = []
            for value in row[1:]:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError("Dataset measurements must be finite.")
                measurements.append(number)

            dataset_by_class[label].append(measurements)

    print("\nStage 1: Hypotheses and evidence")
    print("  Hypotheses: anaconda, cobra, python")
    print(f"  Evidence [length, weight, speed]: {evidence}")

    total_snakes = 0
    for label in CLASSES:
        total_snakes += len(dataset_by_class[label])

    print("\nStage 2: Learn prior probabilities from the existing dataset")
    print(f"  Total snakes: {total_snakes}")

    priors = {}
    parameters = {}

    for label in CLASSES:
        count = len(dataset_by_class[label])
        if count < 2:
            raise ValueError(f"Need at least two snakes for {label}.")

        priors[label] = count / total_snakes
        print(f"  P({label}) = {count}/{total_snakes} = {priors[label]:.12g}")

    print("\nStage 3: Learn normal distribution parameters")
    print("  Sample variance = sum((value - mean)^2) / (class_count - 1)")
    print(f"  {'Class':<12} {'Feature':<10} {'Mean':>15} {'Variance':>15} {'Std. deviation':>15}")

    for label in CLASSES:
        snakes = dataset_by_class[label]
        count = len(snakes)
        parameters[label] = []

        for feature_index in range(len(FEATURES)):
            values = []
            for snake in snakes:
                values.append(snake[feature_index])

            mean = math.fsum(values) / count

            squared_differences = []
            for value in values:
                squared_differences.append((value - mean) ** 2)

            variance = math.fsum(squared_differences) / (count - 1)
            if variance <= 0:
                raise ValueError(f"Nonpositive variance for {label}, {FEATURES[feature_index]}.")

            standard_deviation = math.sqrt(variance)
            parameters[label].append((mean, standard_deviation))
            print(
                f"  {label:<12} {FEATURES[feature_index]:<10} "
                f"{mean:>15.8g} {variance:>15.8g} {standard_deviation:>15.8g}"
            )

    print("\nStage 4: Conditional independence of evidence (Naive Bayes)")
    print("  Unnormalized value = P(class) * product of feature densities")
    print("  The product is evaluated by adding logarithms.")
    log_values = []

    for label in CLASSES:
        log_value = math.log(priors[label])
        print(f"\n  Hypothesis: {label}")
        print(f"    log prior = {log_value:.12g}")

        for feature_index in range(len(FEATURES)):
            measurement = float(evidence[feature_index])
            mean, standard_deviation = parameters[label][feature_index]
            difference = (measurement - mean) / standard_deviation
            log_density = (
                -0.5 * math.log(2.0 * math.pi)
                - math.log(standard_deviation)
                - 0.5 * difference ** 2
            )
            density = math.exp(log_density)
            log_value += log_density

            print(
                f"    {FEATURES[feature_index]:<6}: density = {density:.12e}, "
                f"log density = {log_density:.12g}"
            )

        log_values.append(log_value)
        print(f"    Log unnormalized value = {log_value:.12g}")

    print("\nStage 5: Normalize across hypotheses")
    largest = max(log_values)
    scaled_values = []

    for value in log_values:
        scaled_values.append(math.exp(value - largest))

    denominator = math.fsum(scaled_values)
    probabilities = []

    print(f"  Common log shift: {largest:.12g}")
    print(f"  Sum of scaled values: {denominator:.12g}")

    for index in range(len(CLASSES)):
        probability = scaled_values[index] / denominator
        probabilities.append(probability)
        print(f"  P({CLASSES[index]} | evidence) = {probability:.16e}")

    best_index = 0
    for index in range(1, len(CLASSES)):
        if log_values[index] > log_values[best_index]:
            best_index = index

    print("\nStage 6: Decision by argmax")
    print(f"  Most likely class: {CLASSES[best_index]}")
    return CLASSES[best_index], probabilities


def run_example(example_folder):
    print_heading(example_folder.name)
    dataset_filepath = example_folder / "dataset.csv"
    evidence = read_list(find_measurements_file(example_folder))
    expected_probabilities = read_list(example_folder / "class_probabilities.txt")

    with open(example_folder / "most_likely_class.txt", encoding="utf-8-sig") as file:
        expected_class = file.read().strip()

    print(f"Dataset: {dataset_filepath}")
    print("Reference trace below is reconstructed by this tester.")
    print("It does not expose the internal variables of assignment2.py.")
    reference_class, reference_probabilities = display_reference_process(
        dataset_filepath, evidence
    )

    print("\nCalling assignment2.naive_bayes_classifier(...)")
    result = naive_bayes_classifier(str(dataset_filepath), list(evidence))

    if not isinstance(result, tuple) or len(result) != 2:
        print("FAIL: Expected a tuple containing two returned values.")
        print(f"Received: {result!r}")
        return False

    actual_class, actual_probabilities = result
    print(f"  Returned class: {actual_class!r}")
    print(f"  Returned probabilities: {actual_probabilities!r}")
    print(f"  Expected class: {expected_class!r}")

    class_passed = isinstance(actual_class, str) and actual_class == expected_class
    print(f"  Class check: {'PASS' if class_passed else 'FAIL'}")

    if not isinstance(actual_probabilities, list) or len(actual_probabilities) != 3:
        print("FAIL: Probabilities must be a Python list with three elements.")
        return False

    for value in actual_probabilities:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            print("FAIL: Probabilities must be numeric.")
            return False
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            print("FAIL: Probabilities must be finite and between zero and one.")
            return False

    print("\nComparison with supplied expected probabilities")
    print(f"  {'Class':<12} {'Returned':>24} {'Expected':>24} {'Check':>8}")
    probabilities_passed = True

    for index in range(len(CLASSES)):
        actual = actual_probabilities[index]
        expected = float(expected_probabilities[index])
        passed = probabilities_are_close(actual, expected)
        if not passed:
            probabilities_passed = False

        print(
            f"  {CLASSES[index]:<12} {actual:>24.16e} "
            f"{expected:>24.16e} {'PASS' if passed else 'FAIL':>8}"
        )

    probability_sum = math.fsum(actual_probabilities)
    sum_passed = math.isclose(
        probability_sum, 1.0, rel_tol=0.0, abs_tol=ABSOLUTE_TOLERANCE
    )
    print(f"\n  Sum of returned probabilities: {probability_sum:.16g}")
    print(f"  Normalization check: {'PASS' if sum_passed else 'FAIL'}")

    reference_passed = actual_class == reference_class
    for index in range(len(CLASSES)):
        if not probabilities_are_close(
            actual_probabilities[index], reference_probabilities[index]
        ):
            reference_passed = False

    print(f"  Independent calculation check: {'PASS' if reference_passed else 'FAIL'}")
    passed = class_passed and probabilities_passed and sum_passed and reference_passed
    print(f"\n{example_folder.name}: {'PASS' if passed else 'FAIL'}")
    return passed


def main():
    examples_folder = Path(__file__).resolve().parent / "Examples"

    if not examples_folder.is_dir():
        print(f"Examples folder not found: {examples_folder}")
        return 1

    example_folders = []
    for folder in examples_folder.iterdir():
        if folder.is_dir() and folder.name.startswith("Example"):
            example_folders.append(folder)

    example_folders.sort(key=lambda folder: folder.name)
    if not example_folders:
        print("No Example folders found.")
        return 1

    results = []
    for folder in example_folders:
        try:
            passed = run_example(folder)
        except Exception as error:
            print(f"\n{folder.name}: ERROR - {type(error).__name__}: {error}")
            passed = False

        results.append((folder.name, passed))

    print_heading("TEST SUMMARY")
    passed_count = 0
    for name, passed in results:
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")
        if passed:
            passed_count += 1

    print(f"\nPassed {passed_count} of {len(results)} examples.")
    print("This checks example outputs, not every assignment requirement.")
    print("No test output files are written.")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
