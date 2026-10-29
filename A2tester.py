
"""Readable A2 tester: direct Gaussian densities, with no logarithms.
Run: python A2tester.py
Optional: python A2tester.py --prior equal
The default, learned priors, is the assignment-required mode.
"""
import argparse
import ast
import csv
import importlib.util
import math
from pathlib import Path
import sys
import traceback

CLASSES = ["anaconda", "cobra", "python"]
FEATURES = ["length", "weight", "speed"]
REL_TOL = 1e-8


def heading(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def read_list(path):
    value = ast.literal_eval(path.read_text(encoding="utf-8-sig").strip())
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{path.name} must contain a list of three numbers.")
    for number in value:
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ValueError(f"{path.name} contains a nonnumeric value.")
        if not math.isfinite(number):
            raise ValueError(f"{path.name} contains a non-finite value.")
    return value


def read_dataset(path):
    data = {}
    for snake_class in CLASSES:
        data[snake_class] = [[], [], []]
    row_count = 0
    with path.open("r", newline="", encoding="utf-8-sig") as dataset_file:
        for line_number, row in enumerate(csv.reader(dataset_file), start=1):
            if len(row) != 4:
                raise ValueError(f"CSV line {line_number}: expected four columns, no blank rows.")
            snake_class = row[0]
            if snake_class not in data:
                raise ValueError(f"CSV line {line_number}: unknown class {snake_class!r}.")
            for feature_index in range(3):
                value = float(row[feature_index + 1])
                if not math.isfinite(value):
                    raise ValueError("Dataset numbers must be finite.")
                data[snake_class][feature_index].append(value)
            row_count += 1
    for snake_class in CLASSES:
        if len(data[snake_class][0]) < 2:
            raise ValueError(f"Need at least two observations for {snake_class}.")
    return data, row_count


def gaussian_density(value, mean, standard_deviation):
    if standard_deviation == 0:
        raise ValueError("Zero standard deviation: the Gaussian density is undefined.")
    standardized_value = (value - mean) / standard_deviation
    exponent = -0.5 * standardized_value ** 2
    denominator = math.sqrt(2 * math.pi * standard_deviation ** 2)
    return math.exp(exponent) / denominator


def reference_trace(data, total, measurements, prior_mode):
    print("Stage 1: Classes and observed feature values")
    print("  Classes: anaconda, cobra, python")
    for index in range(3):
        print(f"  {FEATURES[index]} = {measurements[index]}")

    print("\nStage 2: Prior probabilities P(Class)")
    print(f"  Prior mode: {prior_mode}")
    print(f"  Total training snakes: {total}")
    priors = {}
    for snake_class in CLASSES:
        count = len(data[snake_class][0])
        if prior_mode == "learned":
            prior = count / total
            explanation = f"{count}/{total}"
        else:
            prior = 1 / len(CLASSES)
            explanation = "1/3"
        priors[snake_class] = prior
        print(f"  P(Class = {snake_class}) = {explanation} = {prior:.12g}")

    print("\nStage 3: Learn Gaussian parameters for each feature within each class")
    print("  Sample variance = sum((value - mean)^2) / (class_count - 1)")
    print(f"  {'Class':<12} {'Feature':<9} {'Mean':>16} {'Variance':>16} {'Std deviation':>16}")
    parameters = {}
    for snake_class in CLASSES:
        parameters[snake_class] = []
        for feature_index in range(3):
            values = data[snake_class][feature_index]
            mean = sum(values) / len(values)
            squared_difference_sum = 0.0
            for value in values:
                squared_difference_sum += (value - mean) ** 2
            variance = squared_difference_sum / (len(values) - 1)
            standard_deviation = math.sqrt(variance)
            parameters[snake_class].append((mean, standard_deviation))
            print(f"  {snake_class:<12} {FEATURES[feature_index]:<9} "
                  f"{mean:>16.9g} {variance:>16.9g} {standard_deviation:>16.9g}")

    print("\nStage 4: Evaluate P(feature value | Class) using Gaussian densities")
    print("  For continuous measurements, these are density values, not point probabilities.\n")

    print("  # m = sqrt(2 * pi * varience_{x, y})")
    print("  # n = (x - mean_{x, y}) / (std_{x, y})\n")

    print("  p(Feature = x | Class = y) {")
    print("      = (1/m) * e^(-0.5 * (n^2))")
    print("  }\n")

    print("  Class score = P(Class) * p(length | Class) * p(weight | Class) * p(speed | Class)")
    print("  All values below are computed directly; no logarithms are used.")
    scores = []
    for snake_class in CLASSES:
        print(f"\n  Class: {snake_class}")
        print(f"    Prior P(Class = {snake_class}) = {priors[snake_class]:.16e}")
        score = priors[snake_class]
        density_values = []
        for feature_index in range(3):
            mean, standard_deviation = parameters[snake_class][feature_index]
            value = measurements[feature_index]
            density = gaussian_density(value, mean, standard_deviation)
            if not math.isfinite(density):
                raise ValueError("Non-finite feature density encountered.")
            density_values.append(density)
            print(f"    P({FEATURES[feature_index]} = {value} | Class = {snake_class}) "
                  f"[density] = {density:.16e}")
            score *= density
        expression = f"{priors[snake_class]:.8e}"
        for density in density_values:
            expression += f" * {density:.8e}"
        print(f"    Score = {expression}")
        print(f"    Unnormalized score = {score:.16e}")
        if score == 0:
            print("    WARNING: zero score may reflect floating-point underflow.")
        scores.append(score)

    print("\nStage 5: Normalize to obtain P(Class | length, weight, speed)")
    normalizer = sum(scores)
    print(f"  Sum of class scores = {normalizer:.16e}")
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("Cannot normalize direct scores: total is zero or non-finite. "
                         "Direct floating-point calculation may have underflowed.")
    probabilities = []
    for index in range(3):
        probability = scores[index] / normalizer
        probabilities.append(probability)
        print(f"  P(Class = {CLASSES[index]} | evidence) = "
              f"{scores[index]:.10e} / {normalizer:.10e} = {probability:.16e}")
    winner_index = probabilities.index(max(probabilities))
    winner = CLASSES[winner_index]
    print("\nStage 6: Choose the class with the highest posterior probability")
    print(f"  Most likely class: {winner}")
    return winner, probabilities


def compare(title, actual, expected):
    print(f"\n{title}")
    print(f"  {'Class':<12} {'Returned':>24} {'Expected/reference':>24} {'Check':>8}")
    passed = True
    for index in range(3):
        matches = math.isclose(actual[index], expected[index], rel_tol=REL_TOL, abs_tol=0.0)
        if not matches:
            passed = False
        status = "PASS" if matches else "FAIL"
        print(f"  {CLASSES[index]:<12} {actual[index]:>24.16e} "
              f"{expected[index]:>24.16e} {status:>8}")
    return passed


def evaluate(folder, classifier, prior_mode):
    heading(folder.name)
    path = (folder / "dataset.csv").resolve()
    print(f"Dataset: {path}")
    print("This reference trace is independently reconstructed by the tester.")
    print("It does NOT expose the submitted function's internal execution.\n")
    measurements_path = folder / "snake_measurements.txt"
    if not measurements_path.is_file():
        measurements_path = folder / "snake_measurements"
    measurements = read_list(measurements_path)
    data, total = read_dataset(path)
    reference = None
    try:
        reference = reference_trace(data, total, measurements, prior_mode)
    except Exception as error:
        print(f"\nREFERENCE UNAVAILABLE: {type(error).__name__}: {error}")

    print("\nCalling assignment2.naive_bayes_classifier(...)")
    try:
        result = classifier(str(path), measurements.copy())
    except Exception:
        print("  FAIL: submitted classifier raised an exception.")
        print(traceback.format_exc())
        return False
    print(f"  Returned: {result!r}")
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        print("  FAIL: return exactly two values.")
        return False
    predicted_class, probabilities = result
    if not isinstance(predicted_class, str) or predicted_class not in CLASSES:
        print("  FAIL: invalid class label.")
        return False
    if not isinstance(probabilities, list) or len(probabilities) != 3:
        print("  FAIL: probabilities must be a Python list of length three.")
        return False
    for probability in probabilities:
        if (isinstance(probability, bool) or not isinstance(probability, (int, float))
                or not math.isfinite(probability) or not 0 <= probability <= 1):
            print("  FAIL: probabilities must be finite numbers between zero and one.")
            return False
    normalized = math.isclose(sum(probabilities), 1.0, rel_tol=1e-10, abs_tol=1e-12)
    consistent = probabilities[CLASSES.index(predicted_class)] == max(probabilities)
    print("  Type, shape, labels and probability range: PASS")
    print(f"  Probability sum: {sum(probabilities):.17g}")
    print("  Normalization: " + ("PASS" if normalized else "FAIL"))
    print("  Class agrees with returned probabilities: " + ("PASS" if consistent else "FAIL"))
    passed = normalized and consistent and reference is not None
    if reference is not None:
        reference_class, reference_probabilities = reference
        matches = predicted_class == reference_class
        print(f"  Reference class ({prior_mode} priors): {reference_class}")
        print("  Reference class check: " + ("PASS" if matches else "FAIL"))
        probability_matches = compare("Comparison with direct-calculation reference",
                                      probabilities, reference_probabilities)
        passed = passed and matches and probability_matches

    if prior_mode == "equal":
        print("\n  Equal-prior mode is an experiment, not the required learned-prior check.")
        print("  The submitted function is NOT modified to use equal priors.")
        print("  Differences are expected when it uses learned, unequal priors.")
        print("  Supplied expected-output checks: SKIPPED in equal-prior mode.")
        return passed

    expected_class_path = folder / "most_likely_class.txt"
    if expected_class_path.is_file():
        expected_class = expected_class_path.read_text(encoding="utf-8-sig").strip()
        if expected_class not in CLASSES:
            raise ValueError("Expected class file contains an invalid label.")
        matches = predicted_class == expected_class
        print(f"\n  Supplied expected class: {expected_class}")
        print("  Expected class check: " + ("PASS" if matches else "FAIL"))
        passed = passed and matches
    else:
        print("\n  Expected class check: SKIPPED (file missing)")
    expected_path = folder / "class_probabilities.txt"
    if expected_path.is_file():
        expected = read_list(expected_path)
        for probability in expected:
            if not 0 <= probability <= 1:
                raise ValueError("Expected probabilities must lie between zero and one.")
        matches = compare("Comparison with supplied expected probabilities", probabilities, expected)
        passed = passed and matches
    else:
        print("  Expected probability check: SKIPPED (file missing)")
    return passed


def sort_key(folder):
    suffix = folder.name[len("Example"):]
    if suffix.isdigit():
        return (0, int(suffix), folder.name)
    return (1, 0, folder.name)


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", choices=["learned", "equal"], default="learned")
    parser.add_argument("--assignment", type=Path, default=base / "assignment2.py")
    parser.add_argument("--examples", type=Path, default=base / "Examples")
    args = parser.parse_args()
    heading("COMP3106 A2 tester - direct probabilities and densities")
    print(f"Reference prior mode: {args.prior}")
    print("No log priors, log densities, or log-score calculations are used.")
    print("Comparison tolerance: relative=1e-8, absolute=0 (preserves tiny-value checks).")
    if args.prior == "equal":
        print("EXPERIMENT MODE: reference uses equal priors; submission is left unchanged.")
    try:
        specification = importlib.util.spec_from_file_location("a2_submission", args.assignment.resolve())
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        classifier = getattr(module, "naive_bayes_classifier", None)
        if not callable(classifier):
            raise TypeError("Missing callable naive_bayes_classifier.")
        folders = []
        for folder in args.examples.iterdir():
            if folder.is_dir() and folder.name.startswith("Example"):
                folders.append(folder)
        folders.sort(key=sort_key)
        if not folders:
            raise ValueError("No Example* folders found.")
    except Exception:
        print(traceback.format_exc())
        return 2
    results = []
    for folder in folders:
        try:
            passed = evaluate(folder, classifier, args.prior)
        except Exception:
            print(traceback.format_exc())
            passed = False
        results.append((folder.name, passed))
        print(f"\n{folder.name}: " + ("PASS" if passed else "FAIL"))
    heading("TEST SUMMARY" if args.prior == "learned" else "EQUAL-PRIOR COMPARISON SUMMARY")
    passed_count = 0
    for name, passed in results:
        print(f"  {name}: " + ("PASS" if passed else "FAIL"))
        if passed:
            passed_count += 1
    print(f"\nPassed {passed_count} of {len(results)} comparisons.")
    print("Missing expected-output checks are skipped; reference comparisons still run.")
    print("Direct arithmetic can underflow for extreme inputs; it is not silently repaired.")
    print("A PASS does not establish all hidden-test, code-style or assignment requirements.")
    print("The tester does not inspect internal execution or prevent submission side effects.")
    print("It writes no result files; Python may create an import bytecode cache.")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())