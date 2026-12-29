import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


INPUT_PATH = (
    "results/four_attributes_identity_split.csv"
)

ATTRIBUTES = [
    "smiling",
    "eyeglasses",
    "mouth_open",
    "bangs",
]

CONFIGURATIONS = [
    "p1",
    "p2",
    "p3",
    "p4",
    "p5",
    "ensemble",
]


def find_best_threshold(labels, scores):
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.arange(0.01, 0.96, 0.01):
        predictions = (scores >= threshold).astype(int)

        current_f1 = f1_score(
            labels,
            predictions,
            zero_division=0,
        )

        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = threshold

    return best_threshold, best_f1


def calculate_metrics(labels, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            labels,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            labels,
            predictions,
            zero_division=0,
        ),
    }


def main():
    data = pd.read_csv(INPUT_PATH)

    validation = data[data["split"] == "validation"]
    test = data[data["split"] == "test"]

    results = []

    print(f"Validation images: {len(validation)}")
    print(f"Test images: {len(test)}")
    print()

    for attribute in ATTRIBUTES:
        label_column = (
            f"{attribute}__ground_truth"
        )

        validation_labels = validation[
            label_column
        ].to_numpy()

        test_labels = test[
            label_column
        ].to_numpy()

        print(f"===== {attribute} =====")

        for configuration in CONFIGURATIONS:
            score_column = (
                f"{attribute}__{configuration}"
            )

            validation_scores = validation[
                score_column
            ].to_numpy()

            test_scores = test[
                score_column
            ].to_numpy()

            threshold, validation_f1 = (
                find_best_threshold(
                    validation_labels,
                    validation_scores,
                )
            )

            test_metrics = calculate_metrics(
                test_labels,
                test_scores,
                threshold,
            )

            result = {
                "attribute": attribute,
                "configuration": configuration,
                "threshold": threshold,
                "validation_f1": validation_f1,
                "test_accuracy": (
                    test_metrics["accuracy"]
                ),
                "test_precision": (
                    test_metrics["precision"]
                ),
                "test_recall": (
                    test_metrics["recall"]
                ),
                "test_f1": test_metrics["f1"],
                "test_positive_rate": (
                    test_labels.mean()
                ),
            }

            results.append(result)

            print(
                f"{configuration}: "
                f"threshold={threshold:.2f}, "
                f"test_f1="
                f"{test_metrics['f1']:.4f}"
            )

        print()

    results_df = pd.DataFrame(results)

    output_path = (
        "results/four_attributes_metrics.csv"
    )

    results_df.to_csv(output_path, index=False)

    print(f"Saved metrics to: {output_path}")


if __name__ == "__main__":
    main()