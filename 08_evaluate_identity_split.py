import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


INPUT_PATH = "results/prompt_scores_identity_split.csv"


def find_best_threshold(labels, scores):
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.arange(0.05, 0.96, 0.01):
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


def evaluate(labels, scores, threshold):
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

    configurations = [
        "prompt_1",
        "prompt_2",
        "prompt_3",
        "prompt_4",
        "prompt_5",
        "ensemble",
    ]

    validation_labels = validation[
        "ground_truth_smiling"
    ].to_numpy()

    test_labels = test[
        "ground_truth_smiling"
    ].to_numpy()

    print(f"Validation images: {len(validation)}")
    print(f"Test images: {len(test)}")
    print()

    for configuration in configurations:
        validation_scores = validation[
            configuration
        ].to_numpy()

        test_scores = test[
            configuration
        ].to_numpy()

        threshold, validation_f1 = find_best_threshold(
            validation_labels,
            validation_scores,
        )

        test_metrics = evaluate(
            test_labels,
            test_scores,
            threshold,
        )

        print(configuration)
        print(f"  Threshold:  {threshold:.2f}")
        print(f"  Validation F1: {validation_f1:.4f}")
        print(f"  Test accuracy:  {test_metrics['accuracy']:.4f}")
        print(f"  Test precision: {test_metrics['precision']:.4f}")
        print(f"  Test recall:    {test_metrics['recall']:.4f}")
        print(f"  Test F1:        {test_metrics['f1']:.4f}")
        print()


if __name__ == "__main__":
    main()