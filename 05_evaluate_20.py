import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


INPUT_PATH = "results/prompt_scores_20.csv"
THRESHOLD = 0.5


def main():
    data = pd.read_csv(INPUT_PATH)

    true_labels = data["ground_truth_smiling"]

    configurations = [
        "prompt_1",
        "prompt_2",
        "prompt_3",
        "prompt_4",
        "prompt_5",
        "ensemble",
    ]

    print(f"Using threshold: {THRESHOLD}\n")

    for configuration in configurations:
        scores = data[configuration]
        predictions = (scores >= THRESHOLD).astype(int)

        accuracy = accuracy_score(true_labels, predictions)
        precision = precision_score(
            true_labels,
            predictions,
            zero_division=0,
        )
        recall = recall_score(
            true_labels,
            predictions,
            zero_division=0,
        )
        f1 = f1_score(
            true_labels,
            predictions,
            zero_division=0,
        )

        print(configuration)
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1:        {f1:.4f}")
        print()


if __name__ == "__main__":
    main()