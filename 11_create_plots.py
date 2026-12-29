import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


INPUT_PATH = (
    "results/four_attributes_metrics.csv"
)

OUTPUT_DIR = "results/plots"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    data = pd.read_csv(INPUT_PATH)

    sns.set_theme(
        style="whitegrid",
        context="notebook",
    )

    # -----------------------------------------
    # Plot 1: F1 score of all configurations
    # -----------------------------------------
    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=data,
        x="attribute",
        y="test_f1",
        hue="configuration",
        errorbar=None,
    )

    plt.title(
        "CLIP Prompt Performance on CelebA"
    )
    plt.xlabel("Facial attribute")
    plt.ylabel("Test F1 score")
    plt.ylim(0, 1)
    plt.legend(
        title="Configuration",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )
    plt.tight_layout()

    f1_path = os.path.join(
        OUTPUT_DIR,
        "f1_by_attribute_and_prompt.png",
    )

    plt.savefig(
        f1_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    # -----------------------------------------
    # Plot 2: Best prompt versus ensemble
    # -----------------------------------------
    best_rows = (
        data[
            data["configuration"] != "ensemble"
        ]
        .groupby("attribute", as_index=False)
        .apply(
            lambda group: group.loc[
                group["test_f1"].idxmax()
            ]
        )
        .reset_index(drop=True)
    )

    ensemble_rows = data[
        data["configuration"] == "ensemble"
    ].copy()

    comparison_rows = []

    for attribute in data["attribute"].unique():
        best_row = best_rows[
            best_rows["attribute"] == attribute
        ].iloc[0]

        ensemble_row = ensemble_rows[
            ensemble_rows["attribute"] == attribute
        ].iloc[0]

        comparison_rows.append(
            {
                "attribute": attribute,
                "best_individual_prompt": (
                    best_row["configuration"]
                ),
                "best_individual_f1": (
                    best_row["test_f1"]
                ),
                "ensemble_f1": (
                    ensemble_row["test_f1"]
                ),
            }
        )

    comparison = pd.DataFrame(comparison_rows)

    plot_data = comparison.melt(
        id_vars="attribute",
        value_vars=[
            "best_individual_f1",
            "ensemble_f1",
        ],
        var_name="method",
        value_name="f1",
    )

    plot_data["method"] = plot_data[
        "method"
    ].replace(
        {
            "best_individual_f1": (
                "Best individual prompt"
            ),
            "ensemble_f1": "Ensemble",
        }
    )

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=plot_data,
        x="attribute",
        y="f1",
        hue="method",
        errorbar=None,
    )

    plt.title(
        "Best Individual Prompt versus Ensemble"
    )
    plt.xlabel("Facial attribute")
    plt.ylabel("Test F1 score")
    plt.ylim(0, 1)
    plt.legend(title="Method")
    plt.tight_layout()

    comparison_path = os.path.join(
        OUTPUT_DIR,
        "best_prompt_vs_ensemble.png",
    )

    plt.savefig(
        comparison_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    # -----------------------------------------
    # Plot 3: Positive-label rate
    # -----------------------------------------
    prevalence = (
        data[
            [
                "attribute",
                "test_positive_rate",
            ]
        ]
        .drop_duplicates()
    )

    plt.figure(figsize=(9, 6))

    bars = sns.barplot(
        data=prevalence,
        x="attribute",
        y="test_positive_rate",
        color="steelblue",
        errorbar=None,
    )

    plt.title(
        "Positive-label Rate in the Test Set"
    )
    plt.xlabel("Facial attribute")
    plt.ylabel("Positive-label rate")
    plt.ylim(0, 1)

    for bar in bars.patches:
        height = bar.get_height()

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.02,
            f"{height:.3f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    prevalence_path = os.path.join(
        OUTPUT_DIR,
        "test_positive_rate.png",
    )

    plt.savefig(
        prevalence_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    comparison.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "best_prompt_vs_ensemble.csv",
        ),
        index=False,
    )

    print("Plots created successfully:")
    print(f"- {f1_path}")
    print(f"- {comparison_path}")
    print(f"- {prevalence_path}")


if __name__ == "__main__":
    main()