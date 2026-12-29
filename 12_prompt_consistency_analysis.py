import pandas as pd


INPUT_PATH = (
    "results/four_attributes_metrics.csv"
)

OUTPUT_PATH = (
    "results/prompt_consistency_summary.csv"
)


def main():
    data = pd.read_csv(INPUT_PATH)

    individual = data[
        data["configuration"].isin(
            ["p1", "p2", "p3", "p4", "p5"]
        )
    ].copy()

    summary = (
        individual
        .groupby("attribute")
        .agg(
            mean_f1=("test_f1", "mean"),
            std_f1=("test_f1", "std"),
            min_f1=("test_f1", "min"),
            max_f1=("test_f1", "max"),
        )
        .reset_index()
    )

    summary["f1_range"] = (
        summary["max_f1"] - summary["min_f1"]
    )

    best_rows = (
        individual
        .loc[
            individual.groupby("attribute")[
                "test_f1"
            ].idxmax()
        ]
        [
            [
                "attribute",
                "configuration",
                "test_f1",
            ]
        ]
        .rename(
            columns={
                "configuration": "best_prompt",
                "test_f1": "best_prompt_f1",
            }
        )
    )

    ensemble = data[
        data["configuration"] == "ensemble"
    ][
        [
            "attribute",
            "test_f1",
        ]
    ].rename(
        columns={
            "test_f1": "ensemble_f1",
        }
    )

    summary = summary.merge(
        best_rows,
        on="attribute",
        how="left",
    )

    summary = summary.merge(
        ensemble,
        on="attribute",
        how="left",
    )

    summary["best_prompt_minus_ensemble"] = (
        summary["best_prompt_f1"]
        - summary["ensemble_f1"]
    )

    summary = summary.sort_values(
        "attribute"
    )

    summary.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(summary.to_string(index=False))
    print()
    print(
        f"Saved summary to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
