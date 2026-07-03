"""Update LaTeX results table from model_comparison.csv."""

from pathlib import Path

import pandas as pd

LABELS = {
    "baseline_preference": "Baseline preference",
    "mild_preference": "Mild preference",
    "economic_constraint": "Economic constraint",
    "housing_price_feedback": "Housing-price feedback",
    "mixed_preference": "Mixed preference",
    "school_quality": "School quality",
}


def main() -> None:
    csv_path = Path("outputs/data/model_comparison.csv")
    df = pd.read_csv(csv_path)
    lines = [
        "    Baseline preference      & "
        f"{df.loc[df.model=='baseline_preference','dissimilarity'].iloc[0]:.2f} & "
        f"{df.loc[df.model=='baseline_preference','entropy'].iloc[0]:.2f} & "
        f"{int(df.loc[df.model=='baseline_preference','n_moves'].iloc[0])} & "
        f"{df.loc[df.model=='baseline_preference','avg_satisfaction'].iloc[0]:.2f} \\\\",
    ]
    for key, label in list(LABELS.items())[1:]:
        row = df.loc[df.model == key].iloc[0]
        lines.append(
            f"    {label:<24} & {row.dissimilarity:.2f} & {row.entropy:.2f} & "
            f"{int(row.n_moves)} & {row.avg_satisfaction:.2f} \\\\"
        )
    out = Path("paper/results_table_rows.tex")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
