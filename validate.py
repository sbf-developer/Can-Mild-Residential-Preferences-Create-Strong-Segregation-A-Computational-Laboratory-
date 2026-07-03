"""Pre-push validation: metrics, reproducibility, and paper-data consistency."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from segregation_sim.metrics import (
    dissimilarity_index,
    entropy_index,
    isolation_index,
)
from segregation_sim.models import (
    BaselinePreferenceModel,
    EconomicConstraintModel,
    HousingPriceFeedbackModel,
    MildPreferenceModel,
    MixedPreferenceModel,
    SchoolQualityModel,
    SimulationConfig,
)

TOLERANCE = 1e-3


def test_dissimilarity_perfect_mix() -> None:
    group = np.array([[0, 1], [1, 0]])
    tract = np.zeros_like(group)
    d = dissimilarity_index(group, tract)
    assert d < TOLERANCE, f"Perfect mix should have D≈0, got {d}"


def test_dissimilarity_perfect_seg() -> None:
    group = np.array([[0, 0], [1, 1]])
    tract = np.array([[0, 0], [1, 1]])
    d = dissimilarity_index(group, tract)
    assert abs(d - 1.0) < TOLERANCE, f"Perfect segregation should have D≈1, got {d}"


def test_entropy_bounds() -> None:
    group = np.array([[0, 1], [1, 0]])
    tract = np.zeros_like(group)
    e = entropy_index(group, tract)
    assert 0.0 <= e <= 1.0, f"Entropy should be in [0,1], got {e}"


def test_isolation_bounds() -> None:
    group = np.zeros((4, 4), dtype=int)
    tract = np.zeros_like(group)
    p = isolation_index(group, tract, 0)
    assert 0.0 <= p <= 1.0, f"Isolation should be in [0,1], got {p}"


def run_model_suite(seed: int = 42) -> pd.DataFrame:
    cfg = SimulationConfig(width=50, height=50, max_steps=100, seed=seed)
    specs = [
        (BaselinePreferenceModel, {"tolerance": 0.30}),
        (MildPreferenceModel, {"tau_low": 0.15, "tau_high": 0.85}),
        (EconomicConstraintModel, {"tolerance": 0.30}),
        (HousingPriceFeedbackModel, {"tolerance": 0.30}),
        (MixedPreferenceModel, {"strong_tolerance": 0.50, "strong_share": 0.25}),
        (SchoolQualityModel, {"tolerance": 0.30, "school_weight": 0.35}),
    ]
    rows = []
    for cls, kwargs in specs:
        model = cls(config=cfg, **kwargs)
        model.run(record_every=cfg.max_steps)
        rows.append({**model.current_metrics().as_dict(), "model": model.name})
    return pd.DataFrame(rows)


def check_paper_consistency(df: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    baseline_d = df.loc[df.model == "baseline_preference", "dissimilarity"].iloc[0]
    mild_d = df.loc[df.model == "mild_preference", "dissimilarity"].iloc[0]
    economic_d = df.loc[df.model == "economic_constraint", "dissimilarity"].iloc[0]
    housing_d = df.loc[df.model == "housing_price_feedback", "dissimilarity"].iloc[0]
    school_d = df.loc[df.model == "school_quality", "dissimilarity"].iloc[0]
    school_moves = df.loc[df.model == "school_quality", "n_moves"].iloc[0]

    if not baseline_d > mild_d:
        errors.append("Baseline D should exceed mild-preference D")
    if not baseline_d > economic_d:
        errors.append("Baseline D should exceed economic-constraint D")
    if not mild_d < 0.25:
        errors.append(f"Mild preference D should be low, got {mild_d:.3f}")
    if school_moves > 2000:
        errors.append(f"School model moves too high ({school_moves}); check satisfaction logic")
    if housing_d < economic_d:
        errors.append(
            f"Housing-price D ({housing_d:.4f}) should be >= economic D ({economic_d:.4f})"
        )
    if school_d > baseline_d:
        errors.append(
            f"School-quality D ({school_d:.3f}) should be below baseline ({baseline_d:.3f})"
        )
    return errors


def write_paper_table_rows(df: pd.DataFrame, path: Path) -> None:
    """Write table rows and sync main.tex marker block for manual inclusion."""
    labels = {
        "baseline_preference": "Baseline preference",
        "mild_preference": "Mild preference",
        "economic_constraint": "Economic constraint",
        "housing_price_feedback": "Housing-price feedback",
        "mixed_preference": "Mixed preference",
        "school_quality": "School quality",
    }
    lines = []
    for key, label in labels.items():
        row = df.loc[df.model == key].iloc[0]
        lines.append(
            f"    {label:<24} & {row.dissimilarity:.2f} & {row.entropy:.2f} & "
            f"{int(row.n_moves)} & {row.avg_satisfaction:.2f} \\\\"
        )
    path.write_text("\n".join(lines), encoding="utf-8")

    tex_path = Path("paper/main.tex")
    tex = tex_path.read_text(encoding="utf-8")
    block = "\n".join(lines)
    start = tex.index("    \\midrule\n") + len("    \\midrule\n")
    end = tex.index("    \\bottomrule", start)
    tex_path.write_text(tex[:start] + block + "\n" + tex[end:], encoding="utf-8")


def main() -> int:
    print("Running metric unit checks...")
    test_dissimilarity_perfect_mix()
    test_dissimilarity_perfect_seg()
    test_entropy_bounds()
    test_isolation_bounds()
    print("  Metric checks passed.")

    print("Running model suite (seed=42)...")
    df = run_model_suite()
    df.to_csv("outputs/data/model_comparison.csv", index=False)

    errors = check_paper_consistency(df)
    if errors:
        print("CONSISTENCY ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return 1

    write_paper_table_rows(df, Path("paper/results_table_rows.tex"))
    print("\nModel results (seed=42):")
    print(df[["model", "dissimilarity", "entropy", "n_moves", "avg_satisfaction"]].to_string(index=False))
    print("\nValidation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
