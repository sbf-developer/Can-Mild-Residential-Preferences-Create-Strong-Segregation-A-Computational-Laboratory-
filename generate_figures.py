"""Regenerate main paper figures and results (faster than full sweep)."""

from pathlib import Path

import numpy as np
import pandas as pd

from segregation_sim.models import (
    BaselinePreferenceModel,
    EconomicConstraintModel,
    HousingPriceFeedbackModel,
    MildPreferenceModel,
    MixedPreferenceModel,
    PolicyInterventionModel,
    SchoolQualityModel,
    SimulationConfig,
)
from segregation_sim.visualize import (
    plot_city_map,
    plot_model_comparison,
    plot_phase_diagram,
    plot_policy_comparison,
    plot_time_series,
    plot_tolerance_sweep,
)

FIGURES = Path("outputs/figures")
DATA = Path("outputs/data")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    cfg = SimulationConfig(width=50, height=50, max_steps=100, seed=42)

    if (DATA / "baseline_tolerance_sweep.csv").exists():
        plot_tolerance_sweep(
            pd.read_csv(DATA / "baseline_tolerance_sweep.csv"),
            FIGURES / "fig_tolerance_sweep.pdf",
        )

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
        model.run(record_every=5)
        rows.append({**model.current_metrics().as_dict(), "model": model.name})
        plot_city_map(model, FIGURES / f"map_{model.name}.pdf")
        plot_time_series(model.history, FIGURES / f"timeseries_{model.name}.pdf", model.name)

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "model_comparison.csv", index=False)
    plot_model_comparison(df, FIGURES / "fig_model_comparison.pdf")

    policy_rows = []
    for policy in ["none", "social_housing", "rent_subsidy", "quota"]:
        for rep in range(4):
            m = PolicyInterventionModel(
                tolerance=0.30,
                policy=policy,
                config=SimulationConfig(**{**cfg.__dict__, "seed": cfg.seed + rep}),
            )
            m.run(record_every=10)
            policy_rows.append({**m.current_metrics().as_dict(), "policy": policy, "replication": rep})
    pdf = pd.DataFrame(policy_rows)
    pdf.to_csv(DATA / "policy_comparison.csv", index=False)
    plot_policy_comparison(pdf, FIGURES / "fig_policy_comparison.pdf")

    tolerances = np.round(np.arange(0.15, 0.50, 0.05), 2)
    vacancies = np.round(np.arange(0.02, 0.11, 0.03), 2)
    grid = np.zeros((len(vacancies), len(tolerances)))
    for i, vac in enumerate(vacancies):
        for j, tol in enumerate(tolerances):
            m = BaselinePreferenceModel(
                tolerance=float(tol),
                config=SimulationConfig(
                    **{**cfg.__dict__, "empty_share": float(vac), "max_steps": 60, "seed": 100 + i * 10 + j}
                ),
            )
            m.run(record_every=60)
            grid[i, j] = m.current_metrics().dissimilarity
    plot_phase_diagram(tolerances, vacancies, grid, FIGURES / "fig_phase_diagram.pdf")
    print(df[["model", "dissimilarity", "entropy", "n_moves"]].to_string(index=False))


if __name__ == "__main__":
    main()
