"""
Run segregation experiments and generate figures for the paper.

Usage:
    python run_experiments.py
"""

from __future__ import annotations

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
    run_tolerance_sweep,
)
from segregation_sim.visualize import (
    plot_city_map,
    plot_model_comparison,
    plot_phase_diagram,
    plot_policy_comparison,
    plot_rent_surface,
    plot_time_series,
    plot_tolerance_sweep,
)

OUTPUT_DIR = Path("outputs")
FIGURES_DIR = OUTPUT_DIR / "figures"
DATA_DIR = OUTPUT_DIR / "data"


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def run_baseline_experiments(cfg: SimulationConfig) -> pd.DataFrame:
    tolerances = np.round(np.arange(0.10, 0.55, 0.05), 2)
    sweep_cfg = SimulationConfig(**{**cfg.__dict__, "max_steps": 80})
    rows = run_tolerance_sweep(
        BaselinePreferenceModel,
        tolerances,
        n_replications=4,
        config=sweep_cfg,
    )
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "baseline_tolerance_sweep.csv", index=False)
    plot_tolerance_sweep(df, FIGURES_DIR / "fig_tolerance_sweep.pdf")
    return df


def run_model_suite(cfg: SimulationConfig) -> pd.DataFrame:
    specs = [
        (BaselinePreferenceModel, {"tolerance": 0.30}),
        (MildPreferenceModel, {"tau_low": 0.15, "tau_high": 0.85}),
        (EconomicConstraintModel, {"tolerance": 0.30}),
        (HousingPriceFeedbackModel, {"tolerance": 0.30}),
        (MixedPreferenceModel, {"strong_tolerance": 0.50, "strong_share": 0.25}),
        (SchoolQualityModel, {"tolerance": 0.30, "school_weight": 0.35}),
    ]

    rows = []
    for model_cls, kwargs in specs:
        model = model_cls(config=cfg, **kwargs)
        model.run(record_every=5)
        metrics = model.current_metrics().as_dict()
        metrics["model"] = model.name
        rows.append(metrics)

        plot_city_map(
            model,
            FIGURES_DIR / f"map_{model.name}.pdf",
            title=model.name.replace("_", " ").title(),
        )
        plot_time_series(
            model.history,
            FIGURES_DIR / f"timeseries_{model.name}.pdf",
            title=model.name.replace("_", " ").title(),
        )

        if model.name in {"housing_price_feedback", "economic_constraint", "school_quality"}:
            plot_rent_surface(model, FIGURES_DIR / f"rent_{model.name}.pdf")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(df, FIGURES_DIR / "fig_model_comparison.pdf")
    return df


def run_policy_experiments(cfg: SimulationConfig) -> pd.DataFrame:
    policies = ["none", "social_housing", "rent_subsidy", "quota"]
    rows = []
    for policy in policies:
        for rep in range(4):
            seed_cfg = SimulationConfig(**{**cfg.__dict__, "seed": cfg.seed + rep})
            model = PolicyInterventionModel(
                tolerance=0.30,
                policy=policy,
                config=seed_cfg,
            )
            model.run(record_every=10)
            metrics = model.current_metrics().as_dict()
            metrics["policy"] = policy
            metrics["replication"] = rep
            rows.append(metrics)

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "policy_comparison.csv", index=False)
    plot_policy_comparison(df, FIGURES_DIR / "fig_policy_comparison.pdf")
    return df


def run_phase_diagram(cfg: SimulationConfig) -> None:
    tolerances = np.round(np.arange(0.15, 0.50, 0.05), 2)
    vacancies = np.round(np.arange(0.02, 0.11, 0.03), 2)
    sweep_cfg = SimulationConfig(**{**cfg.__dict__, "max_steps": 60})
    metric_grid = np.zeros((len(vacancies), len(tolerances)))

    for i, vac in enumerate(vacancies):
        for j, tol in enumerate(tolerances):
            local_cfg = SimulationConfig(
                **{**sweep_cfg.__dict__, "empty_share": float(vac), "seed": 100 + i * 10 + j}
            )
            model = BaselinePreferenceModel(tolerance=float(tol), config=local_cfg)
            model.run(record_every=sweep_cfg.max_steps)
            metric_grid[i, j] = model.current_metrics().dissimilarity

    np.savez(
        DATA_DIR / "phase_diagram.npz",
        tolerances=tolerances,
        vacancies=vacancies,
        dissimilarity=metric_grid,
    )
    plot_phase_diagram(
        tolerances,
        vacancies,
        metric_grid,
        FIGURES_DIR / "fig_phase_diagram.pdf",
    )


def main() -> None:
    ensure_dirs()
    cfg = SimulationConfig(width=50, height=50, max_steps=100, seed=42)

    print("Running baseline tolerance sweep...")
    baseline_df = run_baseline_experiments(cfg)
    print(baseline_df.groupby("tolerance")["dissimilarity"].mean().to_string())

    print("\nRunning multi-model suite...")
    model_df = run_model_suite(cfg)
    print(model_df[["model", "dissimilarity", "entropy", "avg_satisfaction"]].to_string())

    print("\nRunning policy counterfactuals...")
    policy_df = run_policy_experiments(cfg)
    print(policy_df.groupby("policy")["dissimilarity"].mean().to_string())

    print("\nRunning phase diagram...")
    run_phase_diagram(cfg)

    print(f"\nOutputs written to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
