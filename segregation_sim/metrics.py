"""Segregation and inequality indices used in urban sociology."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SegregationMetrics:
    """Standard residential segregation and welfare statistics."""

    dissimilarity: float
    isolation_group0: float
    isolation_group1: float
    entropy: float
    diversity: float
    gini_income: float
    poverty_concentration: float
    avg_satisfaction: float
    n_moves: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "dissimilarity": self.dissimilarity,
            "isolation_group0": self.isolation_group0,
            "isolation_group1": self.isolation_group1,
            "entropy": self.entropy,
            "diversity": self.diversity,
            "gini_income": self.gini_income,
            "poverty_concentration": self.poverty_concentration,
            "avg_satisfaction": self.avg_satisfaction,
            "n_moves": self.n_moves,
        }


def dissimilarity_index(group_grid: np.ndarray, tract_grid: np.ndarray) -> float:
    """
    Dissimilarity index D (Massey & Denton, 1988).

    D = 0.5 * sum_i |n_iA/A - n_iB/B| over tracts i.
    Range [0, 1]; higher values indicate more uneven distribution.
    """
    valid = group_grid >= 0
    tracts = np.unique(tract_grid[valid])
    total_a = np.sum(group_grid[valid] == 0)
    total_b = np.sum(group_grid[valid] == 1)
    if total_a == 0 or total_b == 0:
        return 0.0

    d = 0.0
    for tract in tracts:
        mask = valid & (tract_grid == tract)
        n_a = np.sum(group_grid[mask] == 0)
        n_b = np.sum(group_grid[mask] == 1)
        d += abs(n_a / total_a - n_b / total_b)
    return 0.5 * d


def isolation_index(
    group_grid: np.ndarray, tract_grid: np.ndarray, target_group: int
) -> float:
    """
    Exposure / isolation index P* (Massey & Denton, 1988).

    P*_g = sum_i (n_ig / N_g) * (n_ig / n_i)
    """
    valid = group_grid >= 0
    tracts = np.unique(tract_grid[valid])
    total_g = np.sum(group_grid[valid] == target_group)
    if total_g == 0:
        return 0.0

    exposure = 0.0
    for tract in tracts:
        mask = valid & (tract_grid == tract)
        n_g = np.sum(group_grid[mask] == target_group)
        n_total = np.sum(mask)
        if n_total == 0:
            continue
        exposure += (n_g / total_g) * (n_g / n_total)
    return exposure


def entropy_index(group_grid: np.ndarray, tract_grid: np.ndarray) -> float:
    """
    Entropy index of evenness (Massey & Denton, 1988).

    E = sum_i (n_i/N) * e_i / ln(2), where
    e_i = t_i ln(1/t_i) + (1-t_i) ln(1/(1-t_i)).
    Values lie in [0, 1]; 1 indicates even distribution across tracts.
    """
    valid = group_grid >= 0
    tracts = np.unique(tract_grid[valid])
    total_pop = 0
    tract_pops: list[int] = []
    tract_shares: list[float] = []

    for tract in tracts:
        mask = valid & (tract_grid == tract)
        n_total = int(np.sum(mask))
        tract_pops.append(n_total)
        total_pop += n_total
        if n_total == 0:
            tract_shares.append(0.5)
            continue
        tract_shares.append(np.sum(group_grid[mask] == 0) / n_total)

    if total_pop == 0:
        return 0.0

    entropy = 0.0
    for n_total, p in zip(tract_pops, tract_shares):
        if n_total == 0:
            continue
        weight = n_total / total_pop
        if 0.0 < p < 1.0:
            e_i = p * np.log(1.0 / p) + (1.0 - p) * np.log(1.0 / (1.0 - p))
            entropy += weight * e_i
    return float(entropy / np.log(2))


def shannon_diversity(group_grid: np.ndarray, tract_grid: np.ndarray) -> float:
    """Mean tract-level Shannon diversity of group composition."""
    valid = group_grid >= 0
    tracts = np.unique(tract_grid[valid])
    diversities = []
    for tract in tracts:
        mask = valid & (tract_grid == tract)
        n_total = np.sum(mask)
        if n_total == 0:
            continue
        p = np.sum(group_grid[mask] == 0) / n_total
        if 0.0 < p < 1.0:
            diversities.append(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)))
        else:
            diversities.append(0.0)
    return float(np.mean(diversities)) if diversities else 0.0


def gini_coefficient(values: np.ndarray) -> float:
    """Gini coefficient for a non-negative vector."""
    x = np.asarray(values, dtype=float)
    x = x[x >= 0]
    if x.size == 0:
        return 0.0
    if np.allclose(x, x[0]):
        return 0.0
    x = np.sort(x)
    n = x.size
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * x) / (n * np.sum(x))) - (n + 1) / n)


def poverty_concentration(
    income_grid: np.ndarray,
    tract_grid: np.ndarray,
    poverty_line: float,
) -> float:
    """
    Share of poor households living in high-poverty tracts (>40% poor).

    Mirrors common U.S. concentrated-poverty tract definitions (Census).
    """
    valid = income_grid >= 0
    tracts = np.unique(tract_grid[valid])
    poor_mask = valid & (income_grid <= poverty_line)
    total_poor = np.sum(poor_mask)
    if total_poor == 0:
        return 0.0

    poor_in_concentrated = 0
    for tract in tracts:
        mask = valid & (tract_grid == tract)
        n_total = np.sum(mask)
        if n_total == 0:
            continue
        poverty_rate = np.sum(mask & poor_mask) / n_total
        if poverty_rate > 0.40:
            poor_in_concentrated += np.sum(mask & poor_mask)
    return poor_in_concentrated / total_poor


def compute_metrics(
    group_grid: np.ndarray,
    tract_grid: np.ndarray,
    income_grid: np.ndarray,
    satisfaction_grid: np.ndarray,
    n_moves: int,
    poverty_line: float,
) -> SegregationMetrics:
    """Aggregate all outcome measures for one simulation state."""
    return SegregationMetrics(
        dissimilarity=dissimilarity_index(group_grid, tract_grid),
        isolation_group0=isolation_index(group_grid, tract_grid, 0),
        isolation_group1=isolation_index(group_grid, tract_grid, 1),
        entropy=entropy_index(group_grid, tract_grid),
        diversity=shannon_diversity(group_grid, tract_grid),
        gini_income=gini_coefficient(income_grid[income_grid >= 0]),
        poverty_concentration=poverty_concentration(
            income_grid, tract_grid, poverty_line
        ),
        avg_satisfaction=float(np.mean(satisfaction_grid[satisfaction_grid >= 0])),
        n_moves=n_moves,
    )
