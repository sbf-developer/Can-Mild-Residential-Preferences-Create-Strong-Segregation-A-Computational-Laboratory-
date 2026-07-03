"""Agent-based models of residential sorting and segregation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.ndimage import convolve

from segregation_sim.metrics import SegregationMetrics, compute_metrics

NEIGHBOR_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=float)

EMPTY = -1
GROUP_A = 0
GROUP_B = 1


@dataclass
class SimulationConfig:
    """Shared spatial and demographic parameters."""

    width: int = 50
    height: int = 50
    group_share: float = 0.5
    tract_size: int = 5
    max_steps: int = 200
    empty_share: float = 0.05
    poverty_line: float = 0.85
    seed: int = 42


@dataclass
class SimulationHistory:
    """Time series of key outcomes."""

    steps: list[int] = field(default_factory=list)
    dissimilarity: list[float] = field(default_factory=list)
    isolation_group0: list[float] = field(default_factory=list)
    isolation_group1: list[float] = field(default_factory=list)
    entropy: list[float] = field(default_factory=list)
    diversity: list[float] = field(default_factory=list)
    avg_satisfaction: list[float] = field(default_factory=list)
    n_moves: list[int] = field(default_factory=list)
    gini_income: list[float] = field(default_factory=list)
    poverty_concentration: list[float] = field(default_factory=list)


class SegregationModel(ABC):
    """Base class for grid-based residential sorting models."""

    name: str = "base"

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.group_grid: np.ndarray
        self.income_grid: np.ndarray
        self.rent_grid: np.ndarray
        self.school_grid: np.ndarray
        self.tract_grid: np.ndarray
        self.tolerance_grid: np.ndarray
        self.satisfaction_grid: np.ndarray
        self.total_moves = 0
        self.history = SimulationHistory()
        self._initialize_state()

    def _initialize_state(self) -> None:
        cfg = self.config
        h, w = cfg.height, cfg.width
        n_cells = h * w
        n_empty = int(n_cells * cfg.empty_share)

        self.group_grid = np.full((h, w), EMPTY, dtype=int)
        self.income_grid = np.full((h, w), np.nan, dtype=float)
        self.rent_grid = np.ones((h, w), dtype=float)
        self.school_grid = np.ones((h, w), dtype=float)
        self.tolerance_grid = np.zeros((h, w), dtype=float)
        self.satisfaction_grid = np.zeros((h, w), dtype=float)

        occupied = self.rng.choice(n_cells, size=n_cells - n_empty, replace=False)
        groups = self.rng.binomial(1, cfg.group_share, size=occupied.size)
        incomes = self._draw_incomes(groups)

        for idx, (cell, group, income) in enumerate(zip(occupied, groups, incomes)):
            r, c = divmod(int(cell), w)
            self.group_grid[r, c] = int(group)
            self.income_grid[r, c] = float(income)

        self.tract_grid = self._build_tract_grid()
        self._empty_cache = []
        self._sync_empty_cache()
        self._refresh_neighbor_cache()
        self._post_initialize()
        self._update_all_satisfaction()

    def _draw_incomes(self, groups: np.ndarray) -> np.ndarray:
        """Draw log-normal incomes with modest group mean difference."""
        base = self.rng.lognormal(mean=0.0, sigma=0.45, size=groups.size)
        group_effect = np.where(groups == GROUP_B, 1.15, 0.90)
        return base * group_effect

    def _build_tract_grid(self) -> np.ndarray:
        cfg = self.config
        h, w = cfg.height, cfg.width
        ts = cfg.tract_size
        tract = np.zeros((h, w), dtype=int)
        for r in range(h):
            for c in range(w):
                tract[r, c] = (r // ts) * (w // ts) + (c // ts)
        return tract

    def _post_initialize(self) -> None:
        """Model-specific initialization hook."""

    def _refresh_neighbor_cache(self) -> None:
        occupied = (self.group_grid != EMPTY).astype(float)
        self._neighbor_counts = convolve(occupied, NEIGHBOR_KERNEL, mode="constant", cval=0.0)
        same_a = (self.group_grid == GROUP_A).astype(float)
        same_b = (self.group_grid == GROUP_B).astype(float)
        self._same_a_counts = convolve(same_a, NEIGHBOR_KERNEL, mode="constant", cval=0.0)
        self._same_b_counts = convolve(same_b, NEIGHBOR_KERNEL, mode="constant", cval=0.0)

    def _local_similar_fraction(self, r: int, c: int) -> float:
        total = self._neighbor_counts[r, c]
        if total <= 0:
            return 1.0
        group = self.group_grid[r, c]
        same = self._same_a_counts[r, c] if group == GROUP_A else self._same_b_counts[r, c]
        return same / total

        self._empty_cache: list[tuple[int, int]] = []

    def _sync_empty_cache(self) -> None:
        rows, cols = np.where(self.group_grid == EMPTY)
        self._empty_cache = list(zip(rows.tolist(), cols.tolist()))

    def _empty_cells(self) -> list[tuple[int, int]]:
        if not self._empty_cache:
            self._sync_empty_cache()
        return self._empty_cache

    def _record_history(self, step: int) -> None:
        metrics = self.current_metrics()
        self.history.steps.append(step)
        self.history.dissimilarity.append(metrics.dissimilarity)
        self.history.isolation_group0.append(metrics.isolation_group0)
        self.history.isolation_group1.append(metrics.isolation_group1)
        self.history.entropy.append(metrics.entropy)
        self.history.diversity.append(metrics.diversity)
        self.history.avg_satisfaction.append(metrics.avg_satisfaction)
        self.history.n_moves.append(self.total_moves)
        self.history.gini_income.append(metrics.gini_income)
        self.history.poverty_concentration.append(metrics.poverty_concentration)

    def current_metrics(self) -> SegregationMetrics:
        return compute_metrics(
            self.group_grid,
            self.tract_grid,
            self.income_grid,
            self.satisfaction_grid,
            self.total_moves,
            self.config.poverty_line,
        )

    @abstractmethod
    def _agent_satisfaction(self, r: int, c: int) -> float:
        """Return satisfaction in [0, 1]; values below 1 imply willingness to move."""

    @abstractmethod
    def _feasible_destinations(self, r: int, c: int) -> list[tuple[int, int]]:
        """Return empty cells the agent can afford / access."""

    def _similar_fraction_grid(self) -> np.ndarray:
        total = self._neighbor_counts
        frac = np.ones_like(total, dtype=float)
        valid = total > 0
        group_a = self.group_grid == GROUP_A
        group_b = self.group_grid == GROUP_B
        frac[group_a & valid] = self._same_a_counts[group_a & valid] / total[group_a & valid]
        frac[group_b & valid] = self._same_b_counts[group_b & valid] / total[group_b & valid]
        return frac

    def _update_all_satisfaction(self) -> None:
        self._refresh_neighbor_cache()
        self.satisfaction_grid = self._compute_satisfaction_grid()

    def _compute_satisfaction_grid(self) -> np.ndarray:
        sat = np.zeros_like(self.group_grid, dtype=float)
        occupied = self.group_grid != EMPTY
        for r, c in zip(*np.where(occupied)):
            sat[r, c] = self._agent_satisfaction(r, c)
        return sat

    def step(self) -> int:
        """Execute one asynchronous update round; return number of moves."""
        occupied = self.group_grid != EMPTY
        dissatisfied = occupied & (self.satisfaction_grid < 1.0)
        mover_idx = np.flatnonzero(dissatisfied)
        self.rng.shuffle(mover_idx)
        moves = 0

        for flat_idx in mover_idx:
            r, c = divmod(int(flat_idx), self.config.width)
            if self.group_grid[r, c] == EMPTY or self.satisfaction_grid[r, c] >= 1.0:
                continue

            destinations = self._feasible_destinations(r, c)
            if not destinations:
                continue

            nr, nc = destinations[self.rng.integers(len(destinations))]
            self.group_grid[nr, nc] = self.group_grid[r, c]
            self.income_grid[nr, nc] = self.income_grid[r, c]
            self.tolerance_grid[nr, nc] = self.tolerance_grid[r, c]
            self.group_grid[r, c] = EMPTY
            self.income_grid[r, c] = np.nan
            self.tolerance_grid[r, c] = 0.0
            moves += 1
            self.total_moves += 1

        self._sync_empty_cache()
        self._post_step()
        self._update_all_satisfaction()
        return moves

    def _post_step(self) -> None:
        """Model-specific dynamics after movement (e.g. price updates)."""

    def run(self, record_every: int = 1) -> SimulationHistory:
        self._record_history(0)
        for step in range(1, self.config.max_steps + 1):
            self.step()
            if step % record_every == 0:
                self._record_history(step)
        return self.history


class BaselinePreferenceModel(SegregationModel):
    """
    Classic Schelling (1971) threshold model.

    An agent is dissatisfied when the share of similar neighbours falls below
    tolerance tau in the Moore neighbourhood.
    """

    name = "baseline_preference"

    def __init__(
        self,
        tolerance: float = 0.375,
        config: SimulationConfig | None = None,
    ) -> None:
        self.tolerance = tolerance
        super().__init__(config)

    def _post_initialize(self) -> None:
        self.tolerance_grid[:] = self.tolerance

    def _compute_satisfaction_grid(self) -> np.ndarray:
        frac = self._similar_fraction_grid()
        sat = np.ones_like(frac)
        occupied = self.group_grid != EMPTY
        unhappy = occupied & (frac < self.tolerance)
        sat[unhappy] = frac[unhappy] / self.tolerance
        sat[~occupied] = 0.0
        return sat

    def _agent_satisfaction(self, r: int, c: int) -> float:
        frac = self._local_similar_fraction(r, c)
        return 1.0 if frac >= self.tolerance else frac / max(self.tolerance, 1e-9)

    def _feasible_destinations(self, r: int, c: int) -> list[tuple[int, int]]:
        return self._empty_cells()


class MildPreferenceModel(SegregationModel):
    """
    Soft preference model: agents tolerate minority status but avoid isolation.

    Dissatisfaction rises only when similar share s < tau_low or s > tau_high,
    capturing asymmetric discomfort with being either isolated among out-group
    members or embedded in near-homogeneous enclaves.
    """

    name = "mild_preference"

    def __init__(
        self,
        tau_low: float = 0.15,
        tau_high: float = 0.85,
        config: SimulationConfig | None = None,
    ) -> None:
        self.tau_low = tau_low
        self.tau_high = tau_high
        super().__init__(config)

    def _post_initialize(self) -> None:
        self.tolerance_grid[:] = self.tau_low

    def _compute_satisfaction_grid(self) -> np.ndarray:
        s = self._similar_fraction_grid()
        sat = np.ones_like(s)
        low = (self.group_grid != EMPTY) & (s < self.tau_low)
        high = (self.group_grid != EMPTY) & (s > self.tau_high)
        sat[low] = s[low] / self.tau_low
        sat[high] = (1.0 - s[high]) / max(1.0 - self.tau_high, 1e-9)
        sat[self.group_grid == EMPTY] = 0.0
        return sat

    def _agent_satisfaction(self, r: int, c: int) -> float:
        s = self._local_similar_fraction(r, c)
        if self.tau_low <= s <= self.tau_high:
            return 1.0
        if s < self.tau_low:
            return s / self.tau_low
        return (1.0 - s) / max(1.0 - self.tau_high, 1e-9)

    def _feasible_destinations(self, r: int, c: int) -> list[tuple[int, int]]:
        return self._empty_cells()


class EconomicConstraintModel(SegregationModel):
    """
    Income-constrained Schelling model (cf. Bruch & Mare, 2012).

    Agents sort on group composition but may only relocate to cells with rent
    at or below their housing budget.
    """

    name = "economic_constraint"

    def __init__(
        self,
        tolerance: float = 0.30,
        budget_share: float = 0.35,
        config: SimulationConfig | None = None,
    ) -> None:
        self.tolerance = tolerance
        self.budget_share = budget_share
        super().__init__(config)

    def _post_initialize(self) -> None:
        self.tolerance_grid[:] = self.tolerance
        self._update_rents_from_income()
        self._base_rent = self.rent_grid.copy()

    def _update_rents_from_income(self) -> None:
        """Tract rents scale with local median income relative to the city."""
        occupied = self.group_grid != EMPTY
        city_incomes = self.income_grid[occupied]
        city_median = float(np.nanmedian(city_incomes)) if city_incomes.size else 1.0

        for tract in np.unique(self.tract_grid):
            mask = self.tract_grid == tract
            incomes = self.income_grid[mask & occupied]
            tract_median = (
                float(np.nanmedian(incomes)) if incomes.size else city_median
            )
            relative = tract_median / max(city_median, 1e-9)
            # Rent index calibrated so a median-income household (budget share beta)
            # can access below-median tracts but not all high-rent tracts.
            self.rent_grid[mask] = 0.12 + 0.28 * relative

    def _agent_satisfaction(self, r: int, c: int) -> float:
        frac = self._local_similar_fraction(r, c)
        return 1.0 if frac >= self.tolerance else frac / max(self.tolerance, 1e-9)

    def _feasible_destinations(self, r: int, c: int) -> list[tuple[int, int]]:
        budget = self.income_grid[r, c] * self.budget_share
        return [
            (nr, nc)
            for nr, nc in self._empty_cells()
            if self.rent_grid[nr, nc] <= budget
        ]

    def _post_step(self) -> None:
        self._update_rents_from_income()
        if hasattr(self, "_base_rent"):
            self._base_rent = self.rent_grid.copy()


class HousingPriceFeedbackModel(EconomicConstraintModel):
    """
    Demand-driven rent adjustment (heterodox housing-market extension).

    When an agent considers a destination, local demand pressure raises rents in
    high-demand tracts, reinforcing economic sorting.
    """

    name = "housing_price_feedback"

    def __init__(
        self,
        tolerance: float = 0.30,
        budget_share: float = 0.35,
        demand_sensitivity: float = 0.20,
        config: SimulationConfig | None = None,
    ) -> None:
        self.demand_sensitivity = demand_sensitivity
        super().__init__(tolerance, budget_share, config)
        self._demand_buffer = np.zeros_like(self.rent_grid)

    def _feasible_destinations(self, r: int, c: int) -> list[tuple[int, int]]:
        budget = self.income_grid[r, c] * self.budget_share
        feasible = [
            (nr, nc)
            for nr, nc in self._empty_cells()
            if self.rent_grid[nr, nc] <= budget
        ]
        for nr, nc in feasible:
            self._demand_buffer[nr, nc] += 1.0
        return feasible

    def step(self) -> int:
        self._demand_buffer[:] = 0.0
        moves = super().step()
        self.rent_grid = self._base_rent + self.demand_sensitivity * self._demand_buffer
        self._update_all_satisfaction()
        return moves


class MixedPreferenceModel(SegregationModel):
    """
    Heterogeneous preferences within the population.

    A share `strong_share` of agents uses a high ethnic tolerance threshold;
    remaining agents are indifferent to neighbour composition.
    """

    name = "mixed_preference"

    def __init__(
        self,
        strong_tolerance: float = 0.50,
        strong_share: float = 0.25,
        config: SimulationConfig | None = None,
    ) -> None:
        self.strong_tolerance = strong_tolerance
        self.strong_share = strong_share
        super().__init__(config)

    def _post_initialize(self) -> None:
        h, w = self.config.height, self.config.width
        for r in range(h):
            for c in range(w):
                if self.group_grid[r, c] != EMPTY:
                    if self.rng.random() < self.strong_share:
                        self.tolerance_grid[r, c] = self.strong_tolerance
                    else:
                        self.tolerance_grid[r, c] = 0.0

    def _agent_satisfaction(self, r: int, c: int) -> float:
        tau = self.tolerance_grid[r, c]
        if tau <= 0.0:
            return 1.0
        frac = self._local_similar_fraction(r, c)
        return 1.0 if frac >= tau else frac / tau

    def _feasible_destinations(self, r: int, c: int) -> list[tuple[int, int]]:
        return self._empty_cells()


class SchoolQualityModel(EconomicConstraintModel):
    """
    Joint sorting on neighbours and school quality.

    Utility is a weighted combination of ethnic composition and tract school
    quality, following evidence that school concerns amplify residential sorting
    (cf. Bayer, Ferreira & McMillan, 2007).
    """

    name = "school_quality"

    def __init__(
        self,
        tolerance: float = 0.30,
        budget_share: float = 0.35,
        school_weight: float = 0.35,
        config: SimulationConfig | None = None,
    ) -> None:
        self.school_weight = school_weight
        super().__init__(tolerance, budget_share, config)

    def _post_initialize(self) -> None:
        super()._post_initialize()
        self._initialize_school_quality()

    def _initialize_school_quality(self) -> None:
        """School quality rises with tract income and falls with poverty share."""
        for tract in np.unique(self.tract_grid):
            mask = self.tract_grid == tract
            incomes = self.income_grid[mask & (self.group_grid != EMPTY)]
            if incomes.size == 0:
                quality = 1.0
            else:
                poverty_rate = np.mean(incomes <= self.config.poverty_line)
                quality = float(np.nanmean(incomes)) * (1.0 - 0.5 * poverty_rate)
            self.school_grid[mask] = quality

    def _agent_satisfaction(self, r: int, c: int) -> float:
        ethnic_frac = self._local_similar_fraction(r, c)
        ethnic_sat = (
            1.0
            if ethnic_frac >= self.tolerance
            else ethnic_frac / max(self.tolerance, 1e-9)
        )
        school_sat = self.school_grid[r, c] / max(np.max(self.school_grid), 1e-9)
        combined = (1.0 - self.school_weight) * ethnic_sat + self.school_weight * school_sat
        return 1.0 if combined >= 0.75 else combined / 0.75

    def _post_step(self) -> None:
        super()._post_step()
        # Recompute school quality periodically to avoid excessive churn.
        if self.total_moves % 25 == 0:
            self._initialize_school_quality()


class PolicyInterventionModel(EconomicConstraintModel):
    """
    Policy counterfactuals: social housing, rent subsidy, or quota assignment.

    policy in {"none", "social_housing", "rent_subsidy", "quota"}
    """

    name = "policy_intervention"

    def __init__(
        self,
        tolerance: float = 0.30,
        budget_share: float = 0.35,
        policy: str = "social_housing",
        social_housing_share: float = 0.12,
        subsidy_rate: float = 0.25,
        quota_strength: float = 0.60,
        config: SimulationConfig | None = None,
    ) -> None:
        self.policy = policy
        self.social_housing_share = social_housing_share
        self.subsidy_rate = subsidy_rate
        self.quota_strength = quota_strength
        cfg = config or SimulationConfig()
        self.social_housing_mask = np.zeros((cfg.height, cfg.width), dtype=bool)
        super().__init__(tolerance, budget_share, cfg)

    def _post_initialize(self) -> None:
        super()._post_initialize()
        if self.policy == "social_housing":
            n_social = int(
                np.sum(self.group_grid != EMPTY) * self.social_housing_share
            )
            occupied = np.argwhere(self.group_grid != EMPTY)
            self.rng.shuffle(occupied)
            for r, c in occupied[:n_social]:
                self.social_housing_mask[r, c] = True
                self.rent_grid[r, c] = 0.35

    def _effective_budget(self, r: int, c: int) -> float:
        budget = self.income_grid[r, c] * self.budget_share
        if self.policy == "rent_subsidy":
            budget *= 1.0 + self.subsidy_rate
        if self.social_housing_mask[r, c]:
            budget = max(budget, 1.5)
        return budget

    def _feasible_destinations(self, r: int, c: int) -> list[tuple[int, int]]:
        budget = self._effective_budget(r, c)
        candidates = [
            (nr, nc)
            for nr, nc in self._empty_cells()
            if self.rent_grid[nr, nc] <= budget
        ]
        if self.policy == "quota" and candidates:
            return self._quota_filter(r, c, candidates)
        return candidates

    def _quota_filter(
        self,
        r: int,
        c: int,
        candidates: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """Prefer destinations that improve tract diversity."""
        group = self.group_grid[r, c]
        target_share = 0.5
        scored: list[tuple[float, tuple[int, int]]] = []
        for nr, nc in candidates:
            tract = self.tract_grid[nr, nc]
            mask = self.tract_grid == tract
            occupied = mask & (self.group_grid != EMPTY)
            n_total = np.sum(occupied)
            if n_total == 0:
                balance = 1.0
            else:
                share_a = np.sum(self.group_grid[occupied] == GROUP_A) / n_total
                balance = 1.0 - abs(share_a - target_share)
            scored.append((balance, (nr, nc)))
        scored.sort(reverse=True, key=lambda x: x[0])
        cutoff = max(1, int(len(scored) * self.quota_strength))
        return [cell for _, cell in scored[:cutoff]]


def run_tolerance_sweep(
    model_cls: Callable[..., SegregationModel],
    tolerances: np.ndarray,
    n_replications: int = 5,
    config: SimulationConfig | None = None,
    **model_kwargs,
) -> list[dict]:
    """Sweep tolerance parameters and return final metrics."""
    cfg = config or SimulationConfig()
    rows = []
    for tol in tolerances:
        for rep in range(n_replications):
            kwargs = dict(model_kwargs)
            if "tolerance" in kwargs or model_cls is BaselinePreferenceModel:
                kwargs["tolerance"] = float(tol)
            if model_cls is MildPreferenceModel:
                kwargs["tau_low"] = float(tol)
            model = model_cls(config=SimulationConfig(**{**cfg.__dict__, "seed": cfg.seed + rep}), **kwargs)
            model.run(record_every=max(1, cfg.max_steps))
            metrics = model.current_metrics()
            row = {"tolerance": float(tol), "replication": rep, "model": model.name}
            row.update(metrics.as_dict())
            rows.append(row)
    return rows
