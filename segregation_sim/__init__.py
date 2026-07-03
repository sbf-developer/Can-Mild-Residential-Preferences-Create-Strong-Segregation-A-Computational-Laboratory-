"""Computational models of residential segregation."""

from segregation_sim.metrics import SegregationMetrics
from segregation_sim.models import (
    BaselinePreferenceModel,
    EconomicConstraintModel,
    HousingPriceFeedbackModel,
    MildPreferenceModel,
    MixedPreferenceModel,
    PolicyInterventionModel,
    SchoolQualityModel,
)

__all__ = [
    "BaselinePreferenceModel",
    "MildPreferenceModel",
    "EconomicConstraintModel",
    "HousingPriceFeedbackModel",
    "MixedPreferenceModel",
    "SchoolQualityModel",
    "PolicyInterventionModel",
    "SegregationMetrics",
]
