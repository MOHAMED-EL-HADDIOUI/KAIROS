"""Predictive & simulation engine.

Anomaly detection over rolling series, time-series forecasting, Monte Carlo
cascade propagation over the causal graph, and event digital twins for
counterfactual rollouts. numpy-first and fully deterministic given a seed;
torch upgrades the anomaly backend when installed.
"""

from kairos.prediction.anomaly import AnomalyDetector
from kairos.prediction.cascade import CascadeSimulator
from kairos.prediction.digital_twin import DigitalTwin
from kairos.prediction.forecast import Forecaster, NBEATSLite, holt, seasonal_naive

__all__ = [
    "AnomalyDetector",
    "CascadeSimulator",
    "DigitalTwin",
    "Forecaster",
    "NBEATSLite",
    "holt",
    "seasonal_naive",
]
