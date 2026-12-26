
"""
ChurnShield - Uplift Modeling Module

Estimates the difference between treated and
control customer outcomes when treatment data
is available.
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def train_uplift_model(data, treatment_column, target_column):
    """
    Train separate models for treatment and control groups.
    """

    if treatment_column not in data.columns:
        raise ValueError(
            f"Treatment column '{treatment_column}' not found. "
            "Uplift modeling requires campaign treatment data."
        )

    X = data.drop(columns=[treatment_column, target_column])

    treatment = data[treatment_column]
    target = data[target_column]

    treated_data = X[treatment == 1]
    control_data = X[treatment == 0]

    treated_target = target[treatment == 1]
    control_target = target[treatment == 0]

    if len(treated_data) == 0 or len(control_data) == 0:
        raise ValueError(
            "Both treatment and control groups must contain data."
        )

    treated_model = RandomForestRegressor(random_state=42)
    control_model = RandomForestRegressor(random_state=42)

    treated_model.fit(treated_data, treated_target)
    control_model.fit(control_data, control_target)

    return treated_model, control_model
