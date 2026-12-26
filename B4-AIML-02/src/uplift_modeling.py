"""
ChurnShield - Uplift Modeling Module

This module estimates the impact of retention campaigns
on customer behavior.
"""

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor


def train_uplift_model(data, treatment_column, target_column):

    X = data.drop(columns=[treatment_column, target_column])

    treatment = data[treatment_column]
    target = data[target_column]

    treated_data = X[treatment == 1]
    control_data = X[treatment == 0]

    treated_target = target[treatment == 1]
    control_target = target[treatment == 0]

    treated_model = RandomForestRegressor(random_state=42)
    control_model = RandomForestRegressor(random_state=42)

    treated_model.fit(treated_data, treated_target)
    control_model.fit(control_data, control_target)

    return treated_model, control_model
