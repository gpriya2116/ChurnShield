"""
ChurnShield - Feature Engineering Module

This module prepares customer features for churn prediction,
uplift modeling, and retention campaign optimization.
"""

import pandas as pd
import numpy as np


def create_features(data):
    """
    Prepare customer data for machine learning.
    """
    data = data.copy()

    data = data.replace([np.inf, -np.inf], np.nan)

    return data
