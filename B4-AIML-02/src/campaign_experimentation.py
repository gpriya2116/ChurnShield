"""
Campaign Experimentation Module
ChurnShield - Telecom Customer Retention Platform
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def campaign_experimentation(data):
    """
    Split campaign data into experimental groups.
    """

    if "customer_id" not in data.columns:
        raise ValueError("customer_id column is required")

    data = data.copy()

    data["experiment_group"] = [
        "Treatment" if i % 2 == 0 else "Control"
        for i in range(len(data))
    ]

    return data


if __name__ == "__main__":
    print("Campaign Experimentation Module Loaded Successfully")
