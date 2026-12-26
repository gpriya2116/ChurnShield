"""
Campaign Analysis Module
ChurnShield Project
"""

import pandas as pd


def analyze_campaign_results(data):

    if "experiment_group" not in data.columns:
        raise ValueError("Experiment group column is required")

    results = data.groupby("experiment_group").size()

    print("Campaign Experiment Results")
    print(results)

    return results


if __name__ == "__main__":
    print("Campaign Analysis Module Loaded Successfully")
