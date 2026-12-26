
"""
ChurnShield - Model Training Module

Trains a machine learning model for telecom
customer churn prediction.
"""

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Import feature engineering module
try:
    from .feature_engineering import create_features
except ImportError:
    from feature_engineering import create_features


def train_churn_model(data, target_column="Churn"):
    """
    Train and evaluate a customer churn prediction model.
    """

    data = data.copy()

    # Check target column
    if target_column not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    # Remove rows with missing target values
    data = data.dropna(subset=[target_column])

    # Clean target labels
    data[target_column] = (
        data[target_column].astype(str).str.strip()
    )

    # Apply feature engineering
    data = create_features(data)

    # Separate features and target
    y = data[target_column]

    X = data.drop(columns=[target_column])

    # Remove customer ID because it is not useful
    X = X.drop(
        columns=["customerID"],
        errors="ignore"
    )

    # Convert infinite values to missing values
    X = X.replace([np.inf, -np.inf], np.nan)

    # Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Preprocess numerical features
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Preprocess categorical features
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing steps
    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])

    # Create machine learning pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    # Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train the model
    model.fit(X_train, y_train)

    # Generate predictions
    predictions = model.predict(X_test)

    # Evaluate model performance
    accuracy = accuracy_score(y_test, predictions)

    print("ChurnShield Model Training Completed")
    print("--------------------------------------")
    print("Model Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save trained model
    project_root = Path(__file__).resolve().parents[1]

    model_directory = project_root / "models"
    model_directory.mkdir(parents=True, exist_ok=True)

    model_path = model_directory / "churn_model.joblib"

    joblib.dump(model, model_path)

    print("\nTrained model saved successfully:")
    print(model_path)

    return model
