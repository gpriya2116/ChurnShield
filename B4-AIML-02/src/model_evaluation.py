"""
ChurnShield - Model Evaluation Module

This module evaluates machine learning model performance.
"""

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    print("Model Evaluation Results")
    print("------------------------")

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions, zero_division=0))
    print("Recall:", recall_score(y_test, predictions, zero_division=0))
    print("F1 Score:", f1_score(y_test, predictions, zero_division=0))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    return confusion_matrix(y_test, predictions)
