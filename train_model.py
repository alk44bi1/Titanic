import os
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib


def main():
    # Load Titanic dataset
    df = sns.load_dataset("titanic")

    # Select features and target
    features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    target = "survived"

    X = df[features].copy()
    y = df[target]

    # Fill missing values
    X["age"] = X["age"].fillna(X["age"].median())
    X["embarked"] = X["embarked"].fillna(X["embarked"].mode()[0])

    # Define column groups
    numeric_cols = ["pclass", "age", "sibsp", "parch", "fare"]
    categorical_cols = ["sex", "embarked"]

    # Build preprocessing + model pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )

    # Cross-validation
    scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")
    print(f"5-Fold Cross-Validation Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

    # Fit on full dataset
    pipeline.fit(X, y)

    # Save pipeline
    os.makedirs("model", exist_ok=True)
    joblib.dump(pipeline, "model/titanic_model.pkl")
    print("Model saved to model/titanic_model.pkl")


if __name__ == "__main__":
    main()
