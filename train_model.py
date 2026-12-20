# OPPORTUNITYSHIELD
# AI-Based Fraudulent Opportunity Detection System

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 55)
print("       OPPORTUNITYSHIELD AI MODEL TRAINING")
print("=" * 55)

# STEP 1: Load dataset

print("\nLoading dataset...")

data = pd.read_csv("data/DataSet.csv")

print("Dataset loaded successfully!")
print("Total records:", len(data))


# STEP 2: Select useful text columns

text_columns = [
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]


# STEP 3: Handle missing values

print("\nCleaning dataset...")

for column in text_columns:
    data[column] = data[column].fillna("")

# Combine relevant information

data["combined_text"] = data[text_columns].astype(str).agg(
    " ".join, axis=1
)

# Remove empty advertisements

data = data[data["combined_text"].str.strip() != ""]


# STEP 4: Convert fraud labels

data["fraudulent"] = data["fraudulent"].astype(str).str.lower()

data["fraudulent"] = data["fraudulent"].map({
    "f": 0,
    "t": 1
})

data = data.dropna(subset=["fraudulent"])

data["fraudulent"] = data["fraudulent"].astype(int)

print("Data cleaning completed!")

print("\nClass distribution:")
print(data["fraudulent"].value_counts())


# STEP 5: Prepare training data

X = data["combined_text"]
y = data["fraudulent"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# STEP 6: Create machine learning pipeline

print("\nBuilding machine learning model...")

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            max_features=100000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])


# STEP 7: Train model

print("\nTraining OpportunityShield...")

model.fit(X_train, y_train)

print("Training completed!")


# STEP 8: Test model

print("\nEvaluating model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY:")
print(f"{accuracy * 100:.2f}%")


# STEP 9: Classification report

print("\nCLASSIFICATION REPORT:")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Fraudulent"],
        zero_division=0
    )
)


# STEP 10: Confusion matrix

print("\nCONFUSION MATRIX:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )
)


# STEP 11: Save trained model

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/opportunityshield_model.joblib"
)

print("\nModel saved successfully!")

print("\n" + "=" * 55)
print("       OPPORTUNITYSHIELD TRAINING COMPLETE")
print("=" * 55)