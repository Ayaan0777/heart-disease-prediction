import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
import joblib
import json
import os

# --- Define columns ---
NUMERICAL_COLS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
BINARY_COLS = ['sex', 'fbs', 'exang']
CATEGORICAL_COLS = ['cp']   # Chest Pain Type (integer 0 to 3)
INITIAL_FEATURE_COLUMNS = NUMERICAL_COLS + BINARY_COLS + CATEGORICAL_COLS

TARGET_COLUMN = 'target'

# --- Model save paths ---
MODEL_PATH = 'ensemble_model.joblib'
SCALER_PATH = 'scaler.joblib'
FEATURES_PATH = 'model_features.json'

# =====================================================================
# ✅ Load real dataset
# =====================================================================
def load_real_data(csv_path):
    """
    Loads a real dataset from CSV.
    Make sure the CSV includes columns:
    age, sex, cp, trestbps, chol, fbs, thalach, exang, oldpeak, target
    """
    df = pd.read_csv("heart.csv")

    print("--- Loaded Dataset ---")
    print(df.head())
    print(df.info())

    # Check for missing values
    print("\nMissing Values:\n", df.isnull().sum())

    return df


# =====================================================================
# ✅ Train model and save it
# =====================================================================
def train_and_save_model():
    # Load real CSV dataset
    df = load_real_data("heart.csv")  # change file name if needed

    X = df[INITIAL_FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -----------------------------------------------------------------
    # ✅ One-hot encoding for cp (0–3 classes)
    # -----------------------------------------------------------------
    print("\n--- Applying One-Hot Encoding ---")
    X_train_encoded = pd.get_dummies(X_train, columns=CATEGORICAL_COLS, drop_first=False)
    X_test_encoded = pd.get_dummies(X_test, columns=CATEGORICAL_COLS, drop_first=False)

    # Ensure matching columns
    encoded_feature_names = X_train_encoded.columns.tolist()
    X_test_encoded = X_test_encoded.reindex(columns=encoded_feature_names, fill_value=0)

    # -----------------------------------------------------------------
    # ✅ Standard scaling of numerical features
    # -----------------------------------------------------------------
    print("\n--- Applying Standard Scaling ---")
    scaler = StandardScaler()
    scaler.fit(X_train_encoded[NUMERICAL_COLS])

    X_train_encoded[NUMERICAL_COLS] = scaler.transform(X_train_encoded[NUMERICAL_COLS])
    X_test_encoded[NUMERICAL_COLS] = scaler.transform(X_test_encoded[NUMERICAL_COLS])

    # -----------------------------------------------------------------
    # ✅ Build ensemble model
    # -----------------------------------------------------------------
    print("\n--- Training Ensemble Model ---")

    clf1 = LogisticRegression(max_iter=300, random_state=42)
    clf2 = RandomForestClassifier(n_estimators=100, random_state=42)
    clf3 = KNeighborsClassifier(n_neighbors=5)

    ensemble_clf = VotingClassifier(
        estimators=[
            ('lr', clf1),
            ('rf', clf2),
            ('knn', clf3)
        ],
        voting='soft'
    )

    ensemble_clf.fit(X_train_encoded, y_train)

    # -----------------------------------------------------------------
    # ✅ Evaluation
    # -----------------------------------------------------------------
    y_pred = ensemble_clf.predict(X_test_encoded)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:\n", cm)
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # -----------------------------------------------------------------
    # ✅ Save model, scaler, and feature metadata
    # -----------------------------------------------------------------
    joblib.dump(ensemble_clf, MODEL_PATH)
    print(f"\nSaved ensemble model to {MODEL_PATH}")

    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved scaler to {SCALER_PATH}")

    # Save feature metadata
    with open(FEATURES_PATH, 'w') as f:
        json.dump({
            "features": encoded_feature_names,
            "numerical_cols": NUMERICAL_COLS,
            "categorical_cols": CATEGORICAL_COLS
        }, f, indent=4)

    print(f"Saved feature metadata to {FEATURES_PATH}")


# =====================================================================
# ✅ Run script
# =====================================================================
if __name__ == '__main__':
    train_and_save_model()
