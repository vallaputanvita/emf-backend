import sys
import os

# This ensures Python can find preprocess.py when running from any folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from preprocess import load_data, preprocess

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "rf_model.joblib")


def train(save_model=True):
    print("[1/4] Loading data...")
    df = load_data()

    print("[2/4] Preprocessing data...")
    # FIX: use save=True (not save_artifacts=True — that was the bug in original)
    X_train, X_test, y_train, y_test, scaler, le = preprocess(df, save=True)

    print("[3/4] Training Random Forest with GridSearchCV...")
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5]
    }

    grid = GridSearchCV(rf, param_grid, cv=3, scoring="accuracy", verbose=1, n_jobs=-1)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    print("Best params:", grid.best_params_)

    if save_model:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(best, MODEL_PATH)
        print(f"[✓] Model saved -> {MODEL_PATH}")

    print("[4/4] Done! Training complete.")
    return best, X_test, y_test, scaler, le


if __name__ == "__main__":
    train()
