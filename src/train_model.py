# src/train_model.py
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from preprocess import load_data, preprocess

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "rf_model.joblib")

def train(save_model=True):
    print("[*] Loading data...")
    df = load_data()

    print("[*] Preprocessing...")
    X_train, X_test, y_train, y_test, scaler, le = preprocess(df, save_artifacts=True)

    print("[*] Training Random Forest with GridSearchCV...")
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5]
    }

    grid = GridSearchCV(rf, param_grid, cv=5, scoring="accuracy", verbose=1, n_jobs=-1)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    print(f"\n[✓] Best params: {grid.best_params_}")
    print(f"[✓] Best CV accuracy: {grid.best_score_:.4f}")

    if save_model:
        joblib.dump(best, MODEL_PATH)
        print(f"[✓] Model saved -> {MODEL_PATH}")

    return best, X_test, y_test, scaler, le

if __name__ == "__main__":
    train()
    print("\n[✓] Training complete. Now run: python evaluate.py")
