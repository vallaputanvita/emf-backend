import sys
import os

# This ensures Python can find preprocess.py when running from any folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from preprocess import load_data, preprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "rf_model.joblib")


def evaluate():
    print("[1/3] Loading model...")
    model = joblib.load(MODEL_PATH)

    print("[2/3] Loading and preprocessing data...")
    df = load_data()
    _, X_test, _, y_test, _, le = preprocess(df, save=False)

    print("[3/3] Evaluating...")
    y_pred = model.predict(X_test)

    print("\n=== RESULTS ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save confusion matrix as PNG
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()
    print(f"[✓] Confusion matrix saved -> {cm_path}")


if __name__ == "__main__":
    evaluate()
