import sys
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from feature_extraction import CLASSES, USE_LBP, build_dataset


def main():
    """Evaluate the saved SVM model on features/test or a custom dataset folder."""
    model = joblib.load("svm_model.joblib")

    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
        X, y = build_dataset(data_dir, use_lbp=USE_LBP)
    else:
        X = np.load("features/X_test.npy").astype(np.float32, copy=False)
        y = np.load("features/y_test.npy")

    y_pred = model.predict(X)
    accuracy = accuracy_score(y, y_pred)

    print(f"Evaluated on {len(y)} samples")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(y, y_pred, target_names=CLASSES, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y, y_pred))


if __name__ == "__main__":
    main()
