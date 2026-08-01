import json
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import joblib

from config import DATA_DIR, RESULTS_DIR, MODELS_DIR, SEED
from utils import load_imdb_split, get_or_create_train_val_split, set_seed


def main():
    set_seed(SEED)

    # ---------- Load data ----------
    train_texts, train_labels = load_imdb_split(str(Path(DATA_DIR) / "train"))
    test_texts, test_labels = load_imdb_split(str(Path(DATA_DIR) / "test"))

    num_train = len(train_texts)
    train_idx, val_idx = get_or_create_train_val_split(num_train, val_ratio=0.1)

    # Apply indices
    train_texts_split = [train_texts[i] for i in train_idx]
    train_labels_split = [train_labels[i] for i in train_idx]
    val_texts = [train_texts[i] for i in val_idx]
    val_labels = [train_labels[i] for i in val_idx]

    # ---------- TF–IDF + Logistic Regression ----------
    print("Fitting TF–IDF vectorizer on training data...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        stop_words="english",
    )

    X_train = tfidf_vectorizer.fit_transform(train_texts_split)
    X_val = tfidf_vectorizer.transform(val_texts)
    X_test = tfidf_vectorizer.transform(test_texts)

    print("Training Logistic Regression baseline...")
    logreg = LogisticRegression(
        max_iter=1000,
        n_jobs=-1,
    )
    logreg.fit(X_train, train_labels_split)

    # Validation
    val_preds = logreg.predict(X_val)
    val_acc = accuracy_score(val_labels, val_preds)
    val_f1 = f1_score(val_labels, val_preds, average="binary")

    # Test
    test_preds = logreg.predict(X_test)
    test_acc = accuracy_score(test_labels, test_preds)
    test_f1 = f1_score(test_labels, test_preds, average="binary")

    # Majority-class baseline
    majority_label = Counter(train_labels_split).most_common(1)[0][0]
    maj_acc = sum(1 for y in test_labels if y == majority_label) / len(test_labels)

    print("\n=== Baseline: TF–IDF + Logistic Regression ===")
    print(f"Validation Accuracy: {val_acc:.4f}, F1: {val_f1:.4f}")
    print(f"Test      Accuracy: {test_acc:.4f}, F1: {test_f1:.4f}")
    print(f"Majority-class Test Accuracy (reference): {maj_acc:.4f}")

    # ---------- Save model, vectorizer, and metrics ----------
    baseline_model_path = MODELS_DIR / "baseline_logreg.joblib"
    vectorizer_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    metrics_path = RESULTS_DIR / "baseline_metrics.json"

    joblib.dump({"model": logreg, "vectorizer": tfidf_vectorizer}, baseline_model_path)
    joblib.dump(tfidf_vectorizer, vectorizer_path)

    metrics = {
        "val_accuracy": val_acc,
        "val_f1": val_f1,
        "test_accuracy": test_acc,
        "test_f1": test_f1,
        "majority_test_accuracy": maj_acc,
    }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved baseline model to: {baseline_model_path}")
    print(f"Saved TF–IDF vectorizer to: {vectorizer_path}")
    print(f"Saved baseline metrics to: {metrics_path}")


if __name__ == "__main__":
    main()