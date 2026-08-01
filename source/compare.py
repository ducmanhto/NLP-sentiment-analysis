import json
from pathlib import Path

from config import RESULTS_DIR


def load_metrics(path: Path):
    if not path.exists():
        print(f"WARNING: metrics file not found: {path}")
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    baseline_path = RESULTS_DIR / "baseline_metrics.json"
    bert_path = RESULTS_DIR / "bert_metrics.json"

    baseline = load_metrics(baseline_path)
    bert = load_metrics(bert_path)

    if baseline is None or bert is None:
        print("Missing metrics; run baseline_logreg.py and train_bert.py first.")
        return

    print("=== Model Comparison ===\n")
    print("Baseline: TF–IDF + Logistic Regression")
    print(f"  Val Accuracy:  {baseline['val_accuracy']:.4f}")
    print(f"  Val F1:        {baseline['val_f1']:.4f}")
    print(f"  Test Accuracy: {baseline['test_accuracy']:.4f}")
    print(f"  Test F1:       {baseline['test_f1']:.4f}")
    print(f"  Majority Test Accuracy (ref): {baseline['majority_test_accuracy']:.4f}\n")

    print("BERT: Fine-tuned bert-base-uncased")
    print(f"  Best Val Accuracy: {bert['best_val_accuracy']:.4f}")
    print(f"  Test Accuracy:     {bert['test_accuracy']:.4f}")
    print(f"  Test F1:           {bert['test_f1']:.4f}")

    # Also write to a comparison text file for the report
    comparison_path = RESULTS_DIR / "comparison.txt"
    with comparison_path.open("w", encoding="utf-8") as f:
        f.write("=== Model Comparison ===\n\n")
        f.write("Baseline: TF–IDF + Logistic Regression\n")
        f.write(f"  Val Accuracy:  {baseline['val_accuracy']:.4f}\n")
        f.write(f"  Val F1:        {baseline['val_f1']:.4f}\n")
        f.write(f"  Test Accuracy: {baseline['test_accuracy']:.4f}\n")
        f.write(f"  Test F1:       {baseline['test_f1']:.4f}\n")
        f.write(
            f"  Majority Test Accuracy (ref): {baseline['majority_test_accuracy']:.4f}\n\n"
        )

        f.write("BERT: Fine-tuned bert-base-uncased\n")
        f.write(f"  Best Val Accuracy: {bert['best_val_accuracy']:.4f}\n")
        f.write(f"  Test Accuracy:     {bert['test_accuracy']:.4f}\n")
        f.write(f"  Test F1:           {bert['test_f1']:.4f}\n")

    print(f"\nSaved comparison summary to: {comparison_path}")


if __name__ == "__main__":
    main()