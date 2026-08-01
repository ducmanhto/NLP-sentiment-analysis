import os
import sys

current_dir_name = os.path.basename(os.getcwd())
if current_dir_name != 'source':
    print(f"Error: This script must be run from the 'source' directory.")
    print(f"You are currently in: {os.getcwd()}")
    sys.exit(1)

try:
    from baseline import main as run_baseline
    from train_bert import main as run_train_bert
    from output import main as run_output
    from compare import main as run_compare
except ImportError as e:
    print(f"An ImportError occurred. Make sure all required scripts (baseline.py, train_bert.py, etc.) are in the same directory.")
    print(f"Error details: {e}")
    sys.exit(1)

def run_full_pipeline():
    """
    Executes the entire project pipeline from start to finish.
    """

    # --- Step 1: Run the Baseline Model ---
    print("\n\n--- STEP 1: TRAINING BASELINE (TF-IDF + LOGISTIC REGRESSION) ---")
    try:
        run_baseline()
        print("\n--- Baseline training completed successfully! ---")
    except Exception as e:
        print("\n--- An error occurred during baseline training! ---")
        print(f"Error: {e}")
        sys.exit(1)

    # --- Step 2: Run the BERT Fine-Tuning ---
    print("\n\n--- STEP 2: FINE-TUNING BERT MODEL ---")
    try:
        run_train_bert()
        print("\n--- BERT fine-tuning completed successfully! ---")
    except Exception as e:
        print("\n--- An error occurred during BERT fine-tuning! ---")
        print(f"Error: {e}")
        sys.exit(1)

    # --- Step 3: Generate Detailed Output from BERT ---
    print("\n\n--- STEP 3: GENERATING DETAILED BERT PREDICTIONS ---")
    try:
        run_output()
        print("\n--- Output generation completed successfully! ---")
    except Exception as e:
        print("\n--- An error occurred during output generation! ---")
        print(f"Error: {e}")
        sys.exit(1)

    # --- Step 4: Compare the Final Results ---
    print("\n\n--- STEP 4: COMPARING MODEL RESULTS ---")
    try:
        run_compare()
        print("\n--- Comparison completed successfully! ---")
    except Exception as e:
        print("\n--- An error occurred during model comparison! ---")
        print(f"Error: {e}")
        sys.exit(1)

    print("\n======================================================")
    print("  PROJECT PIPELINE COMPLETED SUCCESSFULLY!")
    print("======================================================")


if __name__ == "__main__":
    run_full_pipeline()