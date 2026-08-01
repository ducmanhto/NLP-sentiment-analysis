from pathlib import Path
import torch

# Global configuration

# CHANGE this to point to your local IMDB dataset(you can see directory as in out github). The dataset will be 1 level above from the source code directory.
DATA_DIR = "../aclImdb"

MODEL_NAME = "bert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
SEED = 42

# Where to store results, models, and outputs (created automatically)
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")

for d in [RESULTS_DIR, MODELS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")