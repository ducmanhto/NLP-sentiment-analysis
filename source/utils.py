from pathlib import Path
from typing import List, Tuple

import numpy as np
import random
import torch
from torch.utils.data import Dataset

from config import SEED, RESULTS_DIR


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_imdb_split(split_dir: str) -> Tuple[List[str], List[int]]:
    """
    Load texts and labels from aclImdb/{train|test}/pos,neg.

    Args:
        split_dir: path to 'train' or 'test' directory.

    Returns:
        texts: list of review texts.
        labels: list of integer labels (1=positive, 0=negative).
    """
    split_dir = Path(split_dir)
    texts: List[str] = []
    labels: List[int] = []

    for label_name, label_id in [("pos", 1), ("neg", 0)]:
        dir_path = split_dir / label_name
        for fname in dir_path.glob("*.txt"):
            with fname.open(encoding="utf-8") as f:
                text = f.read().strip()
            texts.append(text)
            labels.append(label_id)

    return texts, labels


def get_or_create_train_val_split(
    num_examples: int,
    val_ratio: float = 0.1,
    seed: int = SEED,
    results_dir: Path = RESULTS_DIR,
):
    """
    Create or load a train/validation split.

    Saves indices to results/train_val_split.npz so all scripts
    share the same split.

    Returns:
        train_idx: np.ndarray of training indices
        val_idx: np.ndarray of validation indices
    """
    split_path = results_dir / "train_val_split.npz"

    if split_path.exists():
        data = np.load(split_path)
        train_idx = data["train_idx"]
        val_idx = data["val_idx"]
        return train_idx, val_idx

    rng = np.random.default_rng(seed)
    indices = np.arange(num_examples)
    rng.shuffle(indices)

    n_train = int((1.0 - val_ratio) * num_examples)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    np.savez(split_path, train_idx=train_idx, val_idx=val_idx)
    return train_idx, val_idx


class IMDbDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int):
        assert len(texts) == len(labels)
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        return item