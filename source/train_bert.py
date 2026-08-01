import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, f1_score

from config import (
    DATA_DIR,
    MODEL_NAME,
    MAX_LEN,
    BATCH_SIZE,
    EPOCHS,
    LR,
    SEED,
    DEVICE,
    RESULTS_DIR,
    MODELS_DIR,
)
from utils import load_imdb_split, get_or_create_train_val_split, IMDbDataset, set_seed


def train_one_epoch(model, dataloader, optimizer, scheduler=None, device=DEVICE):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(**batch)
        loss = outputs.loss
        logits = outputs.logits

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        batch_size = batch["input_ids"].size(0)
        total_loss += loss.item() * batch_size

        preds = logits.argmax(dim=-1)
        total_correct += (preds == batch["labels"]).sum().item()
        total_examples += batch_size

    avg_loss = total_loss / total_examples
    avg_acc = total_correct / total_examples
    return avg_loss, avg_acc


def eval_model_with_f1(model, dataloader, device=DEVICE):
    model.eval()
    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_examples = 0

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            labels = batch["labels"].tolist()
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss
            logits = outputs.logits

            batch_size = logits.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

            preds = logits.argmax(dim=-1).cpu().tolist()

            all_labels.extend(labels)
            all_preds.extend(preds)

    avg_loss = total_loss / total_examples
    avg_acc = accuracy_score(all_labels, all_preds)
    avg_f1 = f1_score(all_labels, all_preds, average="binary")
    return avg_loss, avg_acc, avg_f1


def main():
    set_seed(SEED)
    print("Using device:", DEVICE)

    # ---------- Load data ----------
    train_texts, train_labels = load_imdb_split(str(Path(DATA_DIR) / "train"))
    test_texts, test_labels = load_imdb_split(str(Path(DATA_DIR) / "test"))

    num_train = len(train_texts)
    train_idx, val_idx = get_or_create_train_val_split(num_train, val_ratio=0.1)

    train_texts_split = [train_texts[i] for i in train_idx]
    train_labels_split = [train_labels[i] for i in train_idx]
    val_texts = [train_texts[i] for i in val_idx]
    val_labels = [train_labels[i] for i in val_idx]

    # ---------- Tokenizer & datasets ----------
    print("Loading tokenizer and BERT model...")
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(DEVICE)

    train_dataset = IMDbDataset(train_texts_split, train_labels_split, tokenizer, MAX_LEN)
    val_dataset = IMDbDataset(val_texts, val_labels, tokenizer, MAX_LEN)
    test_dataset = IMDbDataset(test_texts, test_labels, tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # ---------- Optimizer & scheduler ----------
    optimizer = AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    # ---------- Training loop ----------
    best_val_acc = 0.0
    bert_model_dir = MODELS_DIR / "bert_sentiment"
    print("\nStarting BERT training...")

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scheduler)
        val_loss, val_acc, val_f1 = eval_model_with_f1(model, val_loader)

        print(f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f}")
        print(f"Val   loss: {val_loss:.4f} | Val acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"New best validation accuracy: {best_val_acc:.4f}")
            model.save_pretrained(str(bert_model_dir))
            tokenizer.save_pretrained(str(bert_model_dir))

    print(f"\nBest validation accuracy achieved by BERT: {best_val_acc:.4f}")

    # ---------- Final test evaluation ----------
    print("\nLoading best BERT model from:", bert_model_dir)
    best_model = BertForSequenceClassification.from_pretrained(str(bert_model_dir))
    best_model.to(DEVICE)

    test_loss, test_acc, test_f1 = eval_model_with_f1(best_model, test_loader)
    print("\n=== BERT Test Results ===")
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f} | Test F1: {test_f1:.4f}")

    # ---------- Save metrics ----------
    metrics_path = RESULTS_DIR / "bert_metrics.json"
    metrics = {
        "best_val_accuracy": best_val_acc,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "test_f1": float(test_f1),
    }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved BERT metrics to: {metrics_path}")
    print(f"Saved best BERT model to: {bert_model_dir}")


if __name__ == "__main__":
    main()