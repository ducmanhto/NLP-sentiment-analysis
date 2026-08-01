from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast, BertForSequenceClassification

from config import DATA_DIR, MODEL_NAME, MAX_LEN, BATCH_SIZE, DEVICE, MODELS_DIR, OUTPUTS_DIR
from utils import load_imdb_split, IMDbDataset, set_seed, SEED


def get_last_nonpad_tokens(text, tokenizer, max_len=MAX_LEN, num_tokens=5):
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"][0].tolist()
    pad_id = tokenizer.pad_token_id

    # Indices of non-pad tokens
    non_pad_indices = [i for i, tid in enumerate(input_ids) if tid != pad_id]
    if not non_pad_indices:
        return []

    last_indices = non_pad_indices[-num_tokens:]
    last_token_ids = [input_ids[i] for i in last_indices]
    tokens = tokenizer.convert_ids_to_tokens(last_token_ids)
    return tokens


def main(num_samples: int = 25000):
    set_seed(SEED)

    # ---------- Load test data ----------
    test_texts, test_labels = load_imdb_split(str(Path(DATA_DIR) / "test"))
    num_examples = len(test_texts)
    num_samples = min(num_samples, num_examples)

    # ---------- Load model & tokenizer ----------
    bert_model_dir = MODELS_DIR / "bert_sentiment"
    print("Loading BERT model from:", bert_model_dir)

    tokenizer = BertTokenizerFast.from_pretrained(str(bert_model_dir))
    model = BertForSequenceClassification.from_pretrained(str(bert_model_dir))
    model.to(DEVICE)
    model.eval()

    # We'll just iterate directly without DataLoader so it's easy to log per-example.
    output_path = OUTPUTS_DIR / "bert_predictions.txt"

    with output_path.open("w", encoding="utf-8") as f:
        f.write(
            "id\ttrue_label\tpred_label\tprob_neg\tprob_pos\tlast_tokens\treview_snippet\n"
        )

        for i in range(num_samples):
            text = test_texts[i]
            label = test_labels[i]

            enc = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=MAX_LEN,
                return_tensors="pt",
            )
            enc = {k: v.to(DEVICE) for k, v in enc.items()}

            with torch.inference_mode():
                outputs = model(**enc)
                probs = outputs.logits.softmax(dim=-1).cpu().numpy()[0]

            pred_label = int(probs.argmax())
            prob_neg, prob_pos = float(probs[0]), float(probs[1])

            label_name = "pos" if label == 1 else "neg"
            pred_name = "pos" if pred_label == 1 else "neg"

            last_tokens = get_last_nonpad_tokens(text, tokenizer, MAX_LEN, num_tokens=5)
            last_tokens_str = " ".join(last_tokens)

            snippet = text[:120].replace("\t", " ").replace("\n", " ")

            f.write(
                f"{i}\t{label_name}\t{pred_name}\t"
                f"{prob_neg:.4f}\t{prob_pos:.4f}\t"
                f"{last_tokens_str}\t{snippet}\n"
            )

    print(f"\nWrote {num_samples} BERT predictions to: {output_path}")


if __name__ == "__main__":
    main()