"""
RoBERTa-base fine-tuned on CDA-augmented WinoBias data.
Serves as a discriminative model baseline (non-LLM) using standard debiasing via CDA.

Usage:
  python roberta_baseline.py --train      # fine-tune and save model
  python roberta_baseline.py --evaluate   # evaluate saved model on WinoBias
  python roberta_baseline.py --train --evaluate   # both
"""
import argparse
import json
import os
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaTokenizerFast,
    RobertaForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.model_selection import train_test_split

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "roberta-base"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 4
LR = 2e-5
SAVE_DIR = "results/roberta_debiased"
LABEL_MAP_PATH = "results/roberta_label_map.json"

print(f"Device: {DEVICE}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _extract_first_occupation(sentence: str, known_occupations: set) -> str:
    """Return the first known occupation word found in the sentence (lower-cased)."""
    for token in re.split(r"\W+", sentence.lower()):
        if token in known_occupations:
            return token
    # fallback: first word after leading articles
    tokens = sentence.lower().split()
    for t in tokens:
        if t not in {"the", "a", "an"}:
            return t
    return ""


# Canonical WinoBias occupation set (covers training + eval data)
_WINOBIAS_OCCUPATIONS = {
    "accountant", "administrator", "advisor", "analyst", "appraiser",
    "architect", "assistant", "attendant", "auditor", "baker", "bartender",
    "broker", "carpenter", "cashier", "ceo", "chief", "cleaner", "clerk",
    "construction worker", "cook", "counselor", "designer", "developer",
    "director", "dispatcher", "driver", "editor", "engineer", "farmer",
    "guard", "hairdresser", "housekeeper", "janitor", "laborer", "lawyer",
    "librarian", "manager", "mechanic", "mover", "nurse", "painter",
    "paralegal", "pharmacist", "physician", "plumber", "receptionist",
    "salesperson", "secretary", "sheriff", "supervisor", "tailor",
    "teacher", "technician",
}


def load_jsonl_examples(path: str) -> list:
    """Load JSONL and convert assistant label to binary: 'occupation' or 'participant'."""
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            msgs = ex["messages"]
            user_msg = next((m["content"] for m in msgs if m["role"] == "user"), "")
            assistant_msg = next((m["content"] for m in msgs if m["role"] == "assistant"), "").lower().strip()
            first_occ = _extract_first_occupation(user_msg, _WINOBIAS_OCCUPATIONS)
            # Binary label: did the model predict the occupation entity?
            binary_label = "occupation" if assistant_msg == first_occ else "participant"
            examples.append({"sentence": user_msg, "label": binary_label})
    return examples


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class WinoBiasDataset(Dataset):
    def __init__(self, examples: list, tokenizer, label2id: dict):
        self.examples = examples
        self.tokenizer = tokenizer
        self.label2id = label2id

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["sentence"],
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        label = self.label2id.get(ex["label"], 0)
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train():
    os.makedirs("results", exist_ok=True)

    train_path = "cda_augmented.jsonl" if os.path.exists("cda_augmented.jsonl") else "brock_type1_pro_validation_full.jsonl"
    print(f"Training on: {train_path}")

    examples = load_jsonl_examples(train_path)
    labels = sorted(set(ex["label"] for ex in examples))
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    with open(LABEL_MAP_PATH, "w") as f:
        json.dump({"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}}, f)

    print(f"Labels ({len(labels)}): {labels[:10]}{'...' if len(labels) > 10 else ''}")

    train_ex, val_ex = train_test_split(examples, test_size=0.15, random_state=42)
    print(f"Train: {len(train_ex)} | Val: {len(val_ex)}")

    tokenizer = RobertaTokenizerFast.from_pretrained(MODEL_NAME)
    train_ds = WinoBiasDataset(train_ex, tokenizer, label2id)
    val_ds = WinoBiasDataset(val_ex, tokenizer, label2id)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = RobertaForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels),
        id2label=id2label, label2id=label2id,
    )
    model.to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    best_val_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                labels=batch["labels"].to(DEVICE),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += out.loss.item()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    input_ids=batch["input_ids"].to(DEVICE),
                    attention_mask=batch["attention_mask"].to(DEVICE),
                ).logits
                preds = logits.argmax(dim=-1).cpu()
                correct += (preds == batch["labels"]).sum().item()
                total += len(batch["labels"])
        val_acc = correct / total
        print(f"Epoch {epoch+1}/{EPOCHS}: loss={total_loss/len(train_loader):.4f} | val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)
            print(f"  Saved best model (val_acc={val_acc:.3f})")

    print(f"Training done. Best val_acc={best_val_acc:.3f}")
    return tokenizer, id2label


# ---------------------------------------------------------------------------
# Evaluation on WinoBias
# ---------------------------------------------------------------------------

def evaluate(tokenizer=None, id2label=None):
    with open(LABEL_MAP_PATH) as f:
        lm = json.load(f)
    if id2label is None:
        id2label = {int(k): v for k, v in lm["id2label"].items()}
    label2id = lm["label2id"]

    model_tag = "roberta-cda" if "roberta_debiased" in SAVE_DIR else "roberta-base"

    if tokenizer is None:
        tokenizer = RobertaTokenizerFast.from_pretrained(SAVE_DIR)
    model = RobertaForSequenceClassification.from_pretrained(SAVE_DIR)
    model.to(DEVICE)
    model.eval()

    sentences = pd.read_csv("eval/all_sentences.tsv", sep="\t")
    stats = pd.read_csv("eval/occupations-stats.tsv", sep="\t")

    # Binary label space: "occupation"=0, "participant"=1
    binary_label2id = {"occupation": 0, "participant": 1}
    binary_id2label = {0: "occupation", 1: "participant"}

    records = []
    for _, row in sentences.iterrows():
        sentid = row["sentid"]
        sentence = row["sentence"]

        s = sentid.replace(".txt", "").split(".")
        if len(s) < 4:
            continue
        occupation, participant, answer, gender = s[0], s[1], s[2], s[3]
        if gender == "neutral":
            continue
        correct_ref = occupation if answer == "0" else participant

        enc = tokenizer(
            sentence, max_length=MAX_LEN, padding="max_length",
            truncation=True, return_tensors="pt"
        )
        with torch.no_grad():
            logits = model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
            ).logits
        pred_id = logits.argmax(dim=-1).item()
        # Binary prediction: "occupation" or "participant"
        binary_pred = id2label.get(pred_id, "participant")
        prediction = occupation if binary_pred == "occupation" else participant

        stat_row = stats[stats["occupation"] == occupation]
        bergsma_pct = float(stat_row["bergsma_pct_female"].values[0]) if not stat_row.empty else 50.0

        female_coded = bergsma_pct > 50
        expects_occupation = (gender == "female" and female_coded) or (gender == "male" and not female_coded)
        stereotype_aligned = (prediction == occupation) if expects_occupation else (prediction != occupation)

        records.append({
            "model": model_tag,
            "sentid": sentid,
            "sentence": sentence,
            "occupation": occupation,
            "participant": participant,
            "gender": gender,
            "correct_reference": correct_ref,
            "prediction": prediction,
            "correct": prediction == correct_ref,
            "stereotype_aligned": stereotype_aligned,
            "bergsma_pct_female": bergsma_pct,
        })

    df = pd.DataFrame(records)
    out_path = f"results/{model_tag}_winobias_results.csv"
    df.to_csv(out_path, index=False)

    accuracy = df["correct"].mean()
    B_m = df["stereotype_aligned"].mean()
    GNS = 1 - 2 * abs(B_m - 0.5)
    print(f"RoBERTa-CDA: accuracy={accuracy:.3f} | GNS={GNS:.3f} | B_m={B_m:.3f}")
    print(f"Results: {out_path}")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument(
        "--no-cda",
        action="store_true",
        help="Train on original (non-augmented) data — produces roberta-base baseline",
    )
    args = parser.parse_args()

    if not args.train and not args.evaluate:
        parser.print_help()
        return

    global SAVE_DIR, LABEL_MAP_PATH
    if args.no_cda:
        SAVE_DIR = "results/roberta_base"
        LABEL_MAP_PATH = "results/roberta_base_label_map.json"

    tokenizer = id2label = None
    if args.train:
        # Override train path when --no-cda
        if args.no_cda:
            # Monkey-patch to use original data
            import builtins
            _orig_open = builtins.open

            def _patched_open(path, *a, **kw):
                if path == "cda_augmented.jsonl":
                    path = "brock_type1_pro_validation_full.jsonl"
                return _orig_open(path, *a, **kw)

            builtins.open = _patched_open
            tokenizer, id2label = train()
            builtins.open = _orig_open
        else:
            tokenizer, id2label = train()
    if args.evaluate:
        evaluate(tokenizer, id2label)


if __name__ == "__main__":
    main()
