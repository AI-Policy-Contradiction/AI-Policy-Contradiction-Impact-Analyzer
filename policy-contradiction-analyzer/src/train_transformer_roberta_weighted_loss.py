import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "FacebookAI/roberta-base"
SEED = 42
MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

TRAIN_PATH = PROJECT_ROOT / "data/processed/train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data/processed/validation.csv"

MODEL_DIR = PROJECT_ROOT / "models/roberta_weighted_loss"
RESULTS_DIR = PROJECT_ROOT / "results/roberta_weighted_loss"

LABELS = [
    "contradiction",
    "different context",
    "inconsistent",
    "neutral",
]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}
NUM_LABELS = len(LABELS)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_label(value):
    text = str(value).strip().lower().replace("_", " ")
    text = " ".join(text.split())

    aliases = {
        "contradiction": "contradiction",
        "different context": "different context",
        "different contexts": "different context",
        "inconsistent": "inconsistent",
        "neutral": "neutral",
    }

    if text in aliases:
        return aliases[text]

    raise ValueError(
        f"Unrecognized label {value!r}. "
        f"Expected one of: {LABELS}"
    )


def find_column(df, candidates, purpose):
    for name in candidates:
        if name in df.columns:
            return name

    raise ValueError(
        f"Could not find the {purpose} column. "
        f"Available columns: {list(df.columns)}"
    )


def load_data(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    df = pd.read_csv(path)

    col1 = find_column(
        df, ["sentence1", "sentence_1", "text1"], "first sentence"
    )
    col2 = find_column(
        df, ["sentence2", "sentence_2", "text2"], "second sentence"
    )
    label_col = find_column(
        df, ["label", "gold_label", "label_name", "target"], "label"
    )

    df = df[[col1, col2, label_col]].copy()
    df.columns = ["sentence1", "sentence2", "label"]
    df = df.dropna().reset_index(drop=True)

    # Use the existing four-class order. Numeric labels are accepted
    # only when they are already encoded as 0, 1, 2, 3 in this order.
    if pd.api.types.is_numeric_dtype(df["label"]):
        numeric = df["label"].astype(int)
        if not set(numeric.unique()).issubset(set(range(NUM_LABELS))):
            raise ValueError(
                f"Unexpected numeric labels in {path}: "
                f"{sorted(numeric.unique().tolist())}"
            )
        df["label_id"] = numeric
        df["label_name"] = df["label_id"].map(ID2LABEL)
    else:
        df["label_name"] = df["label"].map(normalize_label)
        df["label_id"] = df["label_name"].map(LABEL2ID)

    df["sentence1"] = df["sentence1"].astype(str)
    df["sentence2"] = df["sentence2"].astype(str)

    return df


class PairDataset(Dataset):
    def __init__(self, dataframe, tokenizer):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        encoded = self.tokenizer(
            str(row["sentence1"]),
            str(row["sentence2"]),
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        item = {
            key: value.squeeze(0)
            for key, value in encoded.items()
        }
        item["labels"] = torch.tensor(
            int(row["label_id"]), dtype=torch.long
        )
        return item


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device)
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key != "labels"
            }

            logits = model(**inputs).logits
            loss = criterion(logits, labels)
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)

            total_loss += loss.item() * labels.size(0)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_probabilities.extend(probabilities.cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(NUM_LABELS)),
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(NUM_LABELS)),
        average="weighted",
        zero_division=0,
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "labels": all_labels,
        "predictions": all_predictions,
        "probabilities": np.asarray(all_probabilities),
    }


def main():
    set_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading training and validation data only...")
    train_df = load_data(TRAIN_PATH)
    val_df = load_data(VALIDATION_PATH)

    print(f"Training examples: {len(train_df)}")
    print(f"Validation examples: {len(val_df)}")
    print("Final test set will not be loaded or accessed.")

    # Verify all labels follow the same intended mapping.
    print("\nTraining label counts:")
    print(
        train_df["label_name"]
        .value_counts()
        .reindex(LABELS, fill_value=0)
        .to_string()
    )

    train_counts = (
        train_df["label_id"]
        .value_counts()
        .reindex(range(NUM_LABELS), fill_value=0)
        .sort_index()
    )

    if (train_counts == 0).any():
        raise ValueError(
            "At least one class is absent from training data: "
            f"{train_counts.to_dict()}"
        )

    # Inverse-frequency class weights for weighted cross-entropy.
    # This experiment uses normal shuffled batches, NOT a sampler.
    class_weights = (
        len(train_df) / (NUM_LABELS * train_counts.to_numpy())
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"\nDevice: {device}")
    print("Class weights:")
    for i, label in ID2LABEL.items():
        print(f"  {label}: {class_weights[i]:.4f}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.to(device)

    train_dataset = PairDataset(train_df, tokenizer)
    val_dataset = PairDataset(val_df, tokenizer)

    # Key difference from the balanced-sampling experiment:
    # ordinary shuffled batches instead of WeightedRandomSampler.
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    weights_tensor = torch.tensor(
        class_weights, dtype=torch.float, device=device
    )
    criterion = torch.nn.CrossEntropyLoss(weight=weights_tensor)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_macro_f1 = -1.0
    history = []

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            labels = batch["labels"].to(device)
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key != "labels"
            }

            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs).logits
            loss = criterion(logits, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_result = evaluate(
            model, val_loader, criterion, device
        )

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_result["loss"],
            "validation_accuracy": val_result["accuracy"],
            "validation_macro_f1": val_result["macro_f1"],
            "validation_weighted_f1": val_result["weighted_f1"],
        }
        history.append(record)

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
            f"\n  Train loss: {train_loss:.4f}"
            f"\n  Validation loss: {val_result['loss']:.4f}"
            f"\n  Validation accuracy: "
            f"{val_result['accuracy']:.4f}"
            f"\n  Validation macro-F1: "
            f"{val_result['macro_f1']:.4f}"
            f"\n  Validation weighted-F1: "
            f"{val_result['weighted_f1']:.4f}"
        )

        # Keep checkpoint selection criterion consistent with
        # the existing RoBERTa experiment: validation macro-F1.
        if val_result["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_result["macro_f1"]

            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

            report = classification_report(
                val_result["labels"],
                val_result["predictions"],
                labels=list(range(NUM_LABELS)),
                target_names=LABELS,
                output_dict=True,
                zero_division=0,
            )

            metrics = {
                "model_name": MODEL_NAME,
                "experiment": "roberta_weighted_loss",
                "seed": SEED,
                "max_length": MAX_LENGTH,
                "batch_size": BATCH_SIZE,
                "epochs_configured": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "warmup_ratio": WARMUP_RATIO,
                "best_epoch": epoch + 1,
                "selection_metric": "validation_macro_f1",
                "validation_loss": val_result["loss"],
                "validation_accuracy": val_result["accuracy"],
                "validation_macro_f1": val_result["macro_f1"],
                "validation_weighted_f1": val_result["weighted_f1"],
                "class_weights": {
                    ID2LABEL[i]: float(class_weights[i])
                    for i in range(NUM_LABELS)
                },
                "classification_report": report,
                "confusion_matrix": confusion_matrix(
                    val_result["labels"],
                    val_result["predictions"],
                    labels=list(range(NUM_LABELS)),
                ).tolist(),
                "label_order": LABELS,
                "test_set_used": False,
            }

            with open(
                RESULTS_DIR / "metrics.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(metrics, f, indent=2)

            pred_df = val_df[
                ["sentence1", "sentence2", "label_name"]
            ].copy()
            pred_df = pred_df.rename(
                columns={"label_name": "gold_label"}
            )
            pred_df["predicted_label"] = [
                ID2LABEL[p]
                for p in val_result["predictions"]
            ]

            for i, label in ID2LABEL.items():
                safe_name = label.replace(" ", "_")
                pred_df[f"prob_{safe_name}"] = (
                    val_result["probabilities"][:, i]
                )

            pred_df.to_csv(
                RESULTS_DIR / "validation_predictions.csv",
                index=False,
            )

            print("  Saved new best checkpoint and validation results.")

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "training_history.csv",
            index=False,
        )

    print("\nExperiment complete.")
    print(f"Model: {MODEL_DIR}")
    print(f"Results: {RESULTS_DIR}")
    print("The final test set was not accessed.")
    print("Compare these results with roberta_balanced_sampling.")


if __name__ == "__main__":
    main()
