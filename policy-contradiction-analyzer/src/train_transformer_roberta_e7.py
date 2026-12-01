import os
from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# EXPERIMENT 7: RoBERTa-base + numerical augmentation
# Training: augmented training set only
# Validation: original validation set
# Final test: NOT USED
# ============================================================

MODEL_NAME = "FacebookAI/roberta-base"
SEED = 42
MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

PROJECT_DIR = Path(__file__).resolve().parents[1]

DRIVE_BACKUP = Path("/content/drive/MyDrive/AI_Policy_Research")

TRAIN_PATH = str(
    DRIVE_BACKUP / "data/processed/train_augmented_e7.csv"
)

VALIDATION_PATH = str(
    DRIVE_BACKUP / "data/processed/validation.csv"
)

MODEL_DIR = str(
    DRIVE_BACKUP / "models/roberta_e7_numerical_augmentation"
)

RESULTS_DIR = str(
    DRIVE_BACKUP / "results/roberta_e7_numerical_augmentation"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

LABELS = [
    "contradiction",
    "different context",
    "inconsistent",
    "neutral",
]

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ------------------------------------------------------------
# Load training and validation data only
# ------------------------------------------------------------

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")

if not os.path.exists(VALIDATION_PATH):
    raise FileNotFoundError(
        f"Validation file not found: {VALIDATION_PATH}"
    )

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VALIDATION_PATH)

required_columns = {"sentence1", "sentence2", "gold_label"}

for name, frame in [
    ("training", train_df),
    ("validation", val_df),
]:
    missing = required_columns - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name} data is missing columns: {missing}"
        )

    unknown = (
        set(frame["gold_label"].dropna().unique()) - set(LABELS)
    )

    if unknown:
        raise ValueError(
            f"Unexpected labels in {name} data: {unknown}"
        )

if len(train_df) != 2985:
    raise ValueError(
        f"Expected 2985 augmented training rows, found {len(train_df)}"
    )

if len(val_df) != 321:
    raise ValueError(
        f"Expected 321 validation rows, found {len(val_df)}"
    )

print("\nTraining shape:", train_df.shape)
print("Validation shape:", val_df.shape)

print("\nTraining label distribution:")
print(train_df["gold_label"].value_counts().reindex(LABELS))

# ------------------------------------------------------------
# Tokenizer and model
# ------------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    label2id=LABEL2ID,
    id2label=ID2LABEL,
)

model.to(device)

# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

class SentencePairDataset(Dataset):

    def __init__(self, frame, tokenizer):

        self.sentence1 = (
            frame["sentence1"].fillna("").astype(str).tolist()
        )

        self.sentence2 = (
            frame["sentence2"].fillna("").astype(str).tolist()
        )

        self.labels = [
            LABEL2ID[label]
            for label in frame["gold_label"].tolist()
        ]

        self.encodings = tokenizer(
            self.sentence1,
            self.sentence2,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        item = {
            key: value[idx]
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[idx],
            dtype=torch.long,
        )

        return item


train_dataset = SentencePairDataset(train_df, tokenizer)
val_dataset = SentencePairDataset(val_df, tokenizer)

# ------------------------------------------------------------
# Balanced sampling
# ------------------------------------------------------------

train_labels = np.array(train_dataset.labels)

class_counts = np.bincount(
    train_labels,
    minlength=len(LABELS),
)

if np.any(class_counts == 0):
    raise ValueError(
        "At least one class is absent from training data."
    )

sample_weights = 1.0 / class_counts[train_labels]

generator = torch.Generator()
generator.manual_seed(SEED)

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(
        sample_weights,
        dtype=torch.double,
    ),
    num_samples=len(sample_weights),
    replacement=True,
    generator=generator,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# ------------------------------------------------------------
# Optimizer and learning-rate schedule
# ------------------------------------------------------------

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

total_steps = len(train_loader) * EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)


def lr_lambda(current_step):

    if current_step < warmup_steps and warmup_steps > 0:
        return float(current_step + 1) / float(warmup_steps)

    remaining = total_steps - current_step
    decay_steps = max(1, total_steps - warmup_steps)

    return max(
        0.0,
        float(remaining) / float(decay_steps),
    )


scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda,
)

# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

def evaluate(model, loader):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():

        for batch in loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            batch_size = batch["labels"].size(0)

            total_loss += outputs.loss.item() * batch_size
            total_examples += batch_size

            probabilities = torch.softmax(
                outputs.logits,
                dim=1,
            )

            predictions = outputs.logits.argmax(dim=1)

            all_labels.extend(
                batch["labels"].cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_predictions)

    return {
        "loss": total_loss / total_examples,

        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "weighted_f1": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        ),

        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": np.asarray(all_probabilities),
    }


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------

best_macro_f1 = -1.0
best_epoch = None
history = []

print("\nStarting Experiment 7 training...")
print("Training examples:", len(train_df))
print("Validation examples:", len(val_df))

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0
    total_train_examples = 0

    for batch in train_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        optimizer.step()
        scheduler.step()

        batch_size = batch["labels"].size(0)

        total_train_loss += loss.item() * batch_size
        total_train_examples += batch_size

    train_loss = (
        total_train_loss / total_train_examples
    )

    val_metrics = evaluate(model, val_loader)

    record = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_metrics["loss"],
        "accuracy": val_metrics["accuracy"],
        "macro_f1": val_metrics["macro_f1"],
        "weighted_f1": val_metrics["weighted_f1"],
    }

    history.append(record)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Val loss: {val_metrics['loss']:.4f} | "
        f"Accuracy: {val_metrics['accuracy']:.4f} | "
        f"Macro-F1: {val_metrics['macro_f1']:.4f} | "
        f"Weighted-F1: {val_metrics['weighted_f1']:.4f}"
    )

    # Select checkpoint using validation Macro-F1
    if val_metrics["macro_f1"] > best_macro_f1:

        best_macro_f1 = val_metrics["macro_f1"]
        best_epoch = epoch + 1

        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)

        best_metrics = {
            key: float(val_metrics[key])
            for key in [
                "loss",
                "accuracy",
                "macro_f1",
                "weighted_f1",
            ]
        }

        print("  Saved new best E7 checkpoint.")

# ------------------------------------------------------------
# Reload best checkpoint
# ------------------------------------------------------------

del model

if torch.cuda.is_available():
    torch.cuda.empty_cache()

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)

final_metrics = evaluate(model, val_loader)

y_true = final_metrics["y_true"]
y_pred = final_metrics["y_pred"]

print("\n========== EXPERIMENT 7: BEST CHECKPOINT ==========")

print("Best epoch:", best_epoch)

print(f"Accuracy:    {final_metrics['accuracy']:.4f}")
print(f"Macro-F1:    {final_metrics['macro_f1']:.4f}")
print(f"Weighted-F1: {final_metrics['weighted_f1']:.4f}")

print("\nClassification report:")

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(LABELS))),
    target_names=LABELS,
    digits=4,
    zero_division=0,
)

print(report)

print("Confusion matrix (rows=actual, columns=predicted):")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(LABELS))),
)

print(cm)

# ------------------------------------------------------------
# Save training history
# ------------------------------------------------------------

pd.DataFrame(history).to_csv(
    os.path.join(RESULTS_DIR, "training_history.csv"),
    index=False,
)

# ------------------------------------------------------------
# Save validation predictions and probabilities
# ------------------------------------------------------------

predictions_df = val_df.copy()

predictions_df["predicted_label"] = [
    ID2LABEL[int(i)]
    for i in y_pred
]

for i, label in enumerate(LABELS):

    predictions_df[
        f"prob_{label.replace(' ', '_')}"
    ] = final_metrics["probabilities"][:, i]

predictions_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "validation_predictions.csv",
    ),
    index=False,
)

# ------------------------------------------------------------
# Save experiment metrics
# ------------------------------------------------------------

summary = {
    "experiment": "Experiment 7 - RoBERTa numerical augmentation",
    "model_name": MODEL_NAME,
    "seed": SEED,
    "max_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "epochs_configured": EPOCHS,
    "best_epoch_by_validation_macro_f1": best_epoch,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "warmup_ratio": WARMUP_RATIO,
    "sampling": "WeightedRandomSampler with replacement",
    "loss": "Unweighted CrossEntropyLoss",
    "training_data": "train_augmented_e7.csv",
    "training_examples": len(train_df),
    "validation_data": "validation.csv",
    "validation_examples": len(val_df),
    "accuracy": float(final_metrics["accuracy"]),
    "macro_f1": float(final_metrics["macro_f1"]),
    "weighted_f1": float(final_metrics["weighted_f1"]),
    "classification_report": classification_report(
        y_true,
        y_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    ),
    "confusion_matrix": cm.tolist(),
    "final_test_used": False,
}

with open(
    os.path.join(RESULTS_DIR, "metrics.json"),
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=2,
    )

print("\nSaved model:", MODEL_DIR)

print(
    "Saved metrics:",
    os.path.join(RESULTS_DIR, "metrics.json"),
)

print(
    "Saved history:",
    os.path.join(RESULTS_DIR, "training_history.csv"),
)

print(
    "Saved predictions:",
    os.path.join(RESULTS_DIR, "validation_predictions.csv"),
)

print("\nExperiment 7 complete. Final test set was not used.")