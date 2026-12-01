# ============================================================
# E8: ROBERTA WITH CLASS-WEIGHTED LOSS
# Original training dataset
# Validation-based model selection
# Final test set remains untouched
# ============================================================


# 1. IMPORTS

import os
import json
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    f1_score
)

from tqdm.auto import tqdm


# ============================================================
# 2. CONFIGURATION
# ============================================================

SEED = 42

MODEL_NAME = "FacebookAI/roberta-base"

MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

LABELS = [
    "contradiction",
    "different context",
    "inconsistent",
    "neutral"
]

NUM_LABELS = len(LABELS)

LABEL2ID = {
    label: index
    for index, label in enumerate(LABELS)
}

ID2LABEL = {
    index: label
    for index, label in enumerate(LABELS)
}


# VERIFIED GOOGLE DRIVE PATHS

ROOT = "/content/drive/MyDrive/AI_Policy_Research"

TRAIN_PATH = os.path.join(
    ROOT,
    "data",
    "processed",
    "train.csv"
)

VAL_PATH = os.path.join(
    ROOT,
    "data",
    "processed",
    "validation.csv"
)

MODEL_DIR = os.path.join(
    ROOT,
    "models",
    "roberta_e8_class_weighted"
)

RESULTS_DIR = os.path.join(
    ROOT,
    "results",
    "roberta_e8_class_weighted"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 3. CHECK GOOGLE DRIVE AND GPU
# ============================================================

if not os.path.exists("/content/drive/MyDrive"):
    raise RuntimeError(
        "Google Drive is not mounted. Mount Drive before running."
    )

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(
        f"Training file not found: {TRAIN_PATH}"
    )

if not os.path.exists(VAL_PATH):
    raise FileNotFoundError(
        f"Validation file not found: {VAL_PATH}"
    )

if not torch.cuda.is_available():
    raise RuntimeError(
        "GPU is not available. Select Tesla T4 under "
        "Runtime > Change runtime type."
    )

device = torch.device("cuda")

print("GPU available:", torch.cuda.is_available())
print("Device:", device)
print("GPU name:", torch.cuda.get_device_name(0))


# ============================================================
# 4. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# 5. LOAD ORIGINAL TRAINING AND VALIDATION DATA
# ============================================================

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

required_columns = [
    "sentence1",
    "sentence2",
    "gold_label"
]

for column in required_columns:

    if column not in train_df.columns:
        raise ValueError(
            f"Missing training column: {column}"
        )

    if column not in val_df.columns:
        raise ValueError(
            f"Missing validation column: {column}"
        )

train_df = train_df[required_columns].copy()
val_df = val_df[required_columns].copy()

train_df = train_df.dropna().reset_index(drop=True)
val_df = val_df.dropna().reset_index(drop=True)

train_df["gold_label"] = (
    train_df["gold_label"].astype(str).str.strip().str.lower()
)

val_df["gold_label"] = (
    val_df["gold_label"].astype(str).str.strip().str.lower()
)

unknown_train = set(train_df["gold_label"].unique()) - set(LABELS)
unknown_val = set(val_df["gold_label"].unique()) - set(LABELS)

if unknown_train or unknown_val:
    raise ValueError(
        f"Unexpected labels. Training: {unknown_train}; "
        f"Validation: {unknown_val}"
    )

train_df["label_id"] = train_df["gold_label"].map(LABEL2ID)
val_df["label_id"] = val_df["gold_label"].map(LABEL2ID)

print("\nDATASET VERIFICATION")
print("----------------------------")
print("Training examples:", len(train_df))
print("Validation examples:", len(val_df))

if len(train_df) != 2885 or len(val_df) != 321:
    raise ValueError(
        "Dataset sizes differ from the verified E8 split. "
        "Check the files before training."
    )

print("\nTraining label distribution:")
print(train_df["gold_label"].value_counts())

print("\nValidation label distribution:")
print(val_df["gold_label"].value_counts())

print("\nUsing original train.csv, NOT train_augmented_e7.csv.")


# ============================================================
# 6. CALCULATE CLASS WEIGHTS
# ============================================================

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_LABELS),
    y=train_df["label_id"].values
)

class_weights = torch.tensor(
    class_weights_array,
    dtype=torch.float
).to(device)

print("\nCLASS WEIGHTS")
print("----------------------------")

for label, weight in zip(LABELS, class_weights_array):
    print(f"{label}: {weight:.4f}")


# ============================================================
# 7. LOAD TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("\nTokenizer loaded successfully.")


# ============================================================
# 8. DATASET CLASS
# ============================================================

class PolicyDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length):

        self.dataframe = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        sentence1 = str(row["sentence1"])
        sentence2 = str(row["sentence2"])

        encoding = self.tokenizer(
            sentence1,
            sentence2,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                int(row["label_id"]),
                dtype=torch.long
            )
        }


train_dataset = PolicyDataset(
    train_df,
    tokenizer,
    MAX_LENGTH
)

val_dataset = PolicyDataset(
    val_df,
    tokenizer,
    MAX_LENGTH
)


# ============================================================
# 9. DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nDataLoaders created successfully.")


# ============================================================
# 10. LOAD ROBERTA MODEL
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=ID2LABEL,
    label2id=LABEL2ID
)

model.to(device)

print("\nRoBERTa model loaded successfully.")


# ============================================================
# 11. OPTIMIZER, SCHEDULER AND LOSS
# ============================================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

total_steps = len(train_loader) * EPOCHS

warmup_steps = int(
    total_steps * WARMUP_RATIO
)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

criterion = torch.nn.CrossEntropyLoss(
    weight=class_weights
)

print("\nOptimizer and scheduler configured.")
print("Total training steps:", total_steps)
print("Warmup steps:", warmup_steps)


# ============================================================
# 12. VALIDATION FUNCTION
# ============================================================

def evaluate_model(model, dataloader):

    model.eval()

    total_loss = 0.0

    all_predictions = []
    all_actuals = []
    all_probabilities = []

    with torch.no_grad():

        for batch in tqdm(
            dataloader,
            desc="Validating",
            leave=False
        ):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = criterion(
                outputs.logits,
                labels
            )

            total_loss += loss.item()

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_actuals.extend(
                labels.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    avg_loss = total_loss / len(dataloader)

    accuracy = accuracy_score(
        all_actuals,
        all_predictions
    )

    macro_f1 = f1_score(
        all_actuals,
        all_predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        all_actuals,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "actuals": all_actuals,
        "predictions": all_predictions,
        "probabilities": all_probabilities
    }


# ============================================================
# 13. TRAINING LOOP
# ============================================================

history = []

best_macro_f1 = -1.0
best_epoch = 0
best_metrics = None

for epoch in range(EPOCHS):

    print("\n" + "=" * 60)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 60)

    model.train()

    total_train_loss = 0.0

    progress_bar = tqdm(
        train_loader,
        desc="Training"
    )

    for batch in progress_bar:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        loss = criterion(
            outputs.logits,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()
        scheduler.step()

        total_train_loss += loss.item()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    avg_train_loss = (
        total_train_loss / len(train_loader)
    )

    val_metrics = evaluate_model(
        model,
        val_loader
    )

    print(f"\nTraining loss: {avg_train_loss:.4f}")
    print(f"Validation loss: {val_metrics['loss']:.4f}")
    print(f"Validation accuracy: {val_metrics['accuracy']:.4f}")
    print(f"Validation macro-F1: {val_metrics['macro_f1']:.4f}")
    print(f"Validation weighted-F1: {val_metrics['weighted_f1']:.4f}")

    history.append({
        "epoch": epoch + 1,
        "training_loss": avg_train_loss,
        "validation_loss": val_metrics["loss"],
        "validation_accuracy": val_metrics["accuracy"],
        "validation_macro_f1": val_metrics["macro_f1"],
        "validation_weighted_f1": val_metrics["weighted_f1"]
    })

    # Select checkpoint using validation macro-F1
    if val_metrics["macro_f1"] > best_macro_f1:

        best_macro_f1 = val_metrics["macro_f1"]
        best_epoch = epoch + 1
        best_metrics = val_metrics.copy()

        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)

        print("\nBest model checkpoint saved.")

    print(
        f"Best validation macro-F1 so far: "
        f"{best_macro_f1:.4f}"
    )


# ============================================================
# 14. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(history)

history_path = os.path.join(
    RESULTS_DIR,
    "training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False
)

print("\nTraining history saved:", history_path)


# ============================================================
# 15. BEST VALIDATION RESULTS
# ============================================================

print("\n" + "=" * 60)
print("E8 BEST VALIDATION RESULTS")
print("=" * 60)

print("Best epoch:", best_epoch)
print(f"Accuracy: {best_metrics['accuracy']:.4f}")
print(f"Macro-F1: {best_metrics['macro_f1']:.4f}")
print(f"Weighted-F1: {best_metrics['weighted_f1']:.4f}")


# ============================================================
# 16. CLASSIFICATION REPORT
# ============================================================

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        best_metrics["actuals"],
        best_metrics["predictions"],
        labels=list(range(NUM_LABELS)),
        target_names=LABELS,
        zero_division=0
    )
)


# ============================================================
# 17. CONFUSION MATRIX
# ============================================================

print("\nCONFUSION MATRIX")

cm = confusion_matrix(
    best_metrics["actuals"],
    best_metrics["predictions"],
    labels=list(range(NUM_LABELS))
)

print(cm)


# ============================================================
# 18. SAVE VALIDATION PREDICTIONS
# ============================================================

predictions_df = val_df[
    ["sentence1", "sentence2", "gold_label"]
].copy()

predictions_df["predicted_label"] = [
    ID2LABEL[int(prediction)]
    for prediction in best_metrics["predictions"]
]

probabilities = np.array(
    best_metrics["probabilities"]
)

for index, label in enumerate(LABELS):

    column_name = (
        "prob_" + label.replace(" ", "_")
    )

    predictions_df[column_name] = probabilities[:, index]

predictions_path = os.path.join(
    RESULTS_DIR,
    "validation_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

print("\nValidation predictions saved:", predictions_path)


# ============================================================
# 19. SAVE CONFUSION MATRIX
# ============================================================

cm_df = pd.DataFrame(
    cm,
    index=LABELS,
    columns=LABELS
)

cm_path = os.path.join(
    RESULTS_DIR,
    "confusion_matrix.csv"
)

cm_df.to_csv(cm_path)

print("Confusion matrix saved:", cm_path)


# ============================================================
# 20. SAVE METRICS
# ============================================================

metrics = {
    "experiment": "E8_RoBERTa_Class_Weighted",
    "model": MODEL_NAME,
    "seed": SEED,
    "max_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "warmup_ratio": WARMUP_RATIO,
    "training_examples": len(train_df),
    "validation_examples": len(val_df),
    "best_epoch": best_epoch,
    "accuracy": float(best_metrics["accuracy"]),
    "macro_f1": float(best_metrics["macro_f1"]),
    "weighted_f1": float(best_metrics["weighted_f1"]),
    "class_weights": {
        label: float(weight)
        for label, weight in zip(
            LABELS,
            class_weights_array
        )
    },
    "confusion_matrix": cm.tolist()
}

metrics_path = os.path.join(
    RESULTS_DIR,
    "metrics.json"
)

with open(metrics_path, "w") as file:

    json.dump(
        metrics,
        file,
        indent=4
    )

print("\nMetrics saved:", metrics_path)


# ============================================================
# 21. COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("E8 TRAINING COMPLETED")
print("=" * 60)

print("Best epoch:", best_epoch)
print(f"Best validation macro-F1: {best_macro_f1:.4f}")

print("\nMODEL DIRECTORY:")
print(MODEL_DIR)

print("\nRESULTS DIRECTORY:")
print(RESULTS_DIR)

print("\nSAVED FILES:")
print("- Best RoBERTa model")
print("- Tokenizer")
print("- training_history.csv")
print("- validation_predictions.csv")
print("- confusion_matrix.csv")
print("- metrics.json")

print("\nFinal test set was NOT loaded or evaluated.")
