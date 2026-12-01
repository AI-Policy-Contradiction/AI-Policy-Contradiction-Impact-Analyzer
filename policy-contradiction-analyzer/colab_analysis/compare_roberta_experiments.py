import os
import pandas as pd
import numpy as np

ROOT = "/content/drive/MyDrive/AI_Policy_Research"

E5_PATH = os.path.join(
    ROOT,
    "results",
    "roberta_balanced_sampling",
    "validation_predictions.csv"
)

E7_PATH = os.path.join(
    ROOT,
    "results",
    "roberta_e7_numerical_augmentation",
    "validation_predictions.csv"
)

E8_PATH = os.path.join(
    ROOT,
    "results",
    "roberta_e8_class_weighted",
    "validation_predictions.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "results",
    "three_model_comparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load predictions
e5 = pd.read_csv(E5_PATH)
e7 = pd.read_csv(E7_PATH)
e8 = pd.read_csv(E8_PATH)

# Verify identical validation examples and ordering
for name, df in [("E5", e5), ("E7", e7), ("E8", e8)]:
    if len(df) != 321:
        raise ValueError(f"{name} has {len(df)} rows, expected 321.")

    required = [
        "sentence1",
        "sentence2",
        "gold_label",
        "predicted_label"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"{name} missing columns: {missing}")

    if df[required[:3]].isna().any().any():
        raise ValueError(f"{name} contains missing validation values.")

if not (
    e5[["sentence1", "sentence2", "gold_label"]].reset_index(drop=True)
    .equals(
        e7[["sentence1", "sentence2", "gold_label"]].reset_index(drop=True)
    )
    and
    e5[["sentence1", "sentence2", "gold_label"]].reset_index(drop=True)
    .equals(
        e8[["sentence1", "sentence2", "gold_label"]].reset_index(drop=True)
    )
):
    raise ValueError(
        "Validation rows or ordering differ between experiments."
    )

# Build comparison
audit = e5[
    ["sentence1", "sentence2", "gold_label"]
].copy()

audit["E5_prediction"] = e5["predicted_label"]
audit["E7_prediction"] = e7["predicted_label"]
audit["E8_prediction"] = e8["predicted_label"]

audit["E5_correct"] = (
    audit["E5_prediction"] == audit["gold_label"]
)

audit["E7_correct"] = (
    audit["E7_prediction"] == audit["gold_label"]
)

audit["E8_correct"] = (
    audit["E8_prediction"] == audit["gold_label"]
)

# Restrict detailed audit to actual contradictions
contradictions = audit[
    audit["gold_label"] == "contradiction"
].copy()

contradictions["all_three_correct"] = (
    contradictions["E5_correct"]
    & contradictions["E7_correct"]
    & contradictions["E8_correct"]
)

contradictions["all_three_wrong"] = (
    ~contradictions["E5_correct"]
    & ~contradictions["E7_correct"]
    & ~contradictions["E8_correct"]
)

print("CONTRADICTION AUDIT")
print("=" * 60)

print("Actual contradictions:", len(contradictions))

for model in ["E5", "E7", "E8"]:
    correct = contradictions[f"{model}_correct"].sum()

    print(
        f"{model}: {correct}/{len(contradictions)} "
        f"correct | Recall: {correct / len(contradictions):.4f}"
    )

print(
    "\nAll three correct:",
    contradictions["all_three_correct"].sum()
)

print(
    "All three wrong:",
    contradictions["all_three_wrong"].sum()
)

# Show model agreement
def prediction_pattern(row):

    predictions = [
        row["E5_prediction"],
        row["E7_prediction"],
        row["E8_prediction"]
    ]

    if predictions[0] == predictions[1] == predictions[2]:
        return "All three agree"

    if len(set(predictions)) == 2:
        return "Two models agree"

    return "All three disagree"


contradictions["prediction_pattern"] = contradictions.apply(
    prediction_pattern,
    axis=1
)

# Save all contradiction cases
contradiction_path = os.path.join(
    OUTPUT_DIR,
    "e5_e7_e8_contradiction_audit.csv"
)

contradictions.to_csv(
    contradiction_path,
    index=False
)

# Save complete validation comparison
full_path = os.path.join(
    OUTPUT_DIR,
    "e5_e7_e8_full_validation_comparison.csv"
)

audit.to_csv(
    full_path,
    index=False
)

print("\nPrediction agreement:")
print(
    contradictions["prediction_pattern"].value_counts()
)

print("\nSaved files:")
print(contradiction_path)
print(full_path)

print("\nDetailed contradiction predictions:")
print(
    contradictions[
        [
            "gold_label",
            "E5_prediction",
            "E7_prediction",
            "E8_prediction",
            "prediction_pattern"
        ]
    ].to_string(index=False)
)
