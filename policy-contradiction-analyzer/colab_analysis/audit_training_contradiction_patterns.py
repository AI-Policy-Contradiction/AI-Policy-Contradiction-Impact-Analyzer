import pandas as pd
import re
from pathlib import Path

# --------------------------------------------------
# 1. LOAD ORIGINAL TRAINING DATA
# --------------------------------------------------

TRAIN_PATH = (
    "/content/drive/MyDrive/AI_Policy_Research/"
    "data/processed/train.csv"
)

OUTPUT_DIR = Path(
    "/content/drive/MyDrive/AI_Policy_Research/"
    "results/contradiction_pattern_audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(TRAIN_PATH)

print("Training dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Normalize labels for filtering
df["gold_label_normalized"] = (
    df["gold_label"].astype(str).str.strip().str.lower()
)

contradictions = df[
    df["gold_label_normalized"] == "contradiction"
].copy()

print("\nTotal training examples:", len(df))
print("Training contradictions:", len(contradictions))


# --------------------------------------------------
# 2. DEFINE PATTERN CATEGORIES
# These are screening keywords, NOT verified labels.
# --------------------------------------------------

patterns = {
    "time_duration": [
        r"\b\d+\s*(?:hours?|hrs?|days?|weeks?|months?|years?)\b",
        r"\b(?:within|at least|more than|less than|before|after)\b"
    ],

    "quantity_or_threshold": [
        r"\b\d+\s*(?:pieces?|items?|units?|persons?|employees?)\b",
        r"\b(?:minimum|maximum|at least|not more than|no less than)\b"
    ],

    "percentage_or_probability": [
        r"\b\d+(?:\.\d+)?\s*%",
        r"\b(?:percentage|proportion|rate|ratio)\b"
    ],

    "measurement_units": [
        r"\b\d+(?:\.\d+)?\s*(?:mm|cm|m|km|kg|g|mg|°c|celsius)\b"
    ],

    "exceptions_and_conditions": [
        r"\b(?:unless|except|exception|only if|provided that|where possible)\b",
        r"\b(?:if necessary|if applicable|subject to|in case of)\b"
    ],

    "mandatory_vs_optional": [
        r"\b(?:must|shall|required|mandatory|obligatory)\b",
        r"\b(?:may|might|optional|where possible|if necessary)\b"
    ],

    "standards_and_regulations": [
        r"\b(?:ISO|DIN|EN|IEC|VDA|IATF|Regulation|Directive|Article|Art\.)\b"
    ],

    "omissions_and_additional_requirements": [
        r"\b(?:and|or|also|additionally|furthermore|including|excluding)\b"
    ]
}


# --------------------------------------------------
# 3. SEARCH BOTH SENTENCES
# --------------------------------------------------

def find_categories(row):
    text = (
        str(row["sentence1"]) + " " +
        str(row["sentence2"])
    )

    matched = []

    for category, regex_list in patterns.items():
        for pattern in regex_list:
            if re.search(pattern, text, flags=re.IGNORECASE):
                matched.append(category)
                break

    return "; ".join(matched) if matched else "no_pattern_match"


contradictions["screening_categories"] = contradictions.apply(
    find_categories, axis=1
)


# --------------------------------------------------
# 4. SAVE RESULTS
# --------------------------------------------------

output_path = OUTPUT_DIR / "training_contradiction_pattern_audit.csv"

contradictions.to_csv(output_path, index=False)

print("\nPattern screening completed.")
print("Saved to:", output_path)


# --------------------------------------------------
# 5. DISPLAY CATEGORY COUNTS
# --------------------------------------------------

category_counts = {}

for category in patterns:
    category_counts[category] = contradictions[
        contradictions["screening_categories"].str.contains(
            category, regex=False
        )
    ].shape[0]

summary = pd.DataFrame(
    list(category_counts.items()),
    columns=["Pattern Category", "Matching Examples"]
)

print("\nCATEGORY SUMMARY")
display(summary)


# --------------------------------------------------
# 6. DISPLAY EXAMPLES FOR MANUAL INSPECTION
# --------------------------------------------------

print("\nFIRST 20 TRAINING CONTRADICTION EXAMPLES")

display(
    contradictions[
        [
            "sentence1",
            "sentence2",
            "gold_label",
            "screening_categories"
        ]
    ].head(20)
)