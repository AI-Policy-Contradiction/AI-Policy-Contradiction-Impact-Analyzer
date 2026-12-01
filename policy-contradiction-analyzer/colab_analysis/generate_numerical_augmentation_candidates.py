import pandas as pd
import re
from pathlib import Path

# --------------------------------------------------
# 1. Load ORIGINAL training data
# --------------------------------------------------

TRAIN_PATH = Path(
    "/content/drive/MyDrive/AI_Policy_Research/"
    "data/processed/train.csv"
)

OUTPUT_DIR = Path(
    "/content/drive/MyDrive/AI_Policy_Research/"
    "results/numerical_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(TRAIN_PATH)

required_columns = {"sentence1", "sentence2", "gold_label"}

if not required_columns.issubset(train_df.columns):
    raise ValueError("Original training CSV has unexpected columns.")

# --------------------------------------------------
# 2. Define 100 controlled synthetic examples
# --------------------------------------------------

groups = {
    "time_duration": [
        ("document retention period", "days", 30, 60),
        ("supplier response period", "days", 5, 10),
        ("inspection interval", "days", 14, 21),
        ("contract notice period", "days", 15, 30),
        ("equipment maintenance interval", "months", 3, 6),
        ("employee training duration", "hours", 2, 4),
        ("incident reporting deadline", "hours", 12, 24),
        ("application processing period", "days", 7, 14),
        ("quality review period", "days", 10, 20),
        ("record storage period", "years", 2, 5),
        ("delivery preparation period", "days", 4, 8),
        ("system recovery deadline", "hours", 2, 6),
        ("audit completion period", "days", 20, 40),
        ("warranty duration", "years", 1, 3),
        ("approval response period", "days", 3, 7),
        ("safety inspection interval", "months", 6, 12),
        ("employee notification period", "days", 2, 5),
        ("document review interval", "months", 2, 4),
        ("complaint resolution deadline", "days", 8, 16),
        ("equipment testing duration", "hours", 1, 3),
    ],

    "quantity_count": [
        ("inspection samples per batch", "samples", 2, 5),
        ("copies required per document", "copies", 1, 3),
        ("safety checks per shift", "checks", 2, 4),
        ("signatures required per approval", "signatures", 1, 2),
        ("employees assigned per team", "employees", 4, 8),
        ("documents required per shipment", "documents", 3, 6),
        ("spare components per machine", "components", 2, 4),
        ("quality tests per production lot", "tests", 5, 10),
        ("labels required per container", "labels", 2, 6),
        ("reviewers required per application", "reviewers", 1, 3),
        ("safety drills per year", "drills", 2, 4),
        ("inspection points per machine", "points", 4, 8),
        ("training sessions per employee", "sessions", 1, 2),
        ("backup copies per record", "copies", 2, 3),
        ("parts required per assembly", "parts", 6, 9),
        ("measurements per inspection", "measurements", 3, 5),
        ("quality reports per month", "reports", 2, 4),
        ("technicians assigned per site", "technicians", 2, 5),
        ("approval stages per request", "stages", 3, 4),
        ("test units per batch", "units", 10, 20),
    ],

    "percentage_threshold": [
        ("inspection coverage", "percent", 80, 90),
        ("system availability", "percent", 95, 99),
        ("quality acceptance rate", "percent", 90, 98),
        ("training completion rate", "percent", 75, 85),
        ("data verification coverage", "percent", 80, 95),
        ("production accuracy rate", "percent", 92, 97),
        ("equipment efficiency target", "percent", 70, 80),
        ("document completeness rate", "percent", 85, 95),
        ("safety compliance rate", "percent", 90, 100),
        ("inspection completion rate", "percent", 80, 100),
        ("backup success rate", "percent", 95, 99),
        ("delivery accuracy rate", "percent", 96, 98),
        ("employee attendance target", "percent", 85, 90),
        ("process compliance target", "percent", 88, 96),
        ("defect-free production target", "percent", 95, 99),
        ("record verification rate", "percent", 80, 90),
        ("system test coverage", "percent", 70, 85),
        ("supplier compliance rate", "percent", 90, 95),
        ("maintenance completion rate", "percent", 85, 98),
        ("quality audit coverage", "percent", 75, 95),
    ],

    "measurement_unit": [
        ("maximum storage height", "metres", 1.2, 1.5),
        ("required clearance distance", "metres", 2.0, 3.0),
        ("minimum cable length", "metres", 5, 8),
        ("maximum equipment weight", "kilograms", 20, 30),
        ("required operating temperature", "degrees Celsius", 20, 25),
        ("maximum noise level", "decibels", 70, 80),
        ("minimum pipe diameter", "millimetres", 10, 15),
        ("maximum pallet height", "metres", 1.4, 1.8),
        ("required safety distance", "metres", 3, 5),
        ("minimum material thickness", "millimetres", 2, 4),
        ("maximum load capacity", "kilograms", 100, 150),
        ("required ventilation rate", "units per hour", 4, 8),
        ("minimum pressure setting", "bar", 2, 3),
        ("maximum surface temperature", "degrees Celsius", 60, 75),
        ("required cable spacing", "millimetres", 20, 30),
        ("minimum lifting height", "metres", 4, 6),
        ("maximum container width", "metres", 2, 2.5),
        ("required floor thickness", "millimetres", 100, 150),
        ("maximum transport speed", "kilometres per hour", 5, 10),
        ("minimum test force", "newtons", 200, 300),
    ],

    "monetary_values": [
        ("security deposit", "EUR", 100, 200),
        ("maximum purchase amount", "EUR", 500, 750),
        ("minimum reimbursement amount", "EUR", 50, 100),
        ("inspection fee", "EUR", 80, 120),
        ("contract penalty amount", "EUR", 200, 400),
        ("equipment replacement budget", "EUR", 1000, 1500),
        ("maintenance budget", "EUR", 300, 500),
        ("maximum invoice amount", "EUR", 2000, 2500),
        ("minimum advance payment", "EUR", 150, 250),
        ("transport allowance", "EUR", 40, 60),
        ("repair cost limit", "EUR", 250, 350),
        ("supplier credit amount", "EUR", 500, 800),
        ("service charge", "EUR", 30, 50),
        ("insurance excess", "EUR", 100, 150),
        ("monthly equipment budget", "EUR", 600, 900),
        ("maximum claim amount", "EUR", 1200, 1800),
        ("document processing fee", "EUR", 20, 35),
        ("delivery compensation amount", "EUR", 75, 125),
        ("quality inspection budget", "EUR", 400, 650),
        ("employee expense allowance", "EUR", 90, 140),
    ]
}

# --------------------------------------------------
# 3. Generate sentence pairs
# --------------------------------------------------

records = []

for category, examples in groups.items():

    for subject, unit, value1, value2 in examples:

        if value1 == value2:
            raise ValueError("Numerical values must differ.")

        if unit == "percent":
            value1_text = f"{value1}%"
            value2_text = f"{value2}%"

        elif unit == "EUR":
            value1_text = f"EUR {value1}"
            value2_text = f"EUR {value2}"

        else:
            value1_text = f"{value1} {unit}"
            value2_text = f"{value2} {unit}"

        sentence1 = (
            f"The required {subject} is exactly {value1_text}."
        )

        sentence2 = (
            f"The required {subject} is exactly {value2_text}."
        )

        records.append({
            "sentence1": sentence1,
            "sentence2": sentence2,
            "gold_label": "contradiction",
            "augmentation_category": category,
            "source_type": "synthetic",
            "review_status": "pending",
            "approved": False,
            "review_notes": ""
        })

candidates = pd.DataFrame(records)

# --------------------------------------------------
# 4. Automated quality checks
# --------------------------------------------------

assert len(candidates) == 100, "Expected exactly 100 examples."

assert candidates["sentence1"].notna().all()
assert candidates["sentence2"].notna().all()

assert (candidates["sentence1"] != candidates["sentence2"]).all()

assert candidates["gold_label"].eq("contradiction").all()

assert candidates[
    ["sentence1", "sentence2"]
].drop_duplicates().shape[0] == 100

assert candidates["augmentation_category"].value_counts().eq(20).all()

# Confirm that each pair differs only in its numerical value
def remove_numbers(text):
    return re.sub(
        r"\d+(?:\.\d+)?",
        "<NUMBER>",
        str(text)
    )

normalised_s1 = candidates["sentence1"].apply(remove_numbers)
normalised_s2 = candidates["sentence2"].apply(remove_numbers)

assert (normalised_s1 == normalised_s2).all(), (
    "Some pairs differ in more than their numerical values."
)

# --------------------------------------------------
# 5. Check overlap with original training pairs
# --------------------------------------------------

def normalise_pair(a, b):
    return (str(a).strip().lower(), str(b).strip().lower())

existing_pairs = set()

for _, row in train_df.iterrows():
    existing_pairs.add(
        normalise_pair(row["sentence1"], row["sentence2"])
    )
    existing_pairs.add(
        normalise_pair(row["sentence2"], row["sentence1"])
    )

duplicate_mask = candidates.apply(
    lambda row: (
        normalise_pair(row["sentence1"], row["sentence2"])
        in existing_pairs
    ),
    axis=1
)

duplicate_count = int(duplicate_mask.sum())

print("Duplicate pairs found in original training set:",
      duplicate_count)

if duplicate_count:
    candidates = candidates.loc[~duplicate_mask].copy()
    print("Removed duplicate candidates.")

# --------------------------------------------------
# 6. Save candidates for manual review
# --------------------------------------------------

candidate_path = (
    OUTPUT_DIR / "numerical_augmentation_100_candidates.csv"
)

candidates.to_csv(candidate_path, index=False)

print("\n========== E7 GENERATION REPORT ==========")
print("Generated examples:", len(records))
print("Unique candidates after duplicate check:", len(candidates))
print("\nCategory distribution:")
print(candidates["augmentation_category"].value_counts())

print("\nAutomated quality checks: PASSED")
print("Human review: PENDING")
print("\nSaved candidate file:")
print(candidate_path)

display(candidates.head(10))
