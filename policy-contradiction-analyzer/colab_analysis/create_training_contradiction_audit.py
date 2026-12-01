import pandas as pd
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE = Path("/content/drive/MyDrive/AI_Policy_Research")

INPUT = (
    BASE / "results/contradiction_pattern_audit/"
    "training_contradiction_pattern_audit.csv"
)

OUTPUT_DIR = BASE / "results/contradiction_pattern_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "training_145_contradictions_manual_audit.xlsx"


# --------------------------------------------------
# 2. LOAD TRAINING CONTRADICTIONS
# --------------------------------------------------

df = pd.read_csv(INPUT)

df = df[
    df["gold_label"].astype(str).str.strip().str.lower()
    == "contradiction"
].copy()

print("Contradiction examples found:", len(df))


# --------------------------------------------------
# 3. CREATE REVIEW COLUMNS
# --------------------------------------------------

audit = df[
    ["sentence1", "sentence2", "gold_label", "screening_categories"]
].copy()

audit.insert(0, "audit_id", range(1, len(audit) + 1))

audit["difference_type"] = ""
audit["directly_incompatible"] = ""
audit["scope_or_detail_difference"] = ""
audit["context_needed"] = ""
audit["reviewer_decision"] = "Pending"
audit["reviewer_notes"] = ""


# --------------------------------------------------
# 4. SAVE EXCEL WORKBOOK
# --------------------------------------------------

with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
    audit.to_excel(
        writer,
        sheet_name="Manual Audit",
        index=False
    )

    summary = pd.DataFrame({
        "Review Instructions": [
            "Review the two sentences together.",
            "Do not automatically assume the original label is incorrect.",
            "Use the screening categories only as clues.",
            "Record whether the statements are directly incompatible.",
            "Record whether the difference is mainly scope or additional detail.",
            "Use context_needed if the surrounding policy is required.",
            "Do not modify the original training dataset.",
            "Leave uncertain examples as Pending until reviewed."
        ]
    })

    summary.to_excel(
        writer,
        sheet_name="Instructions",
        index=False
    )


# --------------------------------------------------
# 5. FORMAT WORKBOOK
# --------------------------------------------------

wb = load_workbook(OUTPUT)
ws = wb["Manual Audit"]

ws.freeze_panes = "C2"
ws.auto_filter.ref = ws.dimensions
ws.row_dimensions[1].height = 35

for cell in ws[1]:
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill(
        start_color="244062",
        end_color="244062",
        fill_type="solid"
    )
    cell.alignment = Alignment(
        horizontal="center",
        vertical="center",
        wrap_text=True
    )

# Set readable column widths
widths = {
    "A": 10,
    "B": 65,
    "C": 65,
    "D": 18,
    "E": 42,
    "F": 28,
    "G": 22,
    "H": 24,
    "I": 22,
    "J": 55,
    "K": 45,
    "L": 45
}

for col, width in widths.items():
    ws.column_dimensions[col].width = width

# Wrap long sentence text
for row in ws.iter_rows(min_row=2):
    for cell in row:
        cell.alignment = Alignment(
            vertical="top",
            wrap_text=True
        )

# Dropdown for reviewer decisions
decision_dropdown = DataValidation(
    type="list",
    formula1='"Pending,Confirmed contradiction,Inconsistent,Different context,Neutral,Unclear"',
    allow_blank=False
)

ws.add_data_validation(decision_dropdown)
decision_dropdown.add(f"I2:I{ws.max_row}")

# Dropdown for direct incompatibility
compatibility_dropdown = DataValidation(
    type="list",
    formula1='"Yes,No,Uncertain"',
    allow_blank=True
)

ws.add_data_validation(compatibility_dropdown)
compatibility_dropdown.add(f"F2:F{ws.max_row}")

# Dropdown for scope/detail difference
scope_dropdown = DataValidation(
    type="list",
    formula1='"Yes,No,Uncertain"',
    allow_blank=True
)

ws.add_data_validation(scope_dropdown)
scope_dropdown.add(f"G2:G{ws.max_row}")

# Instructions sheet formatting
instructions = wb["Instructions"]
instructions.column_dimensions["A"].width = 110

for cell in instructions["A"]:
    cell.alignment = Alignment(
        vertical="top",
        wrap_text=True
    )

wb.save(OUTPUT)

print("\nAUDIT WORKBOOK CREATED")
print("Total examples:", len(audit))
print("File:", OUTPUT)
print("Original training CSV was not modified.")