# Google Colab research recovery — 1 December 2026

This is an **additive update for the existing repository**, not a replacement of the project. The former `src/explain.py` placeholder is the only existing source file this release replaces. Review that file before merging.

Recovered from the user's historical Colab notebook and authenticated Google Drive folders:
- Python scripts for RoBERTa E5, E7, E8, class-weighted training, semantic comparison, explanation and audits.
- Output-cleared Colab notebook to preserve code without publicizing original executed outputs.
- Verified validation metrics, checkpoint configuration JSON, training history, and label-only model predictions.
- Sentence-level outputs and complete executed notebook are preserved separately in the **private research backup ZIP**, not included here.

## Research integrity

- E5, E7, and E8 checkpoint `config.json` files identify `model_type: roberta`.
- Accuracy/macro-F1/weighted-F1 were recalculated from the recovered 321-row validation CSVs and matched the Drive metrics JSON for each experiment.
- These are **validation** metrics, NOT final test results. Final test set of 802 examples must remain unused until freeze.
- E5 has highest recovered overall validation accuracy, while E7 improves contradiction recall. No result establishes an 85% accuracy achievement.
- Recovered explainability scripts are code artifacts; SHAP output folder was empty and explanation faithfulness has not been verified.
- Recovered scripts may contain Colab paths and are not guaranteed to run locally; they have only undergone Python syntax verification, not re-training.
- Dependencies are not pinned to exact historical versions.

## Checkpoints remain in Google Drive

- E5: https://drive.google.com/drive/folders/1KG2LitaWPxBP6_i_9E3bNzlj74zxd7Lb
- E7: https://drive.google.com/drive/folders/1wH6mIxiFPsWnzRRaM5OJUYnlNjWvH17X
- E8: https://drive.google.com/drive/folders/1za_s5MZKsdtmgKxZ_EH6icYxXW-ZV6uW

Each folder includes ~499 MB `model.safetensors`; do not commit these large weights to ordinary Git.

## GitHub upload

Follow `GITHUB_UPDATE_INSTRUCTIONS.md` at repository root.
