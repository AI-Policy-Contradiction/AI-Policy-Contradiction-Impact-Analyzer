# Update your existing GitHub repository

## 1. Extract ZIP **into the existing inner project folder**

In Windows Explorer, open:

`C:\Users\ASHWINI\Downloads\policy-contradiction-analyzer\policy-contradiction-analyzer`

Extract the **contents** of `AI_Policy_GitHub_Update.zip` into this directory (not an additional nested folder). Choose to replace `src\explain.py` only after checking your local version is the old placeholder. Do not replace any other existing files or delete the original folders.

## 2. Preview the changes in PowerShell

```powershell
cd "C:\Users\ASHWINI\Downloads\policy-contradiction-analyzer\policy-contradiction-analyzer"
git status --short
git diff -- src/explain.py
```

## 3. Stage only the new research materials

```powershell
git add src/explain.py src/policy_explanation.py src/semantic_comparison.py src/train_transformer_roberta.py src/train_transformer_roberta_weighted_loss.py src/train_transformer_roberta_e7.py src/train_transformer_roberta_e8.py
git add colab_analysis notebooks/04_colab_research_archive.ipynb experiments requirements-colab.txt COLAB_RECOVERY.md GITHUB_UPDATE_INSTRUCTIONS.md
git status --short
```

The CSV under `experiments/` contains **labels and probabilities only**, not original policy sentence text. The private backup containing full sentence pairs must not be committed without checking dataset license and sharing permissions.

## 4. Commit and push

```powershell
git commit -m "Recover Colab RoBERTa experiments and validation evidence"
git push origin main
```

## 5. Verify

Refresh the GitHub repository and confirm you see `experiments/e5`, `experiments/e7`, `experiments/e8`, `colab_analysis`, and `notebooks/04_colab_research_archive.ipynb`.

Do NOT run `git add .` or commit `training_data.zip`, raw data, the reserved test set, or any `model.safetensors`. The separate `AI_Policy_Private_Research_Backup.zip` is for your own research archive, not GitHub.
