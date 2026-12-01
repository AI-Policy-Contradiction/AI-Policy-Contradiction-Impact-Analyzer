
"""
RoBERTa explainability using Integrated Gradients.

Uses a saved local checkpoint. Does not train the model.
Reports predictions, probabilities, and token-level attributions.

Important:
- Attributions are model explanations, not proof of legal reasoning.
- This script does not access the final test set.
"""

import argparse
import json
from pathlib import Path

import torch
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models" / "roberta_balanced_sampling"
OUTPUT_DIR = PROJECT_DIR / "results" / "explainability"

LABELS = [
    "contradiction",
    "different context",
    "inconsistent",
    "neutral",
]


def load_model():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Saved model directory not found: {MODEL_DIR}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    if model.config.num_labels != len(LABELS):
        raise ValueError(
            f"Expected {len(LABELS)} classes but checkpoint has "
            f"{model.config.num_labels}."
        )

    return tokenizer, model, device


def integrated_gradients(
    tokenizer,
    model,
    device,
    sentence1,
    sentence2,
    steps=32,
    max_length=256,
):
    """
    Approximate Integrated Gradients using Gauss-Legendre quadrature.

    Baseline: replace ordinary input tokens with the tokenizer's mask-token
    embedding while preserving special-token embeddings. The attention mask
    is held fixed along the embedding path.

    Attribution scores are model-relative estimates, not proof of reasoning.
    """
    if steps < 2:
        raise ValueError("steps must be at least 2.")

    if tokenizer.mask_token_id is None:
        raise ValueError("Tokenizer does not provide a mask token.")

    encoded = tokenizer(
        sentence1,
        sentence2,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        return_special_tokens_mask=True,
    )

    special_mask = encoded.pop("special_tokens_mask")[0].tolist()
    model_inputs = {
        key: value.to(device)
        for key, value in encoded.items()
        if key in ("input_ids", "attention_mask", "token_type_ids")
    }

    input_ids = model_inputs["input_ids"]
    attention_mask = model_inputs.get("attention_mask")
    embedding_layer = model.get_input_embeddings()

    input_embeddings = embedding_layer(input_ids).detach()
    baseline_ids = torch.full_like(input_ids, tokenizer.mask_token_id)
    baseline_embeddings = embedding_layer(baseline_ids).detach()

    special_tensor = torch.tensor(
        special_mask, device=device, dtype=torch.bool
    ).unsqueeze(0).unsqueeze(-1)

    baseline_embeddings = torch.where(
        special_tensor, input_embeddings, baseline_embeddings
    )

    difference = input_embeddings - baseline_embeddings

    model_kwargs = {}
    if attention_mask is not None:
        model_kwargs["attention_mask"] = attention_mask
    if "token_type_ids" in model_inputs:
        model_kwargs["token_type_ids"] = model_inputs["token_type_ids"]

    model.eval()
    with torch.no_grad():
        original_outputs = model(
            inputs_embeds=input_embeddings,
            **model_kwargs,
        )
        probabilities = torch.softmax(original_outputs.logits, dim=-1)[0]
        predicted_index = int(torch.argmax(probabilities).item())

    # Gauss-Legendre nodes and weights mapped from [-1, 1] to [0, 1].
    import numpy as np

    nodes, weights = np.polynomial.legendre.leggauss(steps)
    alphas = (nodes + 1.0) / 2.0
    weights = weights / 2.0

    weighted_gradient_sum = torch.zeros_like(input_embeddings)

    for alpha, weight in zip(alphas, weights):
        interpolated = (
            baseline_embeddings + float(alpha) * difference
        ).detach().requires_grad_(True)

        model.zero_grad(set_to_none=True)
        outputs = model(
            inputs_embeds=interpolated,
            **model_kwargs,
        )
        target_score = outputs.logits[0, predicted_index]

        gradients = torch.autograd.grad(
            target_score,
            interpolated,
            retain_graph=False,
            create_graph=False,
        )[0]

        weighted_gradient_sum += float(weight) * gradients.detach()

    attributions = (
        difference * weighted_gradient_sum
    ).sum(dim=-1)[0]

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    token_rows = []

    for index, (token, score) in enumerate(
        zip(tokens, attributions.detach().cpu().tolist())
    ):
        if special_mask[index]:
            continue

        token_id = int(input_ids[0, index].item())
        if token_id in {
            tokenizer.pad_token_id,
            tokenizer.mask_token_id,
        }:
            continue

        token_rows.append({
            "token": token,
            "attribution": float(score),
            "absolute_attribution": abs(float(score)),
            "position": index,
        })

    sep_token = tokenizer.sep_token
    sep_positions = [
        i for i, token in enumerate(tokens) if token == sep_token
    ]

    if len(sep_positions) >= 2:
        sentence1_end = sep_positions[0]
        sentence2_start = sep_positions[1] + 1
    else:
        raise RuntimeError(
            "Could not identify sentence boundaries in the tokenized pair."
        )

    sentence1_rows = [
        row for row in token_rows if row["position"] < sentence1_end
    ]
    sentence2_rows = [
        row for row in token_rows if row["position"] >= sentence2_start
    ]

    return {
        "sentence1": sentence1,
        "sentence2": sentence2,
        "predicted_label": LABELS[predicted_index],
        "confidence": float(probabilities[predicted_index].item()),
        "probabilities": {
            LABELS[i]: float(probabilities[i].item())
            for i in range(len(LABELS))
        },
        "integrated_gradients_steps": steps,
        "baseline": "mask-token embeddings; special-token embeddings preserved",
        "integration": "Gauss-Legendre quadrature",
        "sentence1_attributions": sentence1_rows,
        "sentence2_attributions": sentence2_rows,
        "method_note": (
            "Signed Integrated Gradients approximations relative to a "
            "mask-token embedding baseline. The attention mask is fixed. "
            "Attributions are not proof of causal or legal reasoning."
        ),
    }

def print_top_tokens(rows, title, top_k=10):
    print(f"\n{title}")
    print("-" * len(title))

    if not rows:
        print("No token attributions available.")
        return

    ranked = sorted(
        rows,
        key=lambda row: row["absolute_attribution"],
        reverse=True,
    )[:top_k]

    for row in ranked:
        print(
            f'{row["token"]:>18} '
            f'score={row["attribution"]:+.6f}'
        )


def explain_and_save(sentence1, sentence2, steps=32, top_k=10):
    tokenizer, model, device = load_model()

    explanation = integrated_gradients(
        tokenizer=tokenizer,
        model=model,
        device=device,
        sentence1=sentence1,
        sentence2=sentence2,
        steps=steps,
    )

    print("Predicted relationship:", explanation["predicted_label"])
    print(f'Confidence: {explanation["confidence"]:.4f}')

    print("\nClass probabilities:")
    for label, probability in explanation["probabilities"].items():
        print(f"  {label}: {probability:.4f}")

    print_top_tokens(
        explanation["sentence1_attributions"],
        "Sentence 1 — most influential tokens",
        top_k,
    )
    print_top_tokens(
        explanation["sentence2_attributions"],
        "Sentence 2 — most influential tokens",
        top_k,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "latest_explanation.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(explanation, file, indent=2, ensure_ascii=False)

    print("\nExplanation saved to:", output_path)
    print("Final test set accessed: NO")
    print("Training started: NO")

    return explanation


def main():
    parser = argparse.ArgumentParser(
        description="Explain a RoBERTa policy-pair prediction."
    )
    parser.add_argument("--sentence1", required=True)
    parser.add_argument("--sentence2", required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    explain_and_save(
        args.sentence1,
        args.sentence2,
        steps=args.steps,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
