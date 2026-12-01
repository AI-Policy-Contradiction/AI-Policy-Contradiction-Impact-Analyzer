"""Policy-level explanation layer. No training or test-set access."""

import re
from difflib import SequenceMatcher


from semantic_comparison import compare_policy_language
LABEL_DESCRIPTIONS = {
    "contradiction": "The statements may express incompatible claims.",
    "different context": (
        "The statements may concern different contexts or conditions."
    ),
    "inconsistent": (
        "The statements may differ in a way that is not fully compatible."
    ),
    "neutral": (
        "The model does not identify a contradiction or inconsistency."
    ),
}


def _merge_attribution_spans(
    text,
    token_rows,
    offsets,
    sequence_ids,
    sequence_number,
    top_k=5,
    min_gap=3,
):
    """Group signed token attributions into readable character spans."""
    candidates = []

    for row in token_rows:
        position = int(row["position"])

        if position < 0 or position >= len(offsets):
            continue
        if position >= len(sequence_ids):
            continue
        if sequence_ids[position] != sequence_number:
            continue

        start, end = offsets[position]
        if start == end:
            continue

        score = float(row["attribution"])
        if abs(score) < 1e-12:
            continue

        candidates.append({
            "start": int(start),
            "end": int(end),
            "score": score,
            "positions": [position],
        })

    # Merge nearby tokens only when their attribution signs agree.
    candidates.sort(key=lambda item: item["start"])
    merged = []

    for item in candidates:
        same_sign = (
            merged
            and (merged[-1]["score"] >= 0) == (item["score"] >= 0)
        )
        close_enough = (
            merged
            and item["start"] <= merged[-1]["end"] + min_gap
        )

        if same_sign and close_enough:
            merged[-1]["end"] = max(
                merged[-1]["end"], item["end"]
            )
            merged[-1]["score"] += item["score"]
            merged[-1]["positions"].extend(item["positions"])
        else:
            merged.append(item.copy())

    for span in merged:
        span["text"] = text[span["start"]:span["end"]].strip()

    merged = [
        span for span in merged
        if span["text"] and re.search(r"\w", span["text"])
    ]

    # Return strongest supporting and opposing spans separately.
    supporting = sorted(
        [s for s in merged if s["score"] > 0],
        key=lambda s: s["score"],
        reverse=True,
    )[:top_k]

    opposing = sorted(
        [s for s in merged if s["score"] < 0],
        key=lambda s: s["score"],
    )[:top_k]

    def format_span(item):
        return {
            "text": item["text"],
            "start_char": item["start"],
            "end_char": item["end"],
            "signed_attribution_sum": round(item["score"], 6),
            "token_positions": sorted(set(item["positions"])),
        }

    return {
        "supporting_spans": [format_span(s) for s in supporting],
        "opposing_spans": [format_span(s) for s in opposing],
    }


def _lexical_comparison(sentence1, sentence2):
    """Compare word overlap and unmatched word runs without false replacements."""
    token_pattern = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)

    tokens1 = [
        {"text": m.group(), "start": m.start(), "end": m.end()}
        for m in token_pattern.finditer(sentence1)
    ]
    tokens2 = [
        {"text": m.group(), "start": m.start(), "end": m.end()}
        for m in token_pattern.finditer(sentence2)
    ]

    normalized1 = [t["text"].lower() for t in tokens1]
    normalized2 = [t["text"].lower() for t in tokens2]

    # Compare each sentence independently against the other sentence's
    # word inventory. This does not claim that unmatched words are equivalent.
    counts1 = {}
    counts2 = {}
    for word in normalized1:
        counts1[word] = counts1.get(word, 0) + 1
    for word in normalized2:
        counts2[word] = counts2.get(word, 0) + 1

    remaining1 = counts2.copy()
    remaining2 = counts1.copy()
    unmatched1 = []
    unmatched2 = []

    for i, word in enumerate(normalized1):
        if remaining1.get(word, 0) > 0:
            remaining1[word] -= 1
        else:
            unmatched1.append(i)

    for i, word in enumerate(normalized2):
        if remaining2.get(word, 0) > 0:
            remaining2[word] -= 1
        else:
            unmatched2.append(i)

    def make_runs(indices, tokens, sentence):
        runs = []
        current = []

        for index in indices:
            if current and index != current[-1] + 1:
                runs.append(current)
                current = []
            current.append(index)

        if current:
            runs.append(current)

        result = []
        for run in runs:
            start = tokens[run[0]]["start"]
            end = tokens[run[-1]]["end"]
            result.append({
                "text": sentence[start:end],
                "start_char": start,
                "end_char": end,
                "words": [tokens[i]["text"] for i in run],
            })
        return result

    shared_words = sorted(set(normalized1) & set(normalized2))

    return {
        "character_sequence_similarity": round(
            SequenceMatcher(
                None, sentence1.lower(), sentence2.lower(),
                autojunk=False
            ).ratio(),
            4,
        ),
        "shared_words": shared_words,
        "unmatched_word_runs_sentence1": make_runs(
            unmatched1, tokens1, sentence1
        ),
        "unmatched_word_runs_sentence2": make_runs(
            unmatched2, tokens2, sentence2
        ),
        "note": (
            "Unmatched runs show lexical differences only. Repeated words, "
            "word order, and context can affect these results. They do not "
            "identify semantic substitutions or establish legal conflict."
        ),
    }


def build_policy_explanation(
    sentence1, sentence2, explanation, tokenizer, top_k_spans=5
):
    """Build a structured explanation from an existing IG result."""
    encoded = tokenizer(
        sentence1,
        sentence2,
        return_offsets_mapping=True,
        truncation=True,
        max_length=256,
    )

    offsets = encoded["offset_mapping"]
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()
    if offsets and isinstance(offsets[0], list) and offsets[0]:
        offsets = offsets[0]

    sequence_ids = encoded.sequence_ids()
    if sequence_ids and isinstance(sequence_ids[0], list):
        sequence_ids = sequence_ids[0]

    all_rows = (
        explanation.get("sentence1_attributions", [])
        + explanation.get("sentence2_attributions", [])
    )

    spans1 = _merge_attribution_spans(
        sentence1, all_rows, offsets, sequence_ids, 0, top_k_spans
    )
    spans2 = _merge_attribution_spans(
        sentence2, all_rows, offsets, sequence_ids, 1, top_k_spans
    )

    probabilities = explanation.get("probabilities", {})
    predicted_label = explanation.get("predicted_label")
    confidence = float(explanation.get("confidence", 0.0))

    ordered_probs = sorted(
        probabilities.items(), key=lambda item: item[1], reverse=True
    )
    second_probability = (
        float(ordered_probs[1][1]) if len(ordered_probs) > 1 else 0.0
    )

    if confidence < 0.60 or confidence - second_probability < 0.10:
        uncertainty_note = (
            "Low decision certainty: review the statements manually. "
            "This is a reporting heuristic, not calibrated legal uncertainty."
        )
    else:
        uncertainty_note = (
            "The model prefers one class, but confidence does not establish "
            "legal correctness."
        )

    return {
        "sentence1": sentence1,
        "sentence2": sentence2,
        "model_prediction": {
            "label": predicted_label,
            "confidence": confidence,
            "probabilities": probabilities,
            "label_description": LABEL_DESCRIPTIONS.get(
                predicted_label, "No description defined."
            ),
            "uncertainty_note": uncertainty_note,
        },
        "model_attribution_spans": {
            "sentence1": spans1,
            "sentence2": spans2,
            "interpretation": (
                "Positive signed attribution supports the predicted class "
                "relative to the IG baseline; negative attribution opposes "
                "it. Neither proves legal significance or causation."
            ),
        },
        "semantic_comparison": compare_policy_language(
            sentence1, sentence2
        ),
        "descriptive_comparison": _lexical_comparison(
            sentence1, sentence2
        ),
        "policy_reasoning": {
            "status": "requires_semantic_review",
            "explanation": (
                "Compare obligations, conditions, scope, exceptions, and "
                "consequences in both statements. Model predictions, token "
                "attributions, and lexical differences alone do not establish "
                "a legal conflict."
            ),
            "legal_conclusion": None,
        },
    }
