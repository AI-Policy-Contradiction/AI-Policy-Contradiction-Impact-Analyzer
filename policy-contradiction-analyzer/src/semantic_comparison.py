"""Conservative rule-based comparison of policy statements.

This module flags linguistic changes for human review. It does not
establish semantic equivalence, legal contradiction, or legal impact.
"""

import re


PATTERNS = {
    "negation": (
        r"\b(?:not|no|never|neither|nor|cannot|can't|"
        r"doesn't|don't|isn't|aren't|mustn't|"
        r"shall\s+not|may\s+not)\b"
    ),
    "modality": (
        r"\b(?:must|shall|required|requires|"
        r"may|might|can|could|should|will|"
        r"prohibited|permitted|allowed|forbidden)\b"
    ),
    "obligation_or_action": (
        r"\b(?:comply|provide|submit|notify|report|"
        r"pay|maintain|ensure|prohibit|permit|"
        r"require|obligate|expect|disciplinary|"
        r"sanction|terminate|approve|reject)\w*\b"
    ),
    "conditions_or_exceptions": (
        r"\b(?:if|unless|except|only|provided|subject|"
        r"condition|where|when|until|after|before)\b|"
        r"\bin\s+the\s+event\s+of\b"
    ),
    "scope_or_parties": (
        r"\b(?:every|all|any|each|some|none|"
        r"employee|employees|employer|employers|"
        r"person|persons|authority|authorities|"
        r"member|members|contractor|contractors)\b"
    ),
    "consequences_or_sanctions": (
        r"\b(?:consequence|consequences|penalty|penalties|"
        r"sanction|sanctions|disciplinary|liability|"
        r"liable|damages|fine|fines|termination)\b|"
        r"\blabor\s+law\b"
    ),
}

# These are narrow normalization rules for common English formulations.
# They are not universal legal-equivalence rules.
MODALITY_ALIASES = {
    "must": "obligation",
    "shall": "obligation",
    "required": "obligation",
    "requires": "obligation",
    "may": "permission_or_discretion",
    "might": "possibility",
    "can": "ability_or_permission",
    "could": "possibility_or_permission",
    "should": "recommendation",
    "will": "future_or_commitment",
    "permitted": "permission_or_discretion",
    "allowed": "permission_or_discretion",
    "prohibited": "prohibition",
    "forbidden": "prohibition",
}

# Handle a few explicitly supported formulations.
OBLIGATION_PHRASES = (
    (r"\bmust\b", "obligation"),
    (r"\bshall\b", "obligation"),
    (r"\bare\s+required\s+to\b", "obligation"),
    (r"\bis\s+required\s+to\b", "obligation"),
    (r"\bbe\s+required\s+to\b", "obligation"),
)



# Conservative detection of example framing and named references.
# These are linguistic screening features, not legal conclusions.
EXAMPLE_MARKERS = (
    r"\be\.?\s*g\.?(?=\s|,|\)|$)",
    r"\bfor\s+example\b",
    r"\bfor\s+instance\b",
    r"\bsuch\s+as\b",
    r"\bincluding\b",
)

NAMED_REFERENCE_PATTERNS = (
    r"\bVDA\s+Volume\s+\d+\b",
    r"\b(?:ISO|IEC|DIN|EN)\s*[- ]?\d[\w.-]*\b",
)


def _reference_profile(text):
    """Extract example-framing markers and named standards references."""
    example_matches = []
    for pattern in EXAMPLE_MARKERS:
        example_matches.extend(_find_matches(text, pattern))

    # Sort and deduplicate overlapping marker detections.
    unique_examples = {}
    for item in example_matches:
        key = (item["start_char"], item["end_char"])
        unique_examples[key] = item
    example_matches = sorted(
        unique_examples.values(),
        key=lambda item: item["start_char"],
    )

    named_references = []
    for pattern in NAMED_REFERENCE_PATTERNS:
        named_references.extend(_find_matches(text, pattern))

    unique_references = {}
    for item in named_references:
        key = (item["start_char"], item["end_char"])
        unique_references[key] = item
    named_references = sorted(
        unique_references.values(),
        key=lambda item: item["start_char"],
    )

    return {
        "example_markers": example_matches,
        "named_references": named_references,
    }


def _reference_differences(profile1, profile2):
    """Return cautious candidate flags for reference-framing differences."""
    differences = []

    examples1 = profile1["example_markers"]
    examples2 = profile2["example_markers"]

    if bool(examples1) != bool(examples2):
        differences.append({
            "category": "reference_framing",
            "sentence1_matches": examples1,
            "sentence2_matches": examples2,
            "flag": "possible_reference_framing_difference",
            "interpretation": (
                "Example-framing language appears in only one statement. "
                "Review whether the reference is illustrative or mandatory "
                "in context; this flag does not establish a legal difference."
            ),
        })

    refs1 = [
        item["text"].lower()
        for item in profile1["named_references"]
    ]
    refs2 = [
        item["text"].lower()
        for item in profile2["named_references"]
    ]

    if refs1 != refs2:
        differences.append({
            "category": "named_reference",
            "sentence1_matches": profile1["named_references"],
            "sentence2_matches": profile2["named_references"],
            "flag": "possible_named_reference_difference",
            "interpretation": (
                "The detected named references differ. Check the full "
                "document and referenced standard before interpreting this."
            ),
        })

    return differences

def _find_matches(text, pattern):
    """Return unique matches with original character offsets."""
    results = []
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        results.append({
            "text": match.group(),
            "start_char": match.start(),
            "end_char": match.end(),
        })
    return results


def _features(text):
    return {
        category: _find_matches(text, pattern)
        for category, pattern in PATTERNS.items()
    }


def _normalise(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def _obligation_forms(text):
    """Find explicitly supported obligation expressions."""
    matches = []
    for pattern, meaning in OBLIGATION_PHRASES:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            matches.append({
                "text": match.group(),
                "start_char": match.start(),
                "end_char": match.end(),
                "normalized_meaning": meaning,
            })
    return sorted(matches, key=lambda item: item["start_char"])


def _negation_profile(text):
    """Detect negation terms; scope still requires contextual review."""
    return _find_matches(text, PATTERNS["negation"])


def _modality_profile(text):
    """Detect modality terms and their conservative normalized categories."""
    results = []
    for match in re.finditer(
        PATTERNS["modality"], text, flags=re.IGNORECASE
    ):
        term = match.group().lower()
        results.append({
            "text": match.group(),
            "start_char": match.start(),
            "end_char": match.end(),
            "normalized_category": MODALITY_ALIASES.get(
                term, "unclassified_modality"
            ),
        })
    return results



# TARGETED_SEMANTIC_SCREENING_V1
# Conservative screening heuristics; not a legal or full semantic analysis.

CONDITIONALITY_PATTERNS = {
    "conditional_qualifier": (
        r"\bwhere\s+possible\b",
        r"\bif\b",
        r"\bunless\b",
        r"\bprovided\s+that\b",
        r"\bonly\s+if\b",
        r"\bsubject\s+to\b",
        r"\binsofar\s+as\b",
    ),
    "absolute_or_universal": (
        r"\balways\b",
        r"\bin\s+all\s+cases\b",
        r"\bwithout\s+exception\b",
    ),
}

ACTOR_PATTERNS = (
    ("external_contractor", r"\bexternal\s+contractor\b"),
    ("contractor", r"\bcontractor\b"),
    ("supplier", r"\bsupplier\b"),
    ("employee", r"\bemployees?\b"),
    ("employer", r"\bemployers?\b"),
    ("user", r"\busers?\b"),
    ("customer", r"\bcustomers?\b"),
)

REQUIREMENT_PATTERNS = (
    ("document_changes", r"\bdocument(?:ed|ation|ing)?\b"),
    ("handle_in_accordance", r"\bhandled?\s+in\s+accordance\s+with\b"),
    ("make_equipment_available", r"\bmake\s+(?:this|it|the\s+equipment)\s+available\b"),
    ("provide_equipment", r"\bprovide\b"),
    ("ensure_traceability", r"\bensure\s+the\s+traceability\b"),
    ("label_products", r"\blabel(?:led|ed|ling|ing)?\b"),
    ("notify", r"\bnotify\b"),
    ("report", r"\breport\b"),
    ("submit", r"\bsubmit\b"),
    ("maintain", r"\bmaintain\b"),
    ("pay", r"\bpay\b"),
    ("approve", r"\bapprove\b"),
    ("obtain_approval", r"\bobtain\s+approval\b"),
)


def _conditionality_profile(text):
    """Identify selected conditional and absolute wording markers."""
    result = {}
    for category, patterns in CONDITIONALITY_PATTERNS.items():
        matches = []
        for pattern in patterns:
            matches.extend(_find_matches(text, pattern))
        result[category] = sorted(
            matches, key=lambda item: item["start_char"]
        )
    return result


def _actor_profile(text):
    """Identify a narrow set of explicitly named actor expressions."""
    matches = []
    for label, pattern in ACTOR_PATTERNS:
        for item in _find_matches(text, pattern):
            matches.append({
                **item,
                "normalized_actor": label,
            })
    # Prefer the more specific phrase "external contractor" over
    # the overlapping generic "contractor" match.
    matches.sort(
        key=lambda item: (
            item["start_char"],
            -(item["end_char"] - item["start_char"])
        )
    )
    filtered = []
    for item in matches:
        if (
            item["normalized_actor"] == "contractor"
            and any(
                prior["normalized_actor"] == "external_contractor"
                and prior["start_char"] <= item["start_char"]
                and prior["end_char"] >= item["end_char"]
                for prior in filtered
            )
        ):
            continue
        filtered.append(item)
    return filtered


def _requirement_profile(text):
    """Detect selected action/requirement phrases without inferring entailment."""
    matches = []
    for label, pattern in REQUIREMENT_PATTERNS:
        for item in _find_matches(text, pattern):
            matches.append({
                **item,
                "normalized_requirement": label,
            })
    return sorted(matches, key=lambda item: item["start_char"])


def _targeted_semantic_differences(sentence1, sentence2):
    """Return conservative flags for targeted review dimensions."""
    differences = []

    cond1 = _conditionality_profile(sentence1)
    cond2 = _conditionality_profile(sentence2)

    conditional1 = [
        item["text"].lower()
        for item in cond1["conditional_qualifier"]
    ]
    conditional2 = [
        item["text"].lower()
        for item in cond2["conditional_qualifier"]
    ]
    absolute1 = [
        item["text"].lower()
        for item in cond1["absolute_or_universal"]
    ]
    absolute2 = [
        item["text"].lower()
        for item in cond2["absolute_or_universal"]
    ]

    # Detect presence/absence changes such as "where possible" vs "always".
    if (
        bool(conditional1) != bool(conditional2)
        or bool(absolute1) != bool(absolute2)
    ):
        differences.append({
            "category": "conditionality",
            "sentence1_profile": cond1,
            "sentence2_profile": cond2,
            "flag": "possible_conditionality_or_universality_difference",
            "interpretation": (
                "Conditional or absolute wording differs. Review the exact "
                "condition, its scope, and the obligation it qualifies; "
                "this flag does not establish a legal effect."
            ),
        })

    actors1 = _actor_profile(sentence1)
    actors2 = _actor_profile(sentence2)
    actor_labels1 = sorted(set(
        item["normalized_actor"] for item in actors1
    ))
    actor_labels2 = sorted(set(
        item["normalized_actor"] for item in actors2
    ))

    if actor_labels1 != actor_labels2 and (actor_labels1 or actor_labels2):
        differences.append({
            "category": "actor",
            "sentence1_matches": actors1,
            "sentence2_matches": actors2,
            "flag": "possible_actor_or_party_scope_difference",
            "interpretation": (
                "The detected actor expressions differ. Check whether the "
                "same party is responsible and whether the wording changes "
                "the scope of responsibility."
            ),
        })

    req1 = _requirement_profile(sentence1)
    req2 = _requirement_profile(sentence2)
    req_labels1 = [item["normalized_requirement"] for item in req1]
    req_labels2 = [item["normalized_requirement"] for item in req2]
    set1, set2 = set(req_labels1), set(req_labels2)

    # Separate additional/omitted action flags from generic lexical changes.
    only1 = sorted(set1 - set2)
    only2 = sorted(set2 - set1)
    if only1 or only2:
        differences.append({
            "category": "requirements_or_actions",
            "sentence1_requirements": req1,
            "sentence2_requirements": req2,
            "sentence1_only_requirement_types": only1,
            "sentence2_only_requirement_types": only2,
            "flag": "possible_additional_or_omitted_requirement",
            "interpretation": (
                "Selected action phrases appear in only one statement. "
                "Review whether an action is added, omitted, or expressed "
                "using different wording; this heuristic does not prove "
                "that either statement entails the other."
            ),
        })

    # Flag selected provision-scope phrases that can matter even when both
    # statements contain a generic "provide" action.
    provision_patterns = (
        ("sufficient_quantities", r"\bsufficient\s+quantities\b"),
        ("make_available", r"\bmake\s+(?:this|it|the\s+equipment)\s+available\b"),
        ("provide_equipment", r"\bprovide\b"),
    )
    provision1 = {
        label: bool(re.search(pattern, sentence1, flags=re.IGNORECASE))
        for label, pattern in provision_patterns
    }
    provision2 = {
        label: bool(re.search(pattern, sentence2, flags=re.IGNORECASE))
        for label, pattern in provision_patterns
    }
    if provision1 != provision2 and (
        provision1["sufficient_quantities"]
        or provision2["sufficient_quantities"]
        or provision1["make_available"]
        or provision2["make_available"]
    ):
        differences.append({
            "category": "provision_scope",
            "sentence1_profile": provision1,
            "sentence2_profile": provision2,
            "flag": "possible_provision_scope_difference",
            "interpretation": (
                "The wording about making something available, providing "
                "something, or supplying sufficient quantities differs. "
                "Review the object and extent of the obligation in context."
            ),
        })

    return differences, cond1, cond2, actors1, actors2, req1, req2


def compare_policy_language(sentence1, sentence2):
    """Compare linguistic features without making legal conclusions."""
    features1 = _features(sentence1)
    features2 = _features(sentence2)

    reference1 = _reference_profile(sentence1)
    reference2 = _reference_profile(sentence2)

    (
        targeted_differences,
        conditionality1,
        conditionality2,
        actors1,
        actors2,
        requirements1,
        requirements2,
    ) = _targeted_semantic_differences(sentence1, sentence2)

    differences = []

    # Compare negation presence. This is a screening flag, not scope analysis.
    neg1 = _negation_profile(sentence1)
    neg2 = _negation_profile(sentence2)

    if bool(neg1) != bool(neg2):
        differences.append({
            "category": "negation",
            "sentence1_matches": neg1,
            "sentence2_matches": neg2,
            "flag": "possible_negation_change",
            "interpretation": (
                "Negation appears in only one statement. Review its scope "
                "and grammatical target before interpreting the effect."
            ),
        })
    elif [x["text"].lower() for x in neg1] != [
        x["text"].lower() for x in neg2
    ]:
        differences.append({
            "category": "negation",
            "sentence1_matches": neg1,
            "sentence2_matches": neg2,
            "flag": "negation_wording_differs",
            "interpretation": (
                "Negation wording differs. This does not establish that "
                "the statements have opposite meanings."
            ),
        })

    # Compare modality categories. Narrow obligation aliases prevent
    # "must" versus "are required to" being flagged as a raw mismatch.
    mod1 = _modality_profile(sentence1)
    mod2 = _modality_profile(sentence2)
    cats1 = [x["normalized_category"] for x in mod1]
    cats2 = [x["normalized_category"] for x in mod2]

    if cats1 != cats2:
        differences.append({
            "category": "modality",
            "sentence1_matches": mod1,
            "sentence2_matches": mod2,
            "flag": "possible_modality_change",
            "interpretation": (
                "Modal wording or its normalized category differs. "
                "Check scope, subject, context, and whether the terms "
                "function equivalently in this policy."
            ),
        })

    # Compare other feature categories by normalized word counts.
    # Negation and modality are handled separately above.
    for category in PATTERNS:
        if category in ("negation", "modality"):
            continue

        left = [
            item["text"].lower()
            for item in features1[category]
        ]
        right = [
            item["text"].lower()
            for item in features2[category]
        ]

        # "Required" is handled by the modality comparison when used
        # in a supported obligation formulation such as "are required to".
        # This narrow exclusion prevents a duplicate lexical flag.
        if category == "obligation_or_action":
            left = [
                term for term in left
                if term not in {"require", "required", "requires"}
            ]
            right = [
                term for term in right
                if term not in {"require", "required", "requires"}
            ]

        left_counts = {}
        right_counts = {}
        for term in left:
            left_counts[term] = left_counts.get(term, 0) + 1
        for term in right:
            right_counts[term] = right_counts.get(term, 0) + 1

        left_only = {
            term: count - right_counts.get(term, 0)
            for term, count in left_counts.items()
            if count > right_counts.get(term, 0)
        }
        right_only = {
            term: count - left_counts.get(term, 0)
            for term, count in right_counts.items()
            if count > left_counts.get(term, 0)
        }

        if left_only or right_only:
            differences.append({
                "category": category,
                "sentence1_terms_not_matched_in_sentence2": left_only,
                "sentence2_terms_not_matched_in_sentence1": right_only,
                "flag": "lexical_feature_difference",
                "interpretation": (
                    "A feature-word difference was detected. It may reflect "
                    "paraphrasing or a substantive difference; human review "
                    "is required."
                ),
            })

    obligation1 = _obligation_forms(sentence1)
    obligation2 = _obligation_forms(sentence2)

    normalized_obligation1 = [
        item["normalized_meaning"] for item in obligation1
    ]
    normalized_obligation2 = [
        item["normalized_meaning"] for item in obligation2
    ]

    if (
        normalized_obligation1
        and normalized_obligation1 == normalized_obligation2
    ):
        paraphrase_note = (
            "The detected obligation expressions match one supported "
            "normalization rule. This is not proof of full sentence "
            "equivalence."
        )
    else:
        paraphrase_note = (
            "No supported obligation-equivalence pattern was confirmed. "
            "This does not mean the statements are semantically different."
        )

    differences.extend(_reference_differences(reference1, reference2))
    differences.extend(targeted_differences)

    return {
        "method": "rule_based_linguistic_feature_comparison",
        "sentence1_features": features1,
        "sentence2_features": features2,
        "reference_profile_sentence1": reference1,
        "reference_profile_sentence2": reference2,
        "conditionality_profile_sentence1": conditionality1,
        "conditionality_profile_sentence2": conditionality2,
        "actor_profile_sentence1": actors1,
        "actor_profile_sentence2": actors2,
        "requirement_profile_sentence1": requirements1,
        "requirement_profile_sentence2": requirements2,
        "modality_profile_sentence1": mod1,
        "modality_profile_sentence2": mod2,
        "negation_profile_sentence1": neg1,
        "negation_profile_sentence2": neg2,
        "supported_obligation_forms_sentence1": obligation1,
        "supported_obligation_forms_sentence2": obligation2,
        "candidate_differences": differences,
        "paraphrase_assessment": paraphrase_note,
        "textually_identical_after_normalisation": (
            _normalise(sentence1) == _normalise(sentence2)
        ),
        "review_checklist": [
            "Do both statements impose the same obligation or permission?",
            "Do conditions, exceptions, and triggering events differ?",
            "Do the affected parties or scope differ?",
            "Do consequences or sanctions differ?",
            "Does negation or modality change the practical meaning?",
            "Could the wording difference be a harmless paraphrase?",
        ],
        "status": "requires_human_semantic_and_policy_review",
        "legal_conclusion": None,
        "limitations": [
            "Keyword matches are not semantic understanding.",
            "Negation detection does not determine negation scope.",
            "Different words may express equivalent obligations.",
            "The same words may have different meanings in context.",
            "This module does not prove contradiction, inconsistency, "
            "or legal impact.",
        ],
    }
