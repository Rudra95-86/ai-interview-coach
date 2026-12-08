import os
import re
from collections import Counter
from typing import Any

import numpy as np

RUBRIC_VERSION = "interview-rubrics-v2"
SEMANTIC_BACKEND = "lexical_tf_cosine"
SEMANTIC_LIMITATION = (
    "Local relevance uses character n-gram and word overlap (cosine of term "
    "frequencies). It is not a neural embedding and can miss valid paraphrases "
    "or over-weight shared wording."
)

_BEHAVIORAL = re.compile(
    r"\b(tell me about|describe a time|give (?:me )?an example|a time when|"
    r"how (?:(?:did|have) you handle|you handled)|challenge|conflict|disagreement|failure|"
    r"difficult situation|how you handled)\b",
    re.IGNORECASE,
)
_PROJECT = re.compile(
    r"\b(tell me about (?:a |your )?project|describe (?:a |your )?project|"
    r"walk me through (?:a |your )?project|system you built|portfolio project|"
    r"project you (?:led|built|owned))\b",
    re.IGNORECASE,
)
_PROBLEM_SOLVING = re.compile(
    r"\b(what would you do|how would you|suppose|imagine|if you were|"
    r"what steps would you take|how would you (?:debug|approach|solve|prioritize|detect|prevent|handle|select))\b",
    re.IGNORECASE,
)
_CONCEPTUAL = re.compile(
    r"\b(what is|what are|define|explain the (?:concept|difference|idea)|"
    r"difference between|compare|contrast)\b",
    re.IGNORECASE,
)
_TECHNICAL = re.compile(
    r"\b(architecture|algorithm|database|distributed|api|model|system|"
    r"design|debug|deploy|test|security|performance|trade[- ]?off|"
    r"technical|index(?:es)?|queue|cache|latency|throughput|pipeline|"
    r"classifier|regression|forest|tree|gradient|weights|dataset)\b",
    re.IGNORECASE,
)
_HR = re.compile(
    r"\b(why are you interested|why (?:this|our) (?:company|role)|strengths?|"
    r"weaknesses?|career goals?|tell me about yourself|motivat|salary|values?)\b",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "about", "after", "again", "against", "and", "are", "before", "being",
    "between", "both", "could", "does", "doing", "during", "each", "from",
    "have", "having", "into", "just", "more", "most", "other", "should",
    "some", "such", "than", "that", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "under", "using", "very",
    "what", "when", "where", "which", "while", "will", "with", "would",
    "your", "you", "how", "did", "the", "for", "was", "were", "can", "our",
}

_RUBRICS: dict[str, list[dict[str, str]]] = {
    "technical": [
        {"key": "conceptual_accuracy", "label": "Conceptual accuracy", "description": "Are technical statements correct where they can be assessed from the supplied context?"},
        {"key": "reasoning", "label": "Reasoning", "description": "Does the answer explain why the approach works?"},
        {"key": "application", "label": "Application", "description": "Does it connect the concept to a concrete implementation or example?"},
        {"key": "tradeoffs_validation", "label": "Trade-offs and validation", "description": "Does it address relevant trade-offs, testing, or validation?"},
    ],
    "conceptual": [
        {"key": "definition", "label": "Definition", "description": "Does the answer define the asked concept in its own words?"},
        {"key": "mechanism", "label": "Mechanism", "description": "Does it explain how or why the concept works?"},
        {"key": "example", "label": "Example", "description": "Is there a concrete example or contrast?"},
        {"key": "limitation", "label": "Limitation or trade-off", "description": "Does it note when the concept applies or fails?"},
    ],
    "project_based": [
        {"key": "context", "label": "Project context", "description": "Is the project's goal and setting clear?"},
        {"key": "ownership", "label": "Personal contribution", "description": "Are the candidate's own actions distinguishable from the team's?"},
        {"key": "approach", "label": "Approach", "description": "Is the method or architecture explained?"},
        {"key": "outcome", "label": "Outcome", "description": "Is a result or lesson described without assuming independent verification?"},
    ],
    "behavioral": [
        {"key": "relevance", "label": "Relevance", "description": "Does the example address the behavior asked about?"},
        {"key": "ownership", "label": "Personal contribution", "description": "Are the candidate's own actions distinguishable from the team's?"},
        {"key": "reasoning", "label": "Reasoning", "description": "Is the decision or action rationale explained?"},
        {"key": "outcome_reflection", "label": "Outcome and reflection", "description": "Is an outcome or lesson described without assuming it is independently verified?"},
    ],
    "problem_solving": [
        {"key": "problem_understanding", "label": "Problem understanding", "description": "Does the answer identify the goal, constraints, and unknowns?"},
        {"key": "decision", "label": "Decision and prioritization", "description": "Does it state a practical next action and why it is prioritized?"},
        {"key": "risk", "label": "Risk awareness", "description": "Does it consider relevant risks, stakeholders, or safeguards?"},
        {"key": "validation", "label": "Validation", "description": "Does it explain how the result or decision would be checked?"},
    ],
    "hr": [
        {"key": "relevance", "label": "Relevance", "description": "Does the response answer the specific question asked?"},
        {"key": "specificity", "label": "Specificity", "description": "Does it use a concrete reason, example, or preference?"},
        {"key": "clarity", "label": "Clarity", "description": "Is the answer direct and easy to follow?"},
        {"key": "alignment", "label": "Role alignment", "description": "Does it connect the answer to role context supplied for this evaluation?"},
    ],
    "communication": [
        {"key": "directness", "label": "Directness", "description": "Does it make the main point clear?"},
        {"key": "organization", "label": "Organization", "description": "Is the explanation presented in a comprehensible order?"},
        {"key": "support", "label": "Support", "description": "Does it support its main point with a reason or example?"},
    ],
}
_RUBRICS["situational"] = _RUBRICS["problem_solving"]

_CATEGORY_ALIASES = {
    "problem_solving": "situational",
    "project-based": "project_based",
    "project": "project_based",
}

_EMBEDDER = None
_EMBEDDER_TRIED = False


def classify_question(question: str, interview_type: str = "") -> str:
    if _PROJECT.search(question):
        return "project_based"
    if _BEHAVIORAL.search(question):
        return "behavioral"
    if _PROBLEM_SOLVING.search(question):
        return "situational"
    if _CONCEPTUAL.search(question):
        return "conceptual"
    if _TECHNICAL.search(question) or interview_type.casefold() == "technical":
        return "technical"
    if _HR.search(question):
        return "hr"
    return "communication"


def get_question_rubric(question: str, interview_type: str = "") -> dict[str, Any]:
    category = classify_question(question, interview_type)
    category = _CATEGORY_ALIASES.get(category, category)
    return {
        "version": RUBRIC_VERSION,
        "category": category,
        "criteria": _RUBRICS[category],
        "score_weights": {
            "relevance": 0.25,
            "substance": 0.35,
            "supporting_detail": 0.25,
            "clarity": 0.15,
        },
        "semantic_backend": SEMANTIC_BACKEND,
    }


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def content_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in _STOP_WORDS and len(token) > 2]


def expected_concepts(question: str) -> list[str]:
    tokens = content_tokens(question)
    seen: set[str] = set()
    concepts: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            concepts.append(token)
    return concepts[:12]


def _char_ngrams(text: str, size: int = 3) -> list[str]:
    compact = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.casefold())).strip()
    if not compact:
        return []
    if len(compact) < size:
        return [compact]
    return [compact[index:index + size] for index in range(len(compact) - size + 1)]


def _feature_vector_pair(left: str, right: str) -> tuple[np.ndarray, np.ndarray]:
    left_features = Counter(_char_ngrams(left) + tokenize(left))
    right_features = Counter(_char_ngrams(right) + tokenize(right))
    vocabulary = sorted(set(left_features) | set(right_features))
    left_vector = np.array([left_features[token] for token in vocabulary], dtype=float)
    right_vector = np.array([right_features[token] for token in vocabulary], dtype=float)
    return left_vector, right_vector


def lexical_cosine(left: str, right: str) -> float:
    if not left.strip() or not right.strip():
        return 0.0
    left_vector, right_vector = _feature_vector_pair(left, right)
    denominator = float(np.linalg.norm(left_vector) * np.linalg.norm(right_vector))
    if denominator == 0:
        return 0.0
    return float(max(0.0, min(1.0, left_vector.dot(right_vector) / denominator)))


def _optional_embedding_cosine(left: str, right: str) -> float | None:
    global _EMBEDDER, _EMBEDDER_TRIED
    if os.getenv("LOCAL_SENTENCE_EMBEDDING", "").strip() not in {"1", "true", "yes"}:
        return None
    if not _EMBEDDER_TRIED:
        _EMBEDDER_TRIED = True
        try:
            from sentence_transformers import SentenceTransformer

            model_name = os.getenv("LOCAL_SENTENCE_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
            _EMBEDDER = SentenceTransformer(model_name)
        except Exception:
            _EMBEDDER = None
    if _EMBEDDER is None:
        return None
    vectors = _EMBEDDER.encode([left, right], normalize_embeddings=True)
    return float(max(0.0, min(1.0, np.dot(vectors[0], vectors[1]))))


_CONCEPT_EQUIVALENTS: dict[str, set[str]] = {
    "ml": {"machine", "learning", "model", "models", "algorithm", "algorithms"},
    "machine": {"ml", "algorithm", "algorithms", "model", "models"},
    "learning": {"ml", "training", "train", "patterns", "data"},
    "rag": {"retrieval", "augmented", "generation", "retrieve", "grounding", "context", "documents", "chunks"},
    "retrieval": {"rag", "retrieve", "search", "fetch", "lookup", "vector", "embedding", "embeddings"},
    "llm": {"language", "model", "models", "generative", "transformer", "gpt", "prompt"},
    "hallucination": {"hallucinations", "fabricate", "fabricated", "guessing", "invent", "ungrounded", "factual"},
    "hallucinations": {"hallucination", "fabricate", "fabricated", "guessing", "invent", "ungrounded", "factual"},
    "missing": {"null", "nan", "imputation", "impute", "median", "mean", "mode", "drop", "incomplete"},
    "values": {"data", "features", "entries", "records", "imputation", "median", "mean"},
    "outliers": {"outlier", "extreme", "skew", "skewed", "anomaly", "anomalies", "clip", "robust"},
    "outlier": {"outliers", "extreme", "skew", "skewed", "anomaly", "anomalies", "clip", "robust"},
    "prompt": {"template", "instruction", "instructions", "system", "few-shot", "zero-shot"},
    "template": {"prompt", "version", "structure", "format"},
    "evaluate": {"evaluation", "test", "testing", "suite", "benchmark", "rubric", "metric", "metrics", "csat", "deflection"},
    "evaluation": {"evaluate", "test", "testing", "suite", "benchmark", "rubric", "metric", "metrics", "csat", "deflection"},
    "chatbot": {"bot", "assistant", "support", "agent", "conversation", "multi-turn", "queries", "ambiguous"},
    "supervised": {"labeled", "labels", "classification", "regression", "target", "ground-truth"},
    "unsupervised": {"unlabeled", "clustering", "clusters", "dimensionality", "patterns"},
    "reinforcement": {"reward", "rewards", "penalty", "policy", "agent", "environment"},
    "training": {"train", "fit", "fitting", "weights", "parameters", "epoch"},
    "validation": {"val", "hyperparameter", "hyperparameters", "tuning", "dev", "select"},
    "test": {"testing", "holdout", "unseen", "generalization", "evaluate", "suite"},
    "api": {"endpoint", "endpoints", "http", "rest", "graphql", "request", "response"},
    "backend": {"fastapi", "django", "postgres", "postgresql", "redis", "api", "service", "database", "server"},
    "performance": {"latency", "throughput", "p95", "p99", "slow", "fast", "speed", "bottleneck", "cache"},
    "bottleneck": {"slow", "latency", "performance", "query", "queries", "index", "cache"},
    "fixed": {"resolved", "reduced", "improved", "optimized", "added"},
    "database": {"db", "sql", "postgres", "postgresql", "mysql", "query", "schema", "index"},
    "cache": {"caching", "redis", "memcached", "ttl", "in-memory", "hit"},
    "latency": {"throughput", "p95", "p99", "milliseconds", "ms", "speed", "fast", "slow"},
    "ci": {"cd", "pipeline", "deploy", "deployment", "github", "automation"},
    "kubernetes": {"k8s", "container", "containers", "pod", "pods", "orchestration"},
    "reduce": {"reduces", "mitigate", "mitigates", "prevent", "prevents", "lower", "minimize"},
    "reduces": {"reduce", "mitigate", "mitigates", "prevent", "prevents", "lower", "minimize"},
    "improve": {"improves", "accuracy", "better", "reduce", "reduces", "ground", "grounds"},
    "accuracy": {"accurate", "factual", "correct", "grounded", "context", "hallucination", "hallucinations"},
    "rollout": {"roll", "deploy", "release", "feature", "flag", "flags", "monitor"},
}

_CLAUSE_CONNECTOR_RE = re.compile(
    r"\b(?:i|we|you|it|they|this|that|which|because|so|when|while|whereas|where|"
    r"unlike|instead|using|used|helps|allows|prevents|reduces|means|is|are|was|were|"
    r"can|could|should|would|will|have|has|had|do|does|did|a|an|the|to|for|with|"
    r"in|on|of|by|from|into|via|against|before|after)\b",
    re.IGNORECASE,
)

_STT_GARBLE_PHRASES = (
    "taste shoot",
    "diffraction rate",
    "multiton",
    "gasing",
    "in check",
    "last in the middle",
    "rubik",
)

TRANSCRIPT_QUALITY_WARNING = (
    "Your transcript may not accurately represent your spoken answer. "
    "Please review it before relying on this assessment."
)


def _expand_semantic_terms(text: str) -> set[str]:
    base_tokens = set(content_tokens(text))
    expanded = set(base_tokens)
    for token in base_tokens:
        expanded.update(_CONCEPT_EQUIVALENTS.get(token, set()))
    return expanded


def _looks_like_keyword_stuffing(transcript: str) -> bool:
    tokens = tokenize(transcript)
    if len(tokens) < 8:
        return False
    connector_hits = len(_CLAUSE_CONNECTOR_RE.findall(transcript))
    sentence_count = len([s for s in re.split(r"[.!?]+", transcript) if s.strip()])
    comma_count = transcript.count(",")
    if connector_hits <= 1 and (comma_count >= 3 or (sentence_count <= 1 and len(tokens) >= 10)):
        return True
    return False


def assess_transcript_quality(transcript: str, question: str = "") -> dict[str, Any]:
    text = (transcript or "").strip()
    words = tokenize(text)
    word_count = len(words)
    issues: list[str] = []

    if word_count == 0:
        issues.append("No spoken or written answer was captured.")
        return {
            "status": "poor",
            "needs_review": True,
            "issues": issues,
            "warning": TRANSCRIPT_QUALITY_WARNING,
        }

    if word_count < 6:
        issues.append("The transcript is too short to reliably represent a complete answer.")

    repeated_adjacent = sum(
        1 for idx in range(1, len(words)) if words[idx] == words[idx - 1]
    )
    if repeated_adjacent >= 2:
        issues.append("Repeated adjacent words suggest speech-to-text duplication.")

    punct_count = len(re.findall(r"[.!?]", text))
    if word_count >= 45 and punct_count == 0:
        issues.append("Long unpunctuated text may indicate raw speech-to-text output.")

    lowered = text.casefold()
    garble_hits = [phrase for phrase in _STT_GARBLE_PHRASES if phrase in lowered]
    if garble_hits:
        issues.append("Possible speech-to-text word substitution detected.")

    if question:
        lex = lexical_cosine(question, text)
        if word_count >= 25 and lex < 0.06 and punct_count <= 1 and repeated_adjacent >= 1:
            issues.append("Low term alignment combined with noisy phrasing.")

    needs_review = bool(issues) and (
        word_count < 6
        or repeated_adjacent >= 2
        or bool(garble_hits)
        or (word_count >= 45 and punct_count == 0)
    )
    if not needs_review:
        status = "good"
    elif word_count < 6 or bool(garble_hits) or repeated_adjacent >= 2:
        status = "poor"
    else:
        status = "fair"

    return {
        "status": status,
        "needs_review": needs_review,
        "issues": issues,
        "warning": TRANSCRIPT_QUALITY_WARNING if needs_review else None,
    }


def semantic_relevance(question: str, transcript: str) -> dict[str, Any]:
    lexical = lexical_cosine(question, transcript)
    embedding = _optional_embedding_cosine(question, transcript)
    if embedding is not None:
        score = embedding
        backend = "sentence_transformer"
        limitation = "Optional local sentence embeddings were used for relevance."
    else:
        q_terms = set(content_tokens(question))
        a_expanded = _expand_semantic_terms(transcript)
        a_direct = set(content_tokens(transcript))
        q_expanded = _expand_semantic_terms(question)
        direct_overlap = len(q_terms & a_direct) / max(len(q_terms), 1)
        equiv_overlap = len((q_terms & a_expanded) | (q_expanded & a_direct)) / max(len(q_terms), 1)
        semantic_signal = min(1.0, 0.55 * direct_overlap + 0.45 * min(1.0, equiv_overlap))
        if _looks_like_keyword_stuffing(transcript):
            score = min(lexical, 0.14)
        else:
            score = max(lexical, min(0.85, 0.45 * lexical + 0.55 * semantic_signal))
        backend = SEMANTIC_BACKEND
        limitation = SEMANTIC_LIMITATION
    return {
        "score": round(score, 4),
        "lexical_cosine": round(lexical, 4),
        "embedding_cosine": None if embedding is None else round(embedding, 4),
        "backend": backend,
        "limitation": limitation,
    }


def concept_coverage(question: str, transcript: str) -> dict[str, Any]:
    concepts = expected_concepts(question)
    if _looks_like_keyword_stuffing(transcript):
        return {
            "expected": concepts,
            "found": [],
            "missing": concepts,
            "coverage": 0.0,
            "keyword_stuffing_detected": True,
        }
    answer_tokens = set(content_tokens(transcript))
    expanded_answer = _expand_semantic_terms(transcript)
    found: list[str] = []
    missing: list[str] = []
    for concept in concepts:
        concept_equivalents = _CONCEPT_EQUIVALENTS.get(concept, set())
        if concept in answer_tokens or concept in expanded_answer or bool(concept_equivalents & answer_tokens):
            found.append(concept)
        else:
            missing.append(concept)
    ratio = len(found) / len(concepts) if concepts else 0.0
    return {
        "expected": concepts,
        "found": found,
        "missing": missing,
        "coverage": round(ratio, 3),
        "keyword_stuffing_detected": False,
    }


def sentences(transcript: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|[\r\n]+", transcript)
        if sentence.strip()
    ]


def _sentences(transcript: str) -> list[str]:
    return sentences(transcript)


def transcript_diagnostics(
    question: str,
    transcript: str,
    interview_type: str = "",
) -> dict[str, Any]:
    rubric = get_question_rubric(question, interview_type)
    coverage = concept_coverage(question, transcript)
    relevance = semantic_relevance(question, transcript)
    overlap = coverage["found"]
    evidence = []
    if overlap:
        excerpt = next(
            (
                sentence for sentence in sentences(transcript)
                if any(word in set(tokenize(sentence)) for word in overlap)
            ),
            None,
        )
        if excerpt:
            evidence.append({
                "criterion": "question_terms",
                "status": "directly_observed",
                "excerpt": excerpt,
                "finding": "This excerpt repeats terms from the question.",
                "why_it_matters": "It is a lexical relevance signal only; it does not establish that the answer is correct.",
                "confidence": "low",
                "limitation": "Word overlap is not semantic understanding or a correctness check.",
            })

    action_match = re.search(
        r"\b(?:I|we)\s+(?:personally\s+)?"
        r"(?:led|built|created|designed|implemented|measured|reduced|improved|fixed|"
        r"used|trained|deployed|tested|analyzed|automated|migrated|launched|negotiated)\b",
        transcript,
        re.IGNORECASE,
    )
    if rubric["category"] in {"behavioral", "project_based"} and action_match:
        excerpt = next(
            (
                sentence for sentence in sentences(transcript)
                if action_match.group(0).casefold() in sentence.casefold()
            ),
            action_match.group(0),
        )
        evidence.append({
            "criterion": "ownership",
            "status": "directly_observed",
            "excerpt": excerpt,
            "finding": "The transcript includes a first-person action statement.",
            "why_it_matters": "Behavioral and project answers are clearer when the candidate's own contribution is explicit.",
            "confidence": "medium",
            "limitation": "The transcript does not independently verify the experience.",
        })

    if rubric["category"] in {"technical", "conceptual"}:
        evidence.append({
            "criterion": "conceptual_accuracy",
            "status": "unavailable",
            "excerpt": None,
            "finding": "Technical correctness was not assessed by the local fallback.",
            "why_it_matters": "Keyword matching cannot establish whether a technical claim is true.",
            "confidence": "high",
            "limitation": "A configured AI review or a domain-specific verified rubric is required.",
        })

    evidence.append({
        "criterion": "semantic_relevance",
        "status": "inferred",
        "excerpt": None,
        "finding": (
            f"Question-answer lexical similarity is {relevance['score']:.2f} "
            f"({relevance['backend']})."
        ),
        "why_it_matters": "Relevance scoring should use the current question and transcript, not length.",
        "confidence": "low",
        "limitation": relevance["limitation"],
    })

    quality = assess_transcript_quality(transcript, question)

    return {
        "rubric": rubric,
        "evidence": evidence,
        "question_term_overlap": coverage["coverage"],
        "question_terms_found": overlap,
        "missing_concepts": coverage["missing"],
        "semantic_relevance": relevance,
        "concept_coverage": coverage,
        "transcript_quality": quality,
    }
