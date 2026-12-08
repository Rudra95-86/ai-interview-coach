import hashlib
import re
from typing import Any

from app.services.evaluation_rubrics import (
    RUBRIC_VERSION,
    concept_coverage,
    get_question_rubric,
    sentences,
    transcript_diagnostics,
)

_WORD_PATTERN = re.compile(r"\b[\w'-]+\b")
_UNCERTAINTY_PATTERN = re.compile(
    r"\b(?:"
    r"(?:i\s+)?(?:do\s+not|don't|dont)\s+know(?:\s+(?:the\s+)?answer)?|"
    r"(?:i\s+)?(?:have\s+)?no\s+idea|"
    r"(?:i\s+am\s+|i'm\s+)?not\s+sure|"
    r"(?:cannot|can't|unable\s+to)\s+answer|"
    r"(?:i\s+)?(?:do\s+not|don't|dont)\s+have\s+(?:an?\s+)?(?:answer|clue)|"
    r"no\s+clue|"
    r"no\s+answer|"
    r"pass|"
    r"skip"
    r")\b",
    re.IGNORECASE,
)
_ACTION_PATTERN = re.compile(
    r"\b(?:i|we)\s+(?:personally\s+)?(?:(?:would|will|could)\s+)?"
    r"(?:led|built|build|created|create|designed|design|implemented|implement|"
    r"measured|measure|reduced|reduce|improved|improve|fixed|fix|used|use|"
    r"trained|train|deployed|deploy|tested|test|analyzed|analyze|automated|automate|"
    r"migrated|migrate|launched|launch|negotiated|evaluate|score|monitor|roll\s+out|verify)\b",
    re.IGNORECASE,
)
_REASONING_PATTERN = re.compile(
    r"\b(?:because|so that|in order to|the reason|which meant|this allowed|"
    r"therefore|as a result of|since|thus|hence|where|whereas|while|unlike|"
    r"instead of|means|used to|reduces|mitigates|prevents|improves|allows|"
    r"helps|depends on)\b",
    re.IGNORECASE,
)
_NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_SPECIFIC_TOOL_PATTERN = re.compile(
    r"\b(?:postgres|postgresql|mysql|redis|kafka|docker|kubernetes|k8s|pytest|"
    r"react|django|fastapi|aws|gcp|azure|queue|index(?:es)?|cache|caching|api|"
    r"sql|nosql|rag|llm|llms|ml|nlp|embedding|embeddings|transformer|transformers|"
    r"prompt|prompts|zero-shot|few-shot|imputation|impute|median|mean|outlier|outliers|"
    r"hyperparameter|hyperparameters|loss|gradient|rubric|rubrics|csat|deflection|"
    r"feature\s+flags?|a/b|ci/cd|latency|throughput|p95|p99|vector|"
    r"fine-?tuning|cross-validation|regularization|overfitting|underfitting)\b",
    re.IGNORECASE,
)
_RESULT_WORD_ONLY = re.compile(r"\bresult(?:ed|s|ing)?\b", re.IGNORECASE)
_SCORE_WEIGHTS = {
    "relevance": 0.25,
    "substance": 0.35,
    "supporting_detail": 0.25,
    "clarity": 0.15,
}

PLACEHOLDER_TRANSCRIPTS = {
    "no response recorded",
    "no response recorded.",
    "no transcript recorded",
    "no transcript recorded.",
}


def fingerprint_transcript(transcript: str) -> str:
    return hashlib.sha256(transcript.encode("utf-8")).hexdigest()


def evaluation_binding(answer: dict[str, Any], transcript: str) -> dict[str, Any]:
    question = answer.get("question", "") if isinstance(answer.get("question"), str) else ""
    return {
        "interview_id": answer.get("interview_id"),
        "answer_id": answer.get("answer_id"),
        "question_id": answer.get("question_id") or hashlib.sha256(question.encode("utf-8")).hexdigest()[:16],
        "question": question,
        "transcript_sha256": fingerprint_transcript(transcript),
        "transcript_version": answer.get("transcript_version"),
        "rubric_version": RUBRIC_VERSION,
    }


def usable_transcript(transcript: Any) -> str:
    if not isinstance(transcript, str):
        return ""
    cleaned = transcript.strip()
    if cleaned.casefold() in PLACEHOLDER_TRANSCRIPTS:
        return ""
    return cleaned


def _round_score(value: float) -> float:
    return round(min(5.0, max(0.0, value)), 1)


def _excerpt_for(transcript: str, match: re.Match[str] | None) -> str | None:
    if match is None:
        return None
    for sentence in sentences(transcript):
        if match.group(0).casefold() in sentence.casefold():
            return sentence
    return match.group(0)


def _weighted_score(breakdown: dict[str, float]) -> float:
    return round(
        sum(breakdown[dimension] * weight for dimension, weight in _SCORE_WEIGHTS.items()),
        1,
    )


def _empty_feedback(question: str, interview_type: str, binding: dict[str, Any]) -> dict[str, Any]:
    rubric = get_question_rubric(question, interview_type)
    return {
        "what_worked": [],
        "what_to_improve": [
            "No usable answer transcript was captured, so answer quality could not be assessed. Correct the transcript or retry this answer."
        ],
        "suggestion": "Check the recording or transcript before interpreting this score.",
        "structure": {
            "situation": False,
            "task": False,
            "action": False,
            "result": False,
        },
        "structure_applicable": rubric["category"] in {"behavioral", "project_based"},
        "structure_assessed": False,
        "accuracy_assessment": {
            "status": "not_assessed",
            "explanation": "No transcript was available to review.",
            "claims_to_verify": [],
        },
        "verbal_confidence_score": None,
        "verbal_confidence_observations": [
            "No transcript was available for verbal presentation analysis."
        ],
        "answer_status": "not_answered",
        "score": None,
        "score_breakdown": None,
        "score_basis": "No transcript was available; no answer score can be estimated.",
        "evaluation_method": "not_evaluated",
        "rubric": rubric,
        "evidence": [],
        "missing_concepts": [],
        "assessment_summary": "No usable transcript was available, so answer quality was not assessed.",
        "practice_task": "Check the recording and correct or retry the transcript before using this result.",
        "retry_goal": "Provide a transcript that captures the complete answer.",
        "answer_outline": [],
        "improved_example": None,
        "evaluation_binding": binding,
        "framework_analysis": {
            "framework_type": "star" if rubric["category"] in {"behavioral", "project_based"} else "technical" if rubric["category"] in {"technical", "conceptual"} else "situational",
            "framework_name": "STAR Behavioral Framework" if rubric["category"] in {"behavioral", "project_based"} else "Technical Assessment Framework" if rubric["category"] in {"technical", "conceptual"} else "Situational Decision Framework",
            "summary": "No usable transcript was available to assess answer framework components.",
            "components": [],
        },
        "rubric_diagnostics": [],
        "limitations": [
            "Feedback was not invented because the source transcript is empty or unavailable."
        ],
    }


def _unknown_feedback(
    question: str,
    transcript: str,
    interview_type: str,
    diagnostics: dict[str, Any],
    binding: dict[str, Any],
) -> dict[str, Any]:
    rubric = diagnostics["rubric"]
    is_definition_question = rubric["category"] == "conceptual" or bool(
        re.search(r"\b(what is|define|explain)\b", question, re.IGNORECASE)
    )
    suggestion = (
        "For a definition question, define the concept in one sentence, explain how or "
        "why it matters, and give a short example."
        if is_definition_question
        else "Give a direct answer first, then support it with a specific reason, example, or action."
    )
    breakdown = {
        "relevance": 0.0,
        "substance": 0.0,
        "supporting_detail": 0.0,
        "clarity": 0.0,
    }
    return {
        "what_worked": [],
        "what_to_improve": [
            "You stated that you do not know the answer, so the answer provides no explanation or evidence that addresses the question. Prepare a direct answer or relevant concepts for this topic."
        ],
        "suggestion": suggestion,
        "structure": {
            "situation": False,
            "task": False,
            "action": False,
            "result": False,
        },
        "structure_applicable": rubric["category"] in {"behavioral", "project_based"},
        "structure_assessed": False,
        "accuracy_assessment": {
            "status": "not_assessed",
            "explanation": (
                "Candidate indicated they do not know the answer; no technical claims were made."
            ),
            "claims_to_verify": [],
        },
        "verbal_confidence_score": None,
        "verbal_confidence_observations": [
            "No verbal presentation estimate was generated for an unknown answer."
        ],
        "answer_status": "answered",
        "score": 0.0,
        "score_breakdown": breakdown,
        "score_basis": (
            "Local NLP evaluation: explicit statement of not knowing the answer receives a score of 0 across relevance, context/substance, supporting detail, and clarity."
        ),
        "evaluation_method": "transcript_heuristic",
        "rubric": rubric,
        "evidence": diagnostics["evidence"],
        "missing_concepts": diagnostics["missing_concepts"],
        "assessment_summary": (
            f"The transcript explicitly states the answer is unknown; "
            f"the {rubric['category']} rubric is scored 0.0 across all dimensions."
        ),
        "practice_task": (
            "Practice a direct opening answer, then add one explanation and one example "
            "you can support."
        ),
        "retry_goal": "Attempt the question with a supported explanation instead of passing.",
        "answer_outline": [
            "State what you know.",
            "Explain the reasoning or decision.",
            "Give one example or identify what you would verify.",
        ],
        "improved_example": _illustrative_example(question, rubric["category"], []),
        "evaluation_binding": binding,
        "framework_analysis": {
            "framework_type": "star" if rubric["category"] in {"behavioral", "project_based"} else "technical" if rubric["category"] in {"technical", "conceptual"} else "situational",
            "framework_name": "STAR Behavioral Framework" if rubric["category"] in {"behavioral", "project_based"} else "Technical Assessment Framework" if rubric["category"] in {"technical", "conceptual"} else "Situational Decision Framework",
            "summary": "Candidate stated they do not know the answer; framework components were not demonstrated.",
            "components": [
                {
                    "code": "—",
                    "label": "Not Answered",
                    "title": "Unanswered Question",
                    "prompt": "Candidate stated they do not know the answer",
                    "status": "Needs more detail",
                    "excerpt": None,
                    "explanation": "No technical explanation or behavioral context was provided in the transcript.",
                    "suggestion": suggestion,
                }
            ],
        },
        "rubric_diagnostics": [],
        "limitations": [
            "Scores use local NLP heuristics. Candidate stated they do not know the answer.",
        ],
    }


def _illustrative_example(question: str, category: str, missing: list[str]) -> dict[str, str]:
    focus = ", ".join(missing[:3]) if missing else "the asked concept"
    if category == "behavioral":
        text = (
            f"When {question.rstrip('?').lower()}, I would name a specific situation, "
            "state my responsibility, describe the action I took, and close with a "
            "measured outcome I can support."
        )
    elif category == "project_based":
        text = (
            "I would outline the project's goal, my role, the approach I chose, and "
            "one result or lesson, without inventing metrics I cannot support."
        )
    elif category in {"problem_solving", "situational"}:
        text = (
            "I would restate the goal and constraints, choose a first diagnostic step, "
            "name the main risk, and say how I would verify the fix."
        )
    elif category in {"technical", "conceptual"}:
        text = (
            f"I would define {focus} in one sentence, explain the mechanism, and give "
            "one example plus a trade-off. This is a structure prompt, not a claim that "
            "the content is factually verified."
        )
    else:
        text = (
            "I would answer the question directly, then add one specific reason and one "
            "concrete example from my experience."
        )
    return {
        "label": "Illustrative example — not the candidate's answer",
        "text": text,
    }


def _clarity_score(transcript: str, metrics: dict[str, Any], word_count: int) -> float:
    sentence_list = sentences(transcript)
    if word_count < 8:
        return 1.5
    score = 3.2
    if 1 <= len(sentence_list) <= 6:
        score += 0.6
    if word_count >= 12 and not transcript.strip().endswith((",", "and", "so")):
        score += 0.3
    filler_rate = metrics.get("filler_rate_per_minute")
    duration = metrics.get("duration_seconds")
    if isinstance(duration, (int, float)) and duration > 0 and isinstance(filler_rate, (int, float)):
        if filler_rate >= 12:
            score -= 0.8
        elif filler_rate >= 6:
            score -= 0.4
    return _round_score(score)


def _analyze_framework(
    question: str,
    transcript: str,
    category: str,
    diagnostics: dict[str, Any],
    action_match: re.Match[str] | None,
    reasoning_match: re.Match[str] | None,
    number_match: re.Match[str] | None,
    tool_match: re.Match[str] | None,
    result_is_keyword_only: bool,
) -> dict[str, Any]:
    transcript_sentences = sentences(transcript)

    def find_sentence_with(pattern: re.Pattern[str]) -> str | None:
        for s in transcript_sentences:
            if pattern.search(s):
                return s
        return None

    if category in {"behavioral", "project_based"}:
        # STAR Behavioral Framework
        situation_pat = re.compile(
            r"\b(when|while|at (?:my|the|our)|in (?:my|our)|during|there was|"
            r"faced with|noticed|discovered|found (?:an?|that)|our team|context was|"
            r"problem was|scenario was)\b",
            re.IGNORECASE,
        )
        task_pat = re.compile(
            r"\b(my role|my responsibility|responsible for|tasked with|needed to|"
            r"had to|goal was|objective was|my job was|decided to|assigned to|"
            r"challenge was)\b",
            re.IGNORECASE,
        )

        situation_sent = find_sentence_with(situation_pat)
        if situation_sent:
            s_status = "Evidence found"
            s_explanation = f"Background context or triggering problem identified: “{situation_sent}”."
            s_suggestion = None
            s_excerpt = situation_sent
        else:
            s_status = "Needs more detail"
            s_excerpt = None
            s_explanation = "No explicit background scenario, timeframe, or initiating challenge detected."
            s_suggestion = "Open by establishing where and when this occurred, and what specific problem prompted your action."

        task_sent = find_sentence_with(task_pat)
        if task_sent:
            t_status = "Evidence found"
            t_explanation = f"Individual responsibility or target objective stated: “{task_sent}”."
            t_suggestion = None
            t_excerpt = task_sent
        else:
            t_status = "Needs more detail"
            t_excerpt = None
            t_explanation = "Your specific individual ownership or assignment was not clearly distinguished from general team activity."
            t_suggestion = "Explicitly define what you personally were held accountable for delivering or resolving."

        if action_match:
            a_excerpt = _excerpt_for(transcript, action_match)
            a_status = "Evidence found"
            a_explanation = f"Active first-person operational action stated: “{a_excerpt}”."
            a_suggestion = None
        else:
            a_status = "Needs more detail"
            a_excerpt = None
            a_explanation = "Concrete first-person actions were limited or described primarily in passive voice."
            a_suggestion = "State the exact steps you personally executed using decisive active verbs (e.g. 'I designed', 'I benchmarked')."

        if number_match and not result_is_keyword_only:
            num_sent = find_sentence_with(_NUMBER_PATTERN)
            r_status = "Evidence found"
            r_excerpt = num_sent or number_match.group(0)
            r_explanation = f"Quantified outcome or measurable indicator cited ({number_match.group(0)})."
            r_suggestion = None
        elif result_is_keyword_only or _RESULT_WORD_ONLY.search(transcript):
            r_status = "Needs more detail"
            r_excerpt = None
            r_explanation = "An outcome was referenced qualitatively, but without verifiable metrics, baseline comparisons, or lasting impact."
            r_suggestion = "Quantify the before-and-after outcome with concrete percentages, latency reduction, cost savings, or user adoption."
        else:
            r_status = "Needs more detail"
            r_excerpt = None
            r_explanation = "No concrete resolution, measured metric, or verified takeaway was detected."
            r_suggestion = "Conclude your answer with the measurable outcome of your action and what you learned from the experience."

        return {
            "framework_type": "star",
            "framework_name": "STAR Behavioral Framework",
            "summary": "Evaluates structured storytelling for past behavioral experience: Situation, Task, Action, and Result.",
            "components": [
                {
                    "code": "S",
                    "label": "Situation",
                    "title": "Context & Challenge",
                    "prompt": "What was the context or problem?",
                    "status": s_status,
                    "excerpt": s_excerpt,
                    "explanation": s_explanation,
                    "suggestion": s_suggestion,
                },
                {
                    "code": "T",
                    "label": "Task",
                    "title": "Role & Ownership",
                    "prompt": "What was the candidate responsible for?",
                    "status": t_status,
                    "excerpt": t_excerpt,
                    "explanation": t_explanation,
                    "suggestion": t_suggestion,
                },
                {
                    "code": "A",
                    "label": "Action",
                    "title": "Direct Action Taken",
                    "prompt": "What did the candidate personally do?",
                    "status": a_status,
                    "excerpt": a_excerpt,
                    "explanation": a_explanation,
                    "suggestion": a_suggestion,
                },
                {
                    "code": "R",
                    "label": "Result",
                    "title": "Impact & Measurable Outcome",
                    "prompt": "What happened, and what evidence or measurable outcome supports the claim?",
                    "status": r_status,
                    "excerpt": r_excerpt,
                    "explanation": r_explanation,
                    "suggestion": r_suggestion,
                },
            ],
        }

    elif category in {"technical", "conceptual"}:
        # Technical Answer Framework
        coverage = diagnostics.get("concept_coverage", {})
        found_terms = coverage.get("found", [])

        if found_terms:
            t1_excerpt = next(
                (s for s in transcript_sentences if any(t.casefold() in s.casefold() for t in found_terms)),
                None,
            )
            t1_status = "Evidence found"
            t1_explanation = f"Question concepts addressed directly: {', '.join(found_terms[:3])}."
            t1_suggestion = None
        else:
            t1_excerpt = None
            t1_status = "Needs more detail"
            t1_explanation = "Core question terminology was not directly defined or restated."
            t1_suggestion = "Begin with a direct, single-sentence definition or problem statement."

        if tool_match or action_match:
            t2_excerpt = _excerpt_for(transcript, tool_match or action_match)
            t2_status = "Evidence found"
            t2_explanation = f"Specific mechanisms, tooling, or architectural choices referenced: “{t2_excerpt}”."
            t2_suggestion = None
        else:
            t2_excerpt = None
            t2_status = "Needs more detail"
            t2_explanation = "Technical components or implementation mechanisms were not concretely named."
            t2_suggestion = "Name the specific algorithms, frameworks, or data pipelines you would employ."

        if reasoning_match:
            t3_excerpt = _excerpt_for(transcript, reasoning_match)
            t3_status = "Evidence found"
            t3_explanation = f"Causal technical reasoning ('because', 'so that') identified in: “{t3_excerpt}”."
            t3_suggestion = None
        else:
            t3_excerpt = None
            t3_status = "Needs more detail"
            t3_explanation = "Lacks explicit causal reasoning explaining why the approach is effective or why trade-offs exist."
            t3_suggestion = "Explain the underlying mechanism and evaluate trade-offs (e.g. latency vs. throughput, accuracy vs. memory)."

        test_pat = re.compile(r"\b(test|testing|validate|validation|verify|verification|benchmark|metric|monitor|eval|confusion|log)\b", re.I)
        test_sent = find_sentence_with(test_pat)
        if test_sent:
            t4_excerpt = test_sent
            t4_status = "Evidence found"
            t4_explanation = f"Validation, testing, or monitoring strategy referenced: “{test_sent}”."
            t4_suggestion = None
        else:
            t4_excerpt = None
            t4_status = "Needs more detail"
            t4_explanation = "No explicit testing, validation, benchmarking, or production monitoring was described."
            t4_suggestion = "Detail how you would validate correctness, benchmark performance, or detect regressions."

        edge_pat = re.compile(r"\b(risk|limit|limitation|fail|failure|edge case|leakage|drift|scale|deadlock|bottleneck|constraint)\b", re.I)
        edge_sent = find_sentence_with(edge_pat)
        if edge_sent:
            t5_excerpt = edge_sent
            t5_status = "Evidence found"
            t5_explanation = f"System constraints, failure modes, or edge conditions recognized: “{edge_sent}”."
            t5_suggestion = None
        else:
            t5_excerpt = None
            t5_status = "Needs more detail"
            t5_explanation = "Boundary conditions, data leakage risks, or failure modes were not discussed."
            t5_suggestion = "Identify key failure modes, data drift risks, or scalability boundaries."

        return {
            "framework_type": "technical",
            "framework_name": "Technical Assessment Framework",
            "summary": "Evaluates technical depth across problem framing, architecture, trade-off reasoning, validation, and risks.",
            "components": [
                {
                    "code": "1",
                    "label": "Understanding",
                    "title": "Problem Understanding & Principles",
                    "prompt": "Core concept definition and architectural boundaries",
                    "status": t1_status,
                    "excerpt": t1_excerpt,
                    "explanation": t1_explanation,
                    "suggestion": t1_suggestion,
                },
                {
                    "code": "2",
                    "label": "Approach",
                    "title": "Proposed Approach & Architecture",
                    "prompt": "Tools, design patterns, and pipeline implementation",
                    "status": t2_status,
                    "excerpt": t2_excerpt,
                    "explanation": t2_explanation,
                    "suggestion": t2_suggestion,
                },
                {
                    "code": "3",
                    "label": "Reasoning",
                    "title": "Technical Reasoning & Trade-offs",
                    "prompt": "Why the approach works and comparative trade-offs",
                    "status": t3_status,
                    "excerpt": t3_excerpt,
                    "explanation": t3_explanation,
                    "suggestion": t3_suggestion,
                },
                {
                    "code": "4",
                    "label": "Validation",
                    "title": "Validation & Verification",
                    "prompt": "Benchmarking, test suites, and monitoring strategy",
                    "status": t4_status,
                    "excerpt": t4_excerpt,
                    "explanation": t4_explanation,
                    "suggestion": t4_suggestion,
                },
                {
                    "code": "5",
                    "label": "Limitations",
                    "title": "Edge Cases, Risks & Failure Modes",
                    "prompt": "System failure handling, risks, or boundary conditions",
                    "status": t5_status,
                    "excerpt": t5_excerpt,
                    "explanation": t5_explanation,
                    "suggestion": t5_suggestion,
                },
            ],
        }

    else:
        # Situational / Decision Framework
        coverage = diagnostics.get("concept_coverage", {})
        found_terms = coverage.get("found", [])

        if found_terms:
            s1_excerpt = next(
                (s for s in transcript_sentences if any(t.casefold() in s.casefold() for t in found_terms)),
                None,
            )
            s1_status = "Evidence found"
            s1_explanation = f"Question parameters and objectives framed: {', '.join(found_terms[:3])}."
            s1_suggestion = None
        else:
            s1_excerpt = None
            s1_status = "Needs more detail"
            s1_explanation = "Initial situation constraints or trade-off parameters not explicitly defined."
            s1_suggestion = "Restate the core objective and business constraints before detailing your decision."

        if action_match or tool_match:
            s2_excerpt = _excerpt_for(transcript, action_match or tool_match)
            s2_status = "Evidence found"
            s2_explanation = f"Concrete diagnostic or decision action articulated: “{s2_excerpt}”."
            s2_suggestion = None
        else:
            s2_excerpt = None
            s2_status = "Needs more detail"
            s2_explanation = "Lacks an explicit, prioritized first action."
            s2_suggestion = "State the first concrete action you would take and why you prioritized it."

        risk_pat = re.compile(r"\b(risk|loss|cost|leakage|security|impact|blast radius|drift|safeguard|tradeoff)\b", re.I)
        risk_sent = find_sentence_with(risk_pat)
        if risk_sent:
            s3_excerpt = risk_sent
            s3_status = "Evidence found"
            s3_explanation = f"Risk factors, business costs, or safeguards addressed: “{risk_sent}”."
            s3_suggestion = None
        else:
            s3_excerpt = None
            s3_status = "Needs more detail"
            s3_explanation = "Operational risks, false-positive costs, or safeguards were not evaluated."
            s3_suggestion = "Explicitly assess risks to production stability, cost, or data integrity."

        eval_pat = re.compile(r"\b(verify|test|metric|monitor|threshold|measure|eval|check|validate)\b", re.I)
        eval_sent = find_sentence_with(eval_pat)
        if eval_sent or number_match:
            s4_excerpt = eval_sent or (number_match.group(0) if number_match else None)
            s4_status = "Evidence found"
            s4_explanation = f"Decision verification criteria or measurement cited: “{s4_excerpt}”."
            s4_suggestion = None
        else:
            s4_excerpt = None
            s4_status = "Needs more detail"
            s4_explanation = "No verification metric or post-decision monitoring was described."
            s4_suggestion = "Specify how you will verify that the decision achieved the desired outcome."

        return {
            "framework_type": "situational",
            "framework_name": "Situational Decision Framework",
            "summary": "Evaluates problem framing, prioritized decision-making, risk awareness, and post-resolution verification.",
            "components": [
                {
                    "code": "1",
                    "label": "Framing",
                    "title": "Goal & Operational Constraints",
                    "prompt": "Framing objectives, trade-offs, and boundary constraints",
                    "status": s1_status,
                    "excerpt": s1_excerpt,
                    "explanation": s1_explanation,
                    "suggestion": s1_suggestion,
                },
                {
                    "code": "2",
                    "label": "Decision",
                    "title": "Prioritized Decision & Action",
                    "prompt": "First diagnostic or architectural step and its rationale",
                    "status": s2_status,
                    "excerpt": s2_excerpt,
                    "explanation": s2_explanation,
                    "suggestion": s2_suggestion,
                },
                {
                    "code": "3",
                    "label": "Risk",
                    "title": "Risk Awareness & Safeguards",
                    "prompt": "Evaluation of business costs, failure points, and blast radius",
                    "status": s3_status,
                    "excerpt": s3_excerpt,
                    "explanation": s3_explanation,
                    "suggestion": s3_suggestion,
                },
                {
                    "code": "4",
                    "label": "Verification",
                    "title": "Verification & Metrics",
                    "prompt": "How outcomes are measured, verified, and monitored",
                    "status": s4_status,
                    "excerpt": s4_excerpt,
                    "explanation": s4_explanation,
                    "suggestion": s4_suggestion,
                },
            ],
        }


def _build_rubric_diagnostics(
    relevance: float,
    relevance_raw: float,
    coverage_ratio: float,
    relevance_info: dict[str, Any],
    coverage: dict[str, Any],
    substance: float,
    reasoning_match: re.Match[str] | None,
    action_match: re.Match[str] | None,
    supporting: float,
    tool_match: re.Match[str] | None,
    number_match: re.Match[str] | None,
    clarity: float,
    word_count: int,
    metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        {
            "dimension": "relevance",
            "label": "Relevance",
            "score": relevance,
            "scale": 5.0,
            "weight_pct": 25,
            "rule": f"Evaluated from lexical term overlap ({relevance_raw:.2f}) and question concept coverage ({coverage_ratio:.0%}).",
            "evidence_detected": coverage.get("found", [])[:4],
            "evidence_missing": coverage.get("missing", [])[:4],
            "explanation": (
                f"Transcript included {len(coverage.get('found', []))} of {len(coverage.get('expected', []))} core terms from the question."
                if coverage.get("found")
                else "Limited vocabulary overlap with the specific terms in the question."
            ),
            "limitation": relevance_info.get("limitation", "Lexical matching measures vocabulary overlap, not validated semantic understanding."),
        },
        {
            "dimension": "substance",
            "label": "Substance & Reasoning",
            "score": substance,
            "scale": 5.0,
            "weight_pct": 35,
            "rule": "Evaluated based on causal reasoning markers and operational action verbs, gated by question relevance.",
            "evidence_detected": (
                ([reasoning_match.group(0)] if reasoning_match else [])
                + ([action_match.group(0)] if action_match else [])
            ),
            "evidence_missing": ["Causal connectors ('because', 'so that')"] if not reasoning_match else [],
            "explanation": (
                "Transcript contains explicit causal connectors or action reasoning."
                if reasoning_match
                else "Response states claims without explicit causal connectors ('because', 'so that', 'in order to')."
            ),
            "limitation": "Local heuristics detect linguistic connectors but cannot verify whether technical claims are factually true.",
        },
        {
            "dimension": "supporting_detail",
            "label": "Supporting Detail",
            "score": supporting,
            "scale": 5.0,
            "weight_pct": 25,
            "rule": "Evaluated on presence of specific domain tools, libraries, architectural concepts, and quantifiable values.",
            "evidence_detected": (
                ([tool_match.group(0)] if tool_match else [])
                + ([number_match.group(0)] if number_match else [])
            ),
            "evidence_missing": ["Specific named tools, libraries, or numbers"] if not tool_match and not number_match else [],
            "explanation": (
                "Contains specific domain terminology or quantifiable metrics."
                if tool_match or number_match
                else "General conceptual description without specific tool names or numerical metrics."
            ),
            "limitation": "Pattern matching checks for recognized domain terms and numbers; it does not assess system architecture depth.",
        },
        {
            "dimension": "clarity",
            "label": "Clarity & Structure",
            "score": clarity,
            "scale": 5.0,
            "weight_pct": 15,
            "rule": f"Evaluated from sentence counts, word volume ({word_count} words), and filler word frequency.",
            "evidence_detected": [f"{word_count} words spoken"] + ([f"{metrics['filler_count']} fillers"] if metrics.get("filler_count") else []),
            "evidence_missing": [],
            "explanation": (
                "Cadence and phrasing are clear with low filler density."
                if (metrics.get("filler_rate_per_minute") or 0) < 6
                else "Noticeable filler word rate detected in transcript."
            ),
            "limitation": "Derived from transcript text analysis; audio duration used where available.",
        },
    ]


def evaluate_answer_locally(
    answer: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    question = answer.get("question", "") if isinstance(answer.get("question"), str) else ""
    interview_type = (
        answer.get("interview_type", "")
        if isinstance(answer.get("interview_type"), str)
        else ""
    )
    transcript = usable_transcript(answer.get("transcript", ""))
    binding = evaluation_binding(answer, transcript)
    if not transcript:
        return _empty_feedback(question, interview_type, binding)

    diagnostics = transcript_diagnostics(question, transcript, interview_type)
    word_count = int(metrics.get("word_count") or len(_WORD_PATTERN.findall(transcript)))
    is_uncertain = bool(_UNCERTAINTY_PATTERN.search(transcript))
    action_match = _ACTION_PATTERN.search(transcript)
    reasoning_match = _REASONING_PATTERN.search(transcript)
    if is_uncertain and (word_count <= 35 or (not action_match and not reasoning_match and word_count <= 60)):
        return _unknown_feedback(question, transcript, interview_type, diagnostics, binding)

    rubric = diagnostics["rubric"]
    category = rubric["category"]
    relevance_info = diagnostics["semantic_relevance"]
    coverage = diagnostics["concept_coverage"]
    relevance_raw = float(relevance_info["score"])
    coverage_ratio = float(coverage["coverage"])
    relevance = _round_score(min(5.0, (0.55 * relevance_raw + 0.45 * coverage_ratio) * 5.8))
    
    action_match = _ACTION_PATTERN.search(transcript)
    reasoning_match = _REASONING_PATTERN.search(transcript)
    number_match = _NUMBER_PATTERN.search(transcript)
    tool_match = _SPECIFIC_TOOL_PATTERN.search(transcript)
    result_is_keyword_only = bool(_RESULT_WORD_ONLY.search(transcript)) and not (
        number_match or reasoning_match
    )

    has_substantive_content = (action_match is not None) or (reasoning_match is not None) or (tool_match is not None) or (number_match is not None)
    if category in {"behavioral", "project_based", "situational", "problem_solving"}:
        if has_substantive_content and word_count >= 20:
            relevance = max(relevance, 2.5)
            if (action_match and (number_match or tool_match)) and word_count >= 35:
                relevance = max(relevance, 3.5)
    elif category in {"technical", "conceptual"}:
        if tool_match and (reasoning_match or word_count >= 25):
            relevance = max(relevance, 2.5)

    if coverage_ratio == 0 and relevance_raw < 0.10 and not has_substantive_content:
        relevance = min(relevance, 1.0)
    elif coverage_ratio == 0 and relevance_raw < 0.08:
        relevance = min(relevance, 1.2)

    substance_scale = max(0.45, min(1.0, (relevance + 1.2) / 4.0))
    if coverage.get("keyword_stuffing_detected"):
        relevance = min(relevance, 1.0)
        substance_scale = 0.35

    substance = 1.4
    if reasoning_match:
        substance += 1.4
    if action_match and category in {"behavioral", "project_based", "problem_solving"}:
        substance += 1.0
    if coverage_ratio >= 0.35:
        substance += 0.8
    tool_hits = {m.casefold() for m in _SPECIFIC_TOOL_PATTERN.findall(transcript)}
    if tool_match and category in {"technical", "conceptual", "project_based", "problem_solving", "situational"}:
        substance += 0.6
    if len(tool_hits) >= 2 and category in {"technical", "conceptual", "project_based", "problem_solving", "situational"}:
        substance += 0.7
    if word_count >= 14 and len(sentences(transcript)) >= 1 and not coverage.get("keyword_stuffing_detected"):
        substance += 0.3
    substance *= substance_scale
    if coverage.get("keyword_stuffing_detected"):
        substance = min(substance, 1.2)
    substance = _round_score(substance)

    supporting = 1.3
    if number_match:
        supporting += 1.2
    if tool_match:
        supporting += 1.0
    if len(tool_hits) >= 2:
        supporting += 0.4
    if action_match:
        supporting += 0.7
    if category in {"technical", "conceptual", "problem_solving", "situational"} and not number_match and coverage_ratio >= 0.35 and word_count >= 16:
        supporting += 0.7
    if any(len(token) > 8 for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]+", transcript)):
        supporting += 0.3
    supporting_scale = max(0.45, min(1.0, (relevance + 1.2) / 4.0))
    supporting *= supporting_scale
    if coverage.get("keyword_stuffing_detected"):
        supporting = min(supporting, 1.2)
    supporting = _round_score(min(supporting, 4.6 if relevance >= 2.0 else 2.6))

    transcript_quality = diagnostics.get("transcript_quality") or {}
    clarity = _clarity_score(transcript, metrics, word_count)
    if relevance < 1.0 or transcript_quality.get("status") == "poor":
        clarity = min(clarity, 2.5)

    breakdown = {
        "relevance": relevance,
        "substance": substance,
        "supporting_detail": supporting,
        "clarity": clarity,
    }
    score = _weighted_score(breakdown)

    worked: list[str] = []
    improvements: list[str] = []
    evidence = list(diagnostics["evidence"])

    action_excerpt = _excerpt_for(transcript, action_match)
    reasoning_excerpt = _excerpt_for(transcript, reasoning_match)
    if action_match and action_excerpt and not result_is_keyword_only:
        worked.append(f"Described a first-person action in “{action_excerpt}”.")
    if reasoning_excerpt and relevance >= 1.5:
        worked.append(f"Included an explicit reason in “{reasoning_excerpt}”.")
    if coverage["found"] and relevance >= 1.5:
        found = ", ".join(coverage["found"][:4])
        worked.append(f"Used question-relevant terms ({found}).")
    if number_match and relevance >= 2:
        worked.append(f"Included a specific quantity (“{number_match.group(0)}”).")

    if relevance <= 1.5:
        improvements.append(
            "The local relevance check found little overlap with this question. "
            "Restate the asked topic before adding extra detail."
        )
    if coverage["missing"] and category in {"technical", "conceptual", "problem_solving", "situational"}:
        missing = ", ".join(coverage["missing"][:4])
        improvements.append(
            f"The question appears to ask about {missing}; those terms were not found in the transcript."
        )
    if category in {"behavioral", "project_based"} and not action_match:
        improvements.append(
            "Make your personal contribution explicit: what did you do, rather than only describing the team?"
        )
    if category in {"behavioral", "project_based"} and result_is_keyword_only:
        improvements.append(
            "Close with a supported outcome. Naming the word “result” is not evidence of impact."
        )
    elif category in {"behavioral", "project_based"} and not number_match:
        improvements.append(
            "Close with the outcome of your action. Add a measured before-and-after result if you have one."
        )
    if category in {"technical", "conceptual"} and not reasoning_match:
        improvements.append(
            "Explain why the approach works, not only what it is called. Local review cannot verify technical correctness."
        )
    if category in {"problem_solving", "situational"} and not reasoning_match:
        improvements.append(
            "State the first action you would take and why, then how you would verify it."
        )
    filler_names = metrics.get("fillers") if isinstance(metrics.get("fillers"), dict) else {}
    if metrics.get("filler_count") and filler_names:
        named = ", ".join(f"{word} ({count})" for word, count in filler_names.items())
        improvements.append(
            f"Possible filler words detected: {named}. If these were spoken as fillers, replace them with a brief pause."
        )
    if word_count < 12:
        improvements.append(
            f"The transcript contains {word_count} words, which is limited evidence for assessing reasoning."
        )

    unique_improvements = list(dict.fromkeys(improvements))[:3]
    if not unique_improvements:
        unique_improvements = [
            "The local review cannot judge full meaning; make the main point and one supporting detail explicit."
        ]

    if category == "behavioral":
        suggestion = (
            "For this behavioral question, briefly set the situation and your responsibility, "
            "then explain your own actions and the resulting impact."
        )
        outline = ["Situation and responsibility", "Your action and reasoning", "Outcome or lesson"]
    elif category == "project_based":
        suggestion = (
            "Walk through the project's goal, your role, the approach, and one outcome you can support."
        )
        outline = ["Goal and constraints", "Your contribution", "Approach", "Outcome"]
    elif category == "technical":
        suggestion = (
            "A local transcript-only review cannot verify technical correctness. In a retry, "
            "state the concept, explain why it works, then test it with an example or trade-off."
        )
        outline = ["Direct response", "Reasoning or decision", "Example, trade-off, or validation"]
    elif category == "conceptual":
        suggestion = (
            "Define the concept, explain the mechanism, and give one example. Correctness is not verified locally."
        )
        outline = ["Definition", "How it works", "Example or contrast"]
    elif category in {"problem_solving", "situational"}:
        suggestion = (
            "Frame the goal and constraints, explain your first action and why, then state "
            "the risks you would check and how you would verify the outcome."
        )
        outline = ["Goal and constraints", "First action and why", "Risk and verification"]
    elif category == "hr":
        suggestion = (
            "Answer the specific question directly, then connect your reason to one detail "
            "from your own goals or experience."
        )
        outline = ["Direct answer", "Specific reason", "Link to the role"]
    else:
        suggestion = (
            "Lead with your main point, then give the reason and one specific supporting detail."
        )
        outline = ["Direct response", "Reasoning or decision", "Example, trade-off, or validation"]

    limitations = [
        "Local evaluation uses question rubrics, semantic relevance, and concept coverage. "
        "Local heuristics cannot verify whether technical statements or personal claims are factually correct. "
        "Select 'Re-run AI review' for Gemini AI review.",
        relevance_info["limitation"],
    ]
    if transcript_quality.get("needs_review") and transcript_quality.get("warning"):
        limitations.append(transcript_quality["warning"])
    duration = metrics.get("duration_seconds")
    if not (isinstance(duration, (int, float)) and duration > 0):
        speech_note = "Speech pacing was not scored because a reliable duration was not available."
        limitations.append(speech_note)

    framework_analysis = _analyze_framework(
        question=question,
        transcript=transcript,
        category=category,
        diagnostics=diagnostics,
        action_match=action_match,
        reasoning_match=reasoning_match,
        number_match=number_match,
        tool_match=tool_match,
        result_is_keyword_only=result_is_keyword_only,
    )
    rubric_diagnostics = _build_rubric_diagnostics(
        relevance=relevance,
        relevance_raw=relevance_raw,
        coverage_ratio=coverage_ratio,
        relevance_info=relevance_info,
        coverage=coverage,
        substance=substance,
        reasoning_match=reasoning_match,
        action_match=action_match,
        supporting=supporting,
        tool_match=tool_match,
        number_match=number_match,
        clarity=clarity,
        word_count=word_count,
        metrics=metrics,
    )

    return {
        "what_worked": worked,
        "what_to_improve": unique_improvements,
        "suggestion": suggestion,
        "structure": {
            "situation": False,
            "task": False,
            "action": action_match is not None,
            "result": bool(number_match) and not result_is_keyword_only,
        },
        "structure_applicable": category in {"behavioral", "project_based"},
        "structure_assessed": False,
        "framework_analysis": framework_analysis,
        "rubric_diagnostics": rubric_diagnostics,
        "accuracy_assessment": {
            "status": "not_assessed",
            "explanation": (
                "An AI factuality assessment is not available for this answer during local evaluation. "
                "Local heuristics cannot determine whether "
                "technical claims or personal-experience statements are true. "
                "Use 'Re-run AI review' for full Gemini verification."
            ),
            "claims_to_verify": [],
        },
        "verbal_confidence_score": None,
        "verbal_confidence_observations": [
            "Verbal delivery observations are generated from transcript text, not a psychological assessment."
        ],
        "answer_status": "answered",
        "score": score,
        "score_breakdown": breakdown,
        "score_basis": (
            f"Local {category} rubric: relevance {relevance}/5 from {relevance_info['backend']} "
            f"similarity {relevance_raw:.2f} and concept coverage {coverage_ratio:.0%}; "
            "substance and detail are gated by relevance so length or keywords alone cannot "
            "produce a high score. Technical correctness was not evaluated."
        ),
        "evaluation_method": "transcript_heuristic",
        "rubric": rubric,
        "evidence": evidence,
        "missing_concepts": coverage["missing"],
        "assessment_summary": (
            f"Local {category} evaluation of this question and transcript. "
            "Factual claims were not verified."
        ),
        "practice_task": (
            f"Re-answer this question in under two minutes. Cover: "
            f"{', '.join(coverage['missing'][:3]) or 'the asked concept'}, "
            "plus one reason and one concrete detail."
        ),
        "retry_goal": (
            "Make the answer's main point explicit and add one question-relevant reason or example."
        ),
        "answer_outline": outline,
        "improved_example": _illustrative_example(question, category, coverage["missing"]),
        "evaluation_binding": binding,
        "transcript_quality": transcript_quality,
        "limitations": limitations,
    }


def evaluate_interview_locally(
    answers: list[dict[str, Any]],
    difficulty: str = "medium",
) -> dict[str, Any]:
    """
    Path A: Automatic local evaluation.
    Evaluates all answers deterministically using local heuristics with ZERO Gemini calls.
    Computes overall performance, sub-scores, strengths, improvements, next steps,
    and returns a complete report dictionary immediately.
    """
    from app.services.ai_grader import _transcript_metrics, _transcript_sub_scores

    feedbacks = []
    scores = []
    metrics_list = []

    for answer in answers:
        metrics = _transcript_metrics(answer)
        metrics["difficulty"] = difficulty
        speech_features = answer.get("speech_features")
        if isinstance(speech_features, dict):
            metrics["speech_analysis"] = speech_features
        feedback = evaluate_answer_locally(answer, metrics)
        score = feedback.get("score")
        scores.append(score)
        feedbacks.append(feedback)
        metrics_list.append(metrics)

    valid_scores = [
        s for s in scores
        if isinstance(s, (int, float)) and not isinstance(s, bool)
    ]
    overall_score = round(sum(valid_scores) / len(valid_scores), 1) if valid_scores else None

    sub_scores = _transcript_sub_scores(feedbacks)

    strengths = list(dict.fromkeys(
        w for fb in feedbacks for w in fb.get("what_worked", []) if isinstance(w, str) and w
    ))[:5]
    if not strengths:
        strengths = ["Completed interview responses recorded and locally evaluated."]

    improvements = list(dict.fromkeys(
        imp for fb in feedbacks for imp in fb.get("what_to_improve", []) if isinstance(imp, str) and imp
    ))[:5]
    if not improvements:
        improvements = ["Elaborate on specific technical decisions, outcomes, and reasoning."]

    next_steps = list(dict.fromkeys(
        fb.get("suggestion") for fb in feedbacks if isinstance(fb.get("suggestion"), str) and fb.get("suggestion")
    ))[:5]

    limitations = [
        "Local evaluation uses question rubrics, semantic relevance, and concept coverage. "
        "Local heuristics cannot verify whether technical statements or personal claims are factually correct. "
        "Select 'Re-run AI review' for Gemini AI review."
    ]

    return {
        "overall_score": overall_score,
        "answer_scores": scores,
        "sub_scores": sub_scores,
        "evaluation_method": "transcript_heuristic",
        "limitations": limitations,
        "strengths": strengths,
        "improvements": improvements,
        "next_steps": next_steps,
        "confidence_analysis": {
            "score": None,
            "observations": [
                "Communication observations are based on local transcript analysis. Click 'Re-run AI review' for deeper model analysis."
            ],
            "disclaimer": "These are communication cues based on transcript text, not a psychological assessment.",
        },
        "answer_feedback": feedbacks,
        "answer_metrics": metrics_list,
    }

