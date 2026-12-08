import asyncio
import json
import math
import re
from typing import Any

from google.genai.errors import APIError
from pydantic import ValidationError

from app.schemas.evaluation_schemas import GeminiEvaluationModel
from app.services.gemini_client import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_REQUEST_TIMEOUT_MS,
    generate_content_with_retries,
    get_gemini_model,
)
from app.services.evaluation_rubrics import (
    get_question_rubric,
)
from app.services.local_evaluator import (
    evaluate_answer_locally,
    evaluation_binding,
    usable_transcript,
)

_FILLER_PATTERN = re.compile(r"\b(um+|uh+|erm+|ah+|like|basically|actually)\b", re.IGNORECASE)
_WORD_PATTERN = re.compile(r"\b[\w'-]+\b")
_SUB_SCORE_KEYS = ("nlp_relevance", "nlp_clarity", "speech_pacing", "technical_depth")
_SCORE_WEIGHTS = {
    "relevance": 0.25,
    "substance": 0.35,
    "supporting_detail": 0.25,
    "clarity": 0.15,
}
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
    r"\b(?:i|we)\s+(?:personally\s+)?"
    r"(?:led|built|created|designed|implemented|measured|reduced|improved|fixed|"
    r"used|trained|deployed|tested|analyzed|automated|migrated|launched|negotiated)\b",
    re.IGNORECASE,
)
_RESULT_PATTERN = re.compile(
    r"\b(?:increased|reduced|improved|decreased|cut|grew|saved|delivered|achieved|"
    r"resulted in|led to|reached|enabled)\b",
    re.IGNORECASE,
)
_BEHAVIORAL_QUESTION_PATTERN = re.compile(
    r"\b(?:tell me about|describe a time|give me an example|behavioral|"
    r"challenge|conflict|difficult situation|a time when|"
    r"how (?:did|have|would) you (?:handle|deal with|respond to|manage|resolve)|"
    r"how you handled)\b",
    re.IGNORECASE,
)


def _transcript_metrics(answer: dict[str, Any]) -> dict[str, Any]:
    transcript = usable_transcript(answer.get("transcript", ""))
    words = _WORD_PATTERN.findall(transcript)
    fillers = [
        match.group(0).lower()
        for match in _FILLER_PATTERN.finditer(transcript)
        if _is_filler_match(match, transcript)
    ]
    duration = answer.get("duration_seconds")
    valid_duration = (
        float(duration)
        if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0
        else None
    )
    return {
        "word_count": len(words),
        "duration_seconds": valid_duration,
        "words_per_minute": round(len(words) * 60 / valid_duration, 1) if valid_duration else None,
        "filler_count": len(fillers),
        "filler_rate_per_minute": (
            round(len(fillers) * 60 / valid_duration, 1) if valid_duration else None
        ),
        "fillers": {
            word: fillers.count(word)
            for word in ("um", "uh", "erm", "ah", "like", "basically", "actually")
            if word in fillers
        },
    }


def _is_filler_match(match: re.Match[str], transcript: str) -> bool:
    word = match.group(0).casefold()
    if word in {"um", "uh", "erm", "ah"}:
        return True
    before = transcript[:match.start()].rsplit(".", maxsplit=1)[-1].strip().casefold()
    after = transcript[match.end():].lstrip()
    return (not before or before.endswith(("and", "but", "so"))) and after.startswith(",")


def _fallback_answer_feedback(answer: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    return evaluate_answer_locally(answer, metrics)


def _confidence_summary(feedback: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [
        item["verbal_confidence_score"]
        for item in feedback
        if isinstance(item.get("verbal_confidence_score"), (int, float))
    ]
    observations = [
        observation
        for item in feedback
        for observation in item.get("verbal_confidence_observations", [])
    ]
    return {
        "score": round(sum(scores) / len(scores), 1) if scores else None,
        "observations": observations[:5],
        "disclaimer": (
            "This estimates verbal presentation cues in the transcript; it does not measure "
            "personality, emotional state, honesty, or a person's actual confidence."
        ),
    }


def _fallback_results(answers: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [_transcript_metrics(answer) for answer in answers]
    feedback = [
        _fallback_answer_feedback(answer, answer_metrics)
        for answer, answer_metrics in zip(answers, metrics)
    ]
    scores = [item["score"] for item in feedback]
    overall_score = _aggregate_answer_scores(scores, metrics)
    sub_scores = _transcript_sub_scores(feedback)
    return {
        "overall_score": overall_score,
        "answer_scores": scores,
        "sub_scores": sub_scores,
        "evaluation_method": "transcript_heuristic",
        "limitations": [
            "Gemini evaluation is unavailable; scores use conservative transcript heuristics and cannot verify whether a technical answer is factually correct."
        ],
        "strengths": list(dict.fromkeys(
            strength for item in feedback for strength in item["what_worked"]
        ))[:5],
        "improvements": list(dict.fromkeys(
            issue for item in feedback for issue in item["what_to_improve"]
        ))[:5],
        "next_steps": list(dict.fromkeys(
            item["suggestion"]
            for item in feedback
            if isinstance(item.get("suggestion"), str) and item["suggestion"]
        ))[:5],
        "confidence_analysis": _confidence_summary(feedback),
        "answer_feedback": feedback,
        "answer_metrics": metrics,
    }


def _transcript_sub_scores(feedback: list[dict[str, Any]]) -> dict[str, float]:
    scored_feedback = [
        item
        for item in feedback
        if isinstance(item.get("score_breakdown"), dict)
    ]
    if not scored_feedback:
        return {}

    sub_scores = {}
    for key, dimension in (
        ("nlp_relevance", "relevance"),
        ("nlp_clarity", "clarity"),
    ):
        values = [
            item["score_breakdown"][dimension]
            for item in scored_feedback
            if isinstance(item["score_breakdown"].get(dimension), (int, float))
            and not isinstance(item["score_breakdown"].get(dimension), bool)
        ]
        if values:
            sub_scores[key] = round(sum(values) / len(values), 1)

    technical_depth_values = [
        item["score_breakdown"]["substance"]
        for item in scored_feedback
        if isinstance(item.get("rubric"), dict)
        and item["rubric"].get("category") in {"technical", "conceptual"}
        and isinstance(item["score_breakdown"].get("substance"), (int, float))
        and not isinstance(item["score_breakdown"].get("substance"), bool)
    ]
    if technical_depth_values:
        sub_scores["technical_depth"] = round(
            sum(technical_depth_values) / len(technical_depth_values),
            1,
        )
    return sub_scores


def _parse_result(response_text: str) -> dict[str, Any]:
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", response_text, flags=re.IGNORECASE).strip()
    decoder = json.JSONDecoder()
    for index, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            result, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict):
            return result
    raise ValueError("Gemini response did not contain a JSON evaluation object.")


def _bounded_score(value: Any, default: float | None = None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return min(5.0, max(0.0, float(value)))


def _string_list(value: Any, fallback: list[str]) -> list[str]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return fallback


def _validated_evidence(
    value: Any,
    transcript: str,
) -> tuple[list[dict[str, Any]], bool]:
    if not isinstance(value, list):
        return [], False
    validated = []
    has_invalid_reference = False
    for item in value:
        if not isinstance(item, dict):
            continue
        excerpt = item.get("excerpt")
        if excerpt is not None and (
            not isinstance(excerpt, str)
            or not excerpt.strip()
            or excerpt not in transcript
        ):
            has_invalid_reference = True
            continue
        status = item.get("status")
        if status not in {"directly_observed", "inferred", "unavailable"}:
            continue
        if status != "unavailable" and excerpt is None:
            has_invalid_reference = True
            continue
        criterion = item.get("criterion")
        finding = item.get("finding")
        why_it_matters = item.get("why_it_matters")
        if not all(
            isinstance(field, str) and field.strip()
            for field in (criterion, finding, why_it_matters)
        ):
            continue
        validated.append({
            "criterion": criterion,
            "status": status,
            "excerpt": excerpt,
            "finding": finding,
            "why_it_matters": why_it_matters,
            "confidence": item.get("confidence")
            if item.get("confidence") in {"low", "medium", "high"}
            else "low",
            "limitation": item.get("limitation")
            if isinstance(item.get("limitation"), str)
            else "",
        })
    return validated, has_invalid_reference


def _validated_score_breakdown(value: Any) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    breakdown = {}
    for dimension in _SCORE_WEIGHTS:
        raw_score = value.get(dimension)
        score = _bounded_score(raw_score)
        if (
            score is None
            or isinstance(raw_score, bool)
            or not isinstance(raw_score, (int, float))
            or not math.isfinite(float(raw_score))
            or not 0 <= float(raw_score) <= 5
        ):
            return None
        breakdown[dimension] = round(score, 1)
    return breakdown


def _normalize_accuracy_assessment(
    value: Any,
    evaluation_method: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        value = {}
    status = value.get("status")
    valid_statuses = {
        "verified", "inconsistent", "unverifiable", "not_applicable", "unavailable",
        "consistent", "issues_found", "uncertain", "not_assessed",
    }
    if status not in valid_statuses:
        status = "not_assessed"
    explanation = value.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        if status in {"verified", "consistent"}:
            explanation = "Technical explanations are consistent with verified reference concepts."
        elif status in {"inconsistent", "issues_found"}:
            explanation = "One or more statements appear inconsistent with established concepts or reasoning."
        elif status in {"unverifiable", "uncertain"}:
            explanation = "Contains claims that cannot be externally verified from the transcript alone."
        elif status == "not_applicable":
            explanation = "Personal experience statements cannot be externally verified from a transcript alone."
        else:
            explanation = (
                "Automated factual verification is unavailable for this response."
                if evaluation_method == "gemini"
                else "No transcript was available to assess factual accuracy."
                if evaluation_method == "not_evaluated"
                else (
                    "The transcript-only fallback cannot verify whether technical claims "
                    "or personal-experience statements are true."
                )
            )
    return {
        "status": status,
        "explanation": explanation,
        "claims_to_verify": _string_list(value.get("claims_to_verify"), []),
    }


def _weighted_answer_score(breakdown: dict[str, float]) -> float:
    return round(
        sum(breakdown[dimension] * weight for dimension, weight in _SCORE_WEIGHTS.items()),
        1,
    )


def _aggregate_answer_scores(
    scores: list[float | None],
    metrics: list[dict[str, Any]],
) -> float | None:
    valid_scores = [
        score
        for score, answer_metrics in zip(scores, metrics)
        if answer_metrics.get("word_count", 0) > 0
        and isinstance(score, (int, float))
        and not isinstance(score, bool)
        and math.isfinite(float(score))
    ]
    return round(sum(valid_scores) / len(valid_scores), 1) if valid_scores else None


def _normalize_result(result: dict[str, Any], answers: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [_transcript_metrics(answer) for answer in answers]
    raw_feedback = result.get("answer_feedback")
    raw_feedback = raw_feedback if isinstance(raw_feedback, list) else []
    answer_scores = []
    answer_methods = []
    for index, answer in enumerate(answers):
        item = (
            raw_feedback[index]
            if index < len(raw_feedback) and isinstance(raw_feedback[index], dict)
            else {}
        )
        metrics_for_answer = metrics[index]
        if metrics_for_answer["word_count"] == 0:
            answer_scores.append(None)
            answer_methods.append("not_evaluated")
            continue
        transcript = answer.get("transcript", "")
        if (
            isinstance(transcript, str)
            and _UNCERTAINTY_PATTERN.search(transcript)
            and (
                metrics_for_answer["word_count"] <= 35
                or (not _ACTION_PATTERN.search(transcript) and metrics_for_answer["word_count"] <= 60)
            )
        ):
            answer_scores.append(0.0)
            answer_methods.append("transcript_heuristic")
            continue
        breakdown = _validated_score_breakdown(item.get("score_breakdown"))
        item_is_fallback = (
            result.get("evaluation_method") == "transcript_heuristic"
            or item.get("evaluation_method") == "transcript_heuristic"
        )
        if breakdown is not None and not item_is_fallback:
            answer_scores.append(_weighted_answer_score(breakdown))
            answer_methods.append("gemini")
            continue
        answer_scores.append(_fallback_answer_feedback(answer, metrics_for_answer)["score"])
        answer_methods.append("transcript_heuristic")

    overall_score = _aggregate_answer_scores(answer_scores, metrics)

    feedback: list[dict[str, Any]] = []
    for index, answer in enumerate(answers):
        model_item = (
            raw_feedback[index]
            if index < len(raw_feedback) and isinstance(raw_feedback[index], dict)
            else {}
        )
        item = model_item
        fallback = _fallback_answer_feedback(answer, metrics[index])
        if answer_methods[index] in {"transcript_heuristic", "not_evaluated"}:
            item = fallback
        structure = item.get("structure")
        structure = structure if isinstance(structure, dict) else fallback["structure"]
        structure_applicable = item.get("structure_applicable")
        if not isinstance(structure_applicable, bool):
            structure_applicable = fallback["structure_applicable"]
        confidence_observations = item.get("verbal_confidence_observations")
        score_breakdown = _validated_score_breakdown(item.get("score_breakdown"))
        transcript = answer.get("transcript", "")
        transcript = transcript if isinstance(transcript, str) else ""
        evidence, _ = _validated_evidence(item.get("evidence"), transcript)
        if not evidence:
            evidence = fallback["evidence"]
        rubric = fallback["rubric"]
        feedback.append({
            "what_worked": _string_list(item.get("what_worked"), fallback["what_worked"]),
            "what_to_improve": _string_list(item.get("what_to_improve"), fallback["what_to_improve"]),
            "suggestion": item.get("suggestion") if isinstance(item.get("suggestion"), str) else fallback["suggestion"],
            "structure": {key: bool(structure.get(key)) for key in ("situation", "task", "action", "result")},
            "structure_applicable": structure_applicable,
            "structure_assessed": (
                answer_methods[index] == "gemini"
                and isinstance(item.get("structure"), dict)
                and item.get("structure_applicable") is True
                and all(
                    isinstance(item["structure"].get(part), bool)
                    for part in ("situation", "task", "action", "result")
                )
                and structure_applicable
            ),
            "accuracy_assessment": _normalize_accuracy_assessment(
                (
                    model_item.get("accuracy_assessment")
                    if isinstance(model_item.get("accuracy_assessment"), dict)
                    else item.get("accuracy_assessment")
                ) if answer_methods[index] != "not_evaluated" else {},
                (
                    "gemini"
                    if isinstance(model_item.get("accuracy_assessment"), dict)
                    else answer_methods[index]
                ),
            ),
            "score_breakdown": (
                None if answer_methods[index] == "not_evaluated" else score_breakdown
            ),
            "score_basis": (
                item.get("score_basis")
                if isinstance(item.get("score_basis"), str)
                else (
                    fallback["score_basis"]
                    if answer_methods[index] == "transcript_heuristic"
                    else "AI assessment using the weighted answer-quality rubric."
                )
            ),
            "evaluation_method": answer_methods[index],
            "rubric": rubric,
            "evidence": evidence,
            "assessment_summary": (
                item.get("assessment_summary")
                if isinstance(item.get("assessment_summary"), str)
                else fallback["assessment_summary"]
            ),
            "practice_task": (
                item.get("practice_task")
                if isinstance(item.get("practice_task"), str)
                else fallback["practice_task"]
            ),
            "retry_goal": (
                item.get("retry_goal")
                if isinstance(item.get("retry_goal"), str)
                else fallback["retry_goal"]
            ),
            "answer_outline": _string_list(
                item.get("answer_outline"),
                fallback["answer_outline"],
            ),
            "verbal_confidence_score": _bounded_score(item.get("verbal_confidence_score")),
            "verbal_confidence_observations": _string_list(
                confidence_observations, fallback["verbal_confidence_observations"]
            ),
            "answer_status": (
                "not_answered"
                if metrics[index]["word_count"] == 0
                else "answered"
            ),
            "score": answer_scores[index],
        })

    raw_sub_scores = result.get("sub_scores")
    raw_sub_scores = raw_sub_scores if isinstance(raw_sub_scores, dict) else {}
    sub_scores = {}
    for key in _SUB_SCORE_KEYS:
        raw_score = _bounded_score(raw_sub_scores.get(key))
        if raw_score is not None:
            sub_scores[key] = round(raw_score, 1)
    if "gemini" not in answer_methods:
        sub_scores = _transcript_sub_scores(feedback)
    limitations = result.get("limitations")
    if isinstance(limitations, str):
        limitations = [limitations]

    raw_confidence = result.get("confidence_analysis")
    raw_confidence = raw_confidence if isinstance(raw_confidence, dict) else {}
    has_ai_evaluation = "gemini" in answer_methods
    confidence_analysis = (
        {
            "score": _bounded_score(raw_confidence.get("score")),
            "observations": _string_list(
                raw_confidence.get("observations"),
                _confidence_summary(feedback)["observations"],
            ),
            "disclaimer": (
                "This estimates verbal presentation cues in the transcript; it does not measure "
                "personality, emotional state, honesty, or a person's actual confidence."
            ),
        }
        if has_ai_evaluation
        else _confidence_summary(feedback)
    )
    strengths = _string_list(result.get("strengths"), [])
    improvements = _string_list(result.get("improvements"), [])
    next_steps = _string_list(result.get("next_steps"), [])
    if not has_ai_evaluation:
        strengths = list(dict.fromkeys(
            strength for item in feedback for strength in item["what_worked"]
        ))[:5]
        improvements = list(dict.fromkeys(
            issue for item in feedback for issue in item["what_to_improve"]
        ))[:5]
        next_steps = list(dict.fromkeys(
            item["suggestion"] for item in feedback
            if isinstance(item.get("suggestion"), str) and item["suggestion"]
        ))[:5]
    return {
        "overall_score": overall_score,
        "answer_scores": answer_scores,
        "sub_scores": sub_scores,
        "evaluation_method": (
            "gemini"
            if all(method == "gemini" for method in answer_methods)
            else "transcript_heuristic"
            if all(method == "transcript_heuristic" for method in answer_methods)
            else "not_evaluated"
            if all(method == "not_evaluated" for method in answer_methods)
            else "mixed"
        ),
        "limitations": _string_list(limitations, []),
        "strengths": strengths,
        "improvements": improvements,
        "next_steps": next_steps,
        "confidence_analysis": confidence_analysis,
        "answer_feedback": feedback,
        "answer_metrics": metrics,
    }


async def _evaluate_single_answer(
    answers: list[dict[str, Any]],
    retry_incomplete_factuality: bool = False,
) -> dict[str, Any]:
    if not answers:
        return _fallback_results([])

    prompt = """
You are an evidence-based interview coach. Evaluate this answer against its actual
question. Be specific, constructive, and cite evidence from the answer. Do not invent
experience or claim objective audio/video analysis.

Return one JSON object with overall_score, answer_scores (one 1-5 score),
sub_scores (nlp_relevance, nlp_clarity, speech_pacing, technical_depth), strengths,
improvements, next_steps, confidence_analysis, one answer_feedback item, and limitations.
Score four dimensions from 0 to 5:
relevance (25%; answers the question), substance (35%; correctness and reasoning),
supporting_detail (25%; specific example, evidence, or action), and clarity (15%;
organized and understandable communication). The answer score is their weighted
average; return all four numbers in score_breakdown. Do not penalize a concise answer
if it fully answers the question. Explicitly empty, evasive, or "I don't know" answers
with no substantive explanation receive 0.

The answer_feedback item must contain score_breakdown, score_basis (one short sentence
grounded in the answer), what_worked (string array), what_to_improve (string array),
suggestion (a tailored example/rewrite direction), structure booleans (situation, task,
action, result), structure_applicable (boolean), accuracy_assessment
({status: "consistent"|"issues_found"|"uncertain", explanation: string,
claims_to_verify: string[]}), verbal_confidence_score (1-5 or null), and
verbal_confidence_observations (string array), assessment_summary, practice_task,
retry_goal, answer_outline (string array), rubric ({version, category, criteria}),
and evidence (array of {criterion, status, excerpt, finding, why_it_matters,
confidence, limitation}). Evidence status must be directly_observed, inferred, or
unavailable. Any excerpt must be copied exactly from the transcript. If the transcript
does not support a finding, mark it unavailable rather than inventing evidence.
Do not omit accuracy_assessment.

Assess STAR only when the question is behavioral; do not recommend STAR for technical
or definition questions. Do not mark STAR elements present based on isolated keywords:
each element must be clearly expressed in the answer. Tailor every coaching point to
the specific question and transcript; avoid generic filler feedback when it is not
relevant. Do not invent outcomes, metrics, candidate actions, or evidence.

Assess technical answers for correctness, reasoning, trade-offs, and relevant detail.
For accuracy_assessment, evaluate factual/technical claims against established knowledge:
use "issues_found" only when you can explain a specific likely error, "consistent" when
the claims appear consistent with established knowledge, and "uncertain" when context
or evidence is insufficient. Quote claims needing verification in claims_to_verify.
Never claim you externally verified the answer or can prove a personal-experience claim.
Personal claims about the candidate's own work are not independently verifiable from a
transcript. Score empty, evasive, or non-responsive answers low. Confidence analysis may
only discuss verbal presentation
cues such as ownership, directness, and hedging; never infer psychological confidence,
honesty, personality, or emotion. The app computes word count, filler count, and WPM
from measured answer duration; do not fabricate those values.
"""
    for index, answer in enumerate(answers, start=1):
        question = answer.get("question", "")
        question = question if isinstance(question, str) else ""
        interview_type = answer.get("interview_type", "")
        interview_type = interview_type if isinstance(interview_type, str) else ""
        rubric = get_question_rubric(question, interview_type)
        role = answer.get("target_role", "")
        role = role.strip() if isinstance(role, str) else ""
        expected_concepts = answer.get("expected_concepts", [])
        if not isinstance(expected_concepts, list):
            expected_concepts = []
        speech_features = answer.get("speech_features", {})
        if not isinstance(speech_features, dict):
            speech_features = {}
        prompt += (
            f"\nAnswer {index}\nQuestion: {question}"
            f"\nQuestion rubric (version {rubric['version']}, category {rubric['category']}): "
            f"{json.dumps(rubric['criteria'], ensure_ascii=True)}"
            f"\nTarget role: {role or 'not supplied'}"
            f"\nInterview type: {interview_type or 'not supplied'}"
            f"\nExpected concepts: {json.dumps(expected_concepts, ensure_ascii=True)}"
            f"\nReliable audio-derived features: {json.dumps(speech_features, ensure_ascii=True)}"
            "\nDo not infer audio or visual delivery from transcript text; these features "
            "are absent unless explicitly supplied."
            f"\nTranscript: {answer.get('transcript', '')}"
            f"\nDuration seconds: {answer.get('duration_seconds', 'not measured')}\n"
        )

    try:
        response = await asyncio.to_thread(
            generate_content_with_retries,
            model=get_gemini_model(),
            contents=prompt + (
                "\nYour previous response omitted a valid accuracy_assessment. "
                "Return the complete JSON schema now."
                if retry_incomplete_factuality
                else ""
            ),
        )
        if not response.text:
            raise ValueError("Gemini returned an empty evaluation response.")
        raw_result = _parse_result(response.text)
        raw_feedback = raw_result.get("answer_feedback")
        raw_item = (
            raw_feedback[0]
            if isinstance(raw_feedback, list) and raw_feedback and isinstance(raw_feedback[0], dict)
            else {}
        )
        transcript = answers[0].get("transcript", "")
        transcript = transcript if isinstance(transcript, str) else ""
        _, invalid_evidence = _validated_evidence(raw_item.get("evidence"), transcript)
        normalized = _normalize_result(raw_result, answers)
        if invalid_evidence:
            normalized["limitations"] = list(dict.fromkeys([
                *normalized["limitations"],
                "Gemini returned evidence excerpts that did not match the saved transcript; those excerpts were excluded.",
            ]))
        if normalized["evaluation_method"] != "gemini":
            normalized["limitations"] = list(dict.fromkeys([
                *normalized["limitations"],
                "Gemini did not provide a complete weighted rubric for this answer; "
                "transcript-only diagnostics were used where unavailable.",
            ]))
        normalized["limitations"] = list(dict.fromkeys([
            *normalized["limitations"],
            "Only transcript text was available; audio and visual delivery were not scored by the AI grader.",
        ]))
        return normalized
    except APIError as exc:
        status_code = getattr(exc, "code", None)
        print(f"Gemini grading failed (HTTP {status_code or 'unknown'}).")
        fallback = _fallback_results(answers)
        if isinstance(status_code, int):
            if status_code == 503:
                limitation = (
                    "Gemini is temporarily overloaded for this answer; transcript-based "
                    "fallback feedback was used."
                )
            elif status_code == 429:
                provider_message = str(exc).casefold()
                if "quota" in provider_message and any(
                    marker in provider_message
                    for marker in ("exhausted", "daily", "per day", "limit: 0", "limit is 0")
                ):
                    limitation = (
                        "Gemini reports an exhausted project quota for this answer. Check the "
                        "model's quota or wait for its reset; transcript-based diagnostics were used."
                    )
                else:
                    limitation = (
                        "Gemini rate-limited this answer. A bounded retry was attempted; "
                        "transcript-based diagnostics were used after it remained unavailable."
                    )
            elif status_code in (401, 403):
                limitation = (
                    f"Gemini rejected the backend API key with HTTP {status_code}; this report "
                    "uses transcript-based fallback feedback. Create or verify a Gemini API "
                    "key in the intended Google AI Studio project, make sure its restrictions "
                    "allow the Gemini API, update GOOGLE_API_KEY in the project-root .env, "
                    "and restart the backend."
                )
            elif status_code == 404:
                configured_model = get_gemini_model()
                attempted_models = (
                    f"'{configured_model}' and fallback '{DEFAULT_GEMINI_MODEL}'"
                    if configured_model != DEFAULT_GEMINI_MODEL
                    else f"'{configured_model}'"
                )
                limitation = (
                    f"Gemini returned HTTP 404 for model {attempted_models}. Check that the backend API key "
                    "belongs to the intended Google AI Studio project and that Gemini API "
                    "access is enabled. This answer uses transcript-based fallback feedback."
                )
            else:
                limitation = (
                    f"Gemini returned HTTP {status_code} for this answer; transcript-based "
                    "fallback feedback was used."
                )
            fallback["limitations"] = [limitation]
        return fallback
    except TimeoutError:
        print("Gemini grading timed out; using transcript-based fallback feedback.")
        fallback = _fallback_results(answers)
        fallback["limitations"] = [
            "Gemini evaluation timed out for this answer; transcript-based fallback feedback was used."
        ]
        return fallback
    except Exception as exc:
        print(f"Gemini grading failed ({type(exc).__name__}).")
        fallback = _fallback_results(answers)
        if isinstance(exc, ValueError):
            fallback["limitations"].append(
                "Gemini returned malformed or incomplete evaluation data for this answer; transcript-based diagnostics were used."
            )
        elif isinstance(exc, RuntimeError):
            fallback["limitations"].append(
                "Gemini is not configured or unavailable; transcript-based diagnostics were used."
            )
        else:
            fallback["limitations"].append(
                f"Gemini review could not be completed ({type(exc).__name__}); transcript-based diagnostics were used."
            )
        return fallback


async def _evaluate_consolidated_batch(
    answers: list[dict[str, Any]],
    retry_incomplete_factuality: bool = False,
) -> dict[str, Any]:
    if not answers:
        return _fallback_results([])

    count = len(answers)
    if count == 1:
        return await _evaluate_single_answer(answers, retry_incomplete_factuality=retry_incomplete_factuality)

    prompt = f"""You are an evidence-based interview coach. Evaluate these {count} candidate answers against their respective interview questions.
Be specific, constructive, and cite exact evidence from each answer. Do not invent experience or claim objective audio/video analysis.

Return exactly ONE JSON object matching this schema:
- overall_score: 1.0 to 5.0 (float, equal-weight average of valid answer scores)
- answer_scores: array of exactly {count} floats (1.0 to 5.0), one per answer in order
- sub_scores: {{"nlp_relevance": float, "nlp_clarity": float, "speech_pacing": float, "technical_depth": float}}
- strengths: array of key interview strengths (3-5 items across the interview)
- improvements: array of highest-priority interview improvements (3-5 items across the interview)
- next_steps: array of actionable next practice steps (3-5 items)
- confidence_analysis: {{"score": float or null, "observations": string array, "disclaimer": "This estimates verbal presentation cues in the transcript; it does not measure personality, emotional state, honesty, or a person's actual confidence."}}
- limitations: string array
- answer_feedback: array of EXACTLY {count} answer feedback objects, one for each answer in the order given (Answer 1 to Answer {count}).

Each object in answer_feedback must contain:
- score_breakdown: {{"relevance": float 0-5, "substance": float 0-5, "supporting_detail": float 0-5, "clarity": float 0-5}}
- score_basis: short sentence grounded in the answer
- what_worked: string array of specific strengths
- what_to_improve: string array of specific weaknesses
- suggestion: targeted coaching rewrite direction
- structure: {{"situation": bool, "task": bool, "action": bool, "result": bool}}
- structure_applicable: bool (true only for behavioral/project questions)
- accuracy_assessment: {{"status": "consistent"|"issues_found"|"uncertain"|"not_applicable", "explanation": string, "claims_to_verify": string[]}}
- verbal_confidence_score: float 1-5 or null
- verbal_confidence_observations: string array
- assessment_summary: concise summary
- practice_task: concrete practice exercise
- retry_goal: specific goal for retrying
- answer_outline: string array outlining ideal answer
- missing_concepts: string array of expected concepts absent from answer
- evidence: array of {{"criterion": string, "status": "directly_observed"|"inferred"|"unavailable", "excerpt": string or null, "finding": string, "why_it_matters": string, "confidence": "low"|"medium"|"high", "limitation": string}}

Assess STAR only for behavioral questions. Assess technical answers for correctness, reasoning, and concept coverage. Empty or non-responsive answers receive 0. Every excerpt in evidence must be copied verbatim from the candidate's transcript.
"""
    for index, answer in enumerate(answers, start=1):
        question = answer.get("question", "")
        question = question if isinstance(question, str) else ""
        interview_type = answer.get("interview_type", "")
        interview_type = interview_type if isinstance(interview_type, str) else ""
        rubric = get_question_rubric(question, interview_type)
        role = answer.get("target_role", "")
        role = role.strip() if isinstance(role, str) else ""
        expected_concepts = answer.get("expected_concepts", [])
        if not isinstance(expected_concepts, list):
            expected_concepts = []
        speech_features = answer.get("speech_features", {})
        if not isinstance(speech_features, dict):
            speech_features = {}
        prompt += (
            f"\nAnswer {index}\nQuestion: {question}"
            f"\nQuestion rubric (version {rubric['version']}, category {rubric['category']}): "
            f"{json.dumps(rubric['criteria'], ensure_ascii=True)}"
            f"\nTarget role: {role or 'not supplied'}"
            f"\nInterview type: {interview_type or 'not supplied'}"
            f"\nExpected concepts: {json.dumps(expected_concepts, ensure_ascii=True)}"
            f"\nReliable audio-derived features: {json.dumps(speech_features, ensure_ascii=True)}"
            f"\nTranscript: {answer.get('transcript', '')}"
            f"\nDuration seconds: {answer.get('duration_seconds', 'not measured')}\n"
        )

    try:
        response = await asyncio.to_thread(
            generate_content_with_retries,
            model=get_gemini_model(),
            contents=prompt + (
                "\nYour previous response omitted a valid accuracy_assessment. "
                "Return the complete JSON schema now."
                if retry_incomplete_factuality
                else ""
            ),
        )
        if not response.text:
            raise ValueError("Gemini returned an empty evaluation response.")
        raw_result = _parse_result(response.text)
        try:
            GeminiEvaluationModel.model_validate(raw_result)
        except ValidationError as val_err:
            print(f"Gemini output schema validation warning: {val_err}")

        normalized = _normalize_result(raw_result, answers)
        return normalized
    except APIError as exc:
        status_code = getattr(exc, "code", None)
        print(f"Gemini grading failed (HTTP {status_code or 'unknown'}).")
        fallback = _fallback_results(answers)
        if isinstance(status_code, int):
            if status_code == 503:
                limitation = "Gemini is temporarily overloaded; transcript-based fallback feedback was used."
            elif status_code == 429:
                provider_message = str(exc).casefold()
                if "quota" in provider_message and any(
                    marker in provider_message
                    for marker in ("exhausted", "daily", "per day", "limit: 0", "limit is 0")
                ):
                    limitation = "Gemini reports an exhausted project quota. Transcript-based diagnostics were used."
                else:
                    limitation = "Gemini rate-limited this request. Bounded retries were attempted; transcript-based diagnostics were used."
            elif status_code in (401, 403):
                limitation = f"Gemini rejected the backend API key with HTTP {status_code}; transcript-based fallback feedback was used."
            elif status_code == 404:
                limitation = "Gemini returned HTTP 404; transcript-based fallback feedback was used."
            else:
                limitation = f"Gemini returned HTTP {status_code}; transcript-based fallback feedback was used."
            fallback["limitations"] = [limitation]
        return fallback
    except TimeoutError:
        print("Gemini grading timed out; using transcript-based fallback feedback.")
        fallback = _fallback_results(answers)
        fallback["limitations"] = [
            "Gemini evaluation timed out for this interview; transcript-based fallback feedback was used."
        ]
        return fallback
    except Exception as exc:
        print(f"Gemini grading failed ({type(exc).__name__}).")
        fallback = _fallback_results(answers)
        fallback["limitations"].append(
            f"Gemini review could not be completed ({type(exc).__name__}); transcript-based diagnostics were used."
        )
        return fallback


async def evaluate_interview_answers(
    answers: list[dict[str, Any]],
    consolidated: bool = False,
) -> dict[str, Any]:
    if not answers:
        return _fallback_results([])

    if consolidated:
        from app.services.gemini_client import _positive_int_env
        batch_size = _positive_int_env("GEMINI_REVIEW_BATCH_SIZE", 10)
        if len(answers) <= batch_size:
            return await _evaluate_consolidated_batch(answers)

        # Bounded batches if total answers exceed configured batch size
        batches = [answers[i : i + batch_size] for i in range(0, len(answers), batch_size)]
        batch_results = []
        for batch in batches:
            batch_result = await _evaluate_consolidated_batch(batch)
            batch_results.append(batch_result)

        combined_feedback = [
            fb for res in batch_results for fb in res.get("answer_feedback", [])
        ]
        combined_scores = [
            s for res in batch_results for s in res.get("answer_scores", [])
        ]
        valid_scores = [s for s in combined_scores if isinstance(s, (int, float))]
        overall = round(sum(valid_scores) / len(valid_scores), 1) if valid_scores else None

        sub_scores = {}
        for key in _SUB_SCORE_KEYS:
            values = [
                res["sub_scores"][key]
                for res in batch_results
                if isinstance(res.get("sub_scores"), dict)
                and isinstance(res["sub_scores"].get(key), (int, float))
            ]
            if values:
                sub_scores[key] = round(sum(values) / len(values), 1)

        all_limitations = list(dict.fromkeys(
            lim for res in batch_results for lim in res.get("limitations", []) if isinstance(lim, str)
        ))
        all_strengths = list(dict.fromkeys(
            st for res in batch_results for st in res.get("strengths", []) if isinstance(st, str)
        ))[:5]
        all_improvements = list(dict.fromkeys(
            imp for res in batch_results for imp in res.get("improvements", []) if isinstance(imp, str)
        ))[:5]
        all_next_steps = list(dict.fromkeys(
            ns for res in batch_results for ns in res.get("next_steps", []) if isinstance(ns, str)
        ))[:5]

        all_confidence_scores = [
            res.get("confidence_analysis", {}).get("score")
            for res in batch_results
            if isinstance(res.get("confidence_analysis", {}).get("score"), (int, float))
        ]
        all_observations = list(dict.fromkeys(
            obs for res in batch_results
            for obs in res.get("confidence_analysis", {}).get("observations", [])
            if isinstance(obs, str)
        ))[:5]

        return {
            "overall_score": overall,
            "answer_scores": combined_scores,
            "sub_scores": sub_scores,
            "evaluation_method": (
                "gemini"
                if all(fb.get("evaluation_method") == "gemini" for fb in combined_feedback)
                else "mixed"
                if any(fb.get("evaluation_method") == "gemini" for fb in combined_feedback)
                else "transcript_heuristic"
            ),
            "limitations": all_limitations,
            "strengths": all_strengths,
            "improvements": all_improvements,
            "next_steps": all_next_steps,
            "confidence_analysis": {
                "score": round(sum(all_confidence_scores) / len(all_confidence_scores), 1) if all_confidence_scores else None,
                "observations": all_observations,
                "disclaimer": "This estimates verbal presentation cues in the transcript; it does not measure personality, emotional state, honesty, or a person's actual confidence.",
            },
            "answer_feedback": combined_feedback,
            "answer_metrics": [m for res in batch_results for m in res.get("answer_metrics", [])],
        }

    # Sequential evaluation mode (retains backwards-compatibility for tests)
    def response_needs_factuality_retry(
        result: dict[str, Any],
        item: dict[str, Any],
    ) -> bool:
        assessment = item.get("accuracy_assessment", {})
        incomplete_model_response = any(
            "Gemini did not provide a complete weighted rubric" in limitation
            for limitation in result.get("limitations", [])
            if isinstance(limitation, str)
        )
        return (
            isinstance(assessment, dict)
            and assessment.get("status") == "not_assessed"
            and (
                item.get("evaluation_method") == "gemini"
                or incomplete_model_response
                or any(
                    "malformed or incomplete evaluation data" in limitation
                    for limitation in result.get("limitations", [])
                    if isinstance(limitation, str)
                )
            )
        )

    sem = asyncio.Semaphore(3)

    async def _evaluate_item(answer: dict[str, Any]) -> dict[str, Any]:
        if _transcript_metrics(answer)["word_count"] == 0:
            return _normalize_result({}, [answer])
        async with sem:
            result = await _evaluate_single_answer([answer])
            feedback = result["answer_feedback"][0] if result.get("answer_feedback") else {}
            if response_needs_factuality_retry(result, feedback):
                result = await _evaluate_single_answer(
                    [answer],
                    retry_incomplete_factuality=True,
                )
                feedback = result["answer_feedback"][0] if result.get("answer_feedback") else {}
                if response_needs_factuality_retry(result, feedback):
                    result["limitations"] = list(dict.fromkeys([
                        *result.get("limitations", []),
                        "Gemini did not return a factuality assessment for this answer after retrying.",
                    ]))
            return result

    answer_results = await asyncio.gather(*[_evaluate_item(answer) for answer in answers])

    feedback = [
        result["answer_feedback"][0]
        for result in answer_results
    ]
    sub_scores = {}
    for key in _SUB_SCORE_KEYS:
        values = [
            result["sub_scores"][key]
            for result in answer_results
            if isinstance(result.get("sub_scores"), dict)
            and isinstance(result["sub_scores"].get(key), (int, float))
            and not isinstance(result["sub_scores"][key], bool)
        ]
        if values:
            sub_scores[key] = round(sum(values) / len(values), 1)

    confidence_results = [
        result.get("confidence_analysis", {})
        for result in answer_results
        if isinstance(result.get("confidence_analysis"), dict)
    ]
    confidence_scores = [
        item["score"]
        for item in confidence_results
        if isinstance(item.get("score"), (int, float))
        and not isinstance(item["score"], bool)
    ]
    limitations = list(dict.fromkeys(
        limitation
        for result in answer_results
        for limitation in result.get("limitations", [])
        if isinstance(limitation, str)
    ))
    combined_result = {
        "answer_feedback": feedback,
        "sub_scores": sub_scores,
        "strengths": list(dict.fromkeys(
            item for result in answer_results for item in result.get("strengths", [])
        ))[:5],
        "improvements": list(dict.fromkeys(
            item for result in answer_results for item in result.get("improvements", [])
        ))[:5],
        "next_steps": list(dict.fromkeys(
            item for result in answer_results for item in result.get("next_steps", [])
        ))[:5],
        "limitations": limitations,
        "confidence_analysis": {
            "score": round(sum(confidence_scores) / len(confidence_scores), 1)
            if confidence_scores else None,
            "observations": list(dict.fromkeys(
                observation
                for item in confidence_results
                for observation in item.get("observations", [])
                if isinstance(observation, str)
            ))[:5],
        },
    }
    return _normalize_result(combined_result, answers)


async def evaluate_interview_answers_consolidated(answers: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Path B: Explicit consolidated Gemini review.
    Evaluates all eligible answers in ONE single consolidated Gemini request
    (or bounded batches if exceeding GEMINI_REVIEW_BATCH_SIZE).
    """
    return await evaluate_interview_answers(answers, consolidated=True)

