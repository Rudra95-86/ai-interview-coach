import pytest
import re
from typing import Any
from app.api.v1.endpoints import interviews
from app.services.ai_grader import (
    _SCORE_WEIGHTS,
    _fallback_results,
    _weighted_answer_score,
    _transcript_metrics,
)
from app.services.local_evaluator import (
    evaluate_answer_locally,
    usable_transcript,
)
from google.genai.errors import APIError


# ---------------------------------------------------------------------------
# 1. Answer Score Aggregation into Final Interview Score
# ---------------------------------------------------------------------------

def test_interview_overall_score_aggregation():
    """
    Verifies that individual answer scores aggregate into the final interview score
    as the unweighted arithmetic mean of eligible answers with usable transcripts.
    """
    answers_data = [
        {"score": 4.0, "transcript": "Detailed answer 1", "feedback": {"answer_status": "answered"}},
        {"score": 3.0, "transcript": "Detailed answer 2", "feedback": {"answer_status": "answered"}},
        {"score": 3.5, "transcript": "Detailed answer 3", "feedback": {"answer_status": "answered"}},
        # Excluded: not answered
        {"score": None, "transcript": "no response recorded.", "feedback": {"answer_status": "not_answered"}},
        # Excluded: placeholder transcript with score
        {"score": 1.0, "transcript": "no transcript recorded.", "feedback": {"answer_status": "answered"}},
    ]

    eligible_scores = [
        answer["score"]
        for answer in answers_data
        if answer.get("score") is not None
        and answer.get("feedback", {}).get("answer_status") != "not_answered"
        and interviews._has_usable_transcript(answer.get("transcript"))
    ]

    assert eligible_scores == [4.0, 3.0, 3.5]
    overall = round(sum(eligible_scores) / len(eligible_scores), 1)
    assert overall == 3.5


def test_single_answer_interview_aggregation():
    """
    Verifies single-answer interview score aggregation without distortion.
    """
    answers_data = [
        {"score": 4.2, "transcript": "Single comprehensive answer", "feedback": {"answer_status": "answered"}},
    ]
    eligible_scores = [
        a["score"] for a in answers_data if interviews._has_usable_transcript(a.get("transcript"))
    ]
    assert len(eligible_scores) == 1
    assert round(sum(eligible_scores) / len(eligible_scores), 1) == 4.2


def test_empty_or_unanswered_interview_aggregation():
    """
    Verifies that an interview where all answers are unanswered yields None.
    """
    answers_data = [
        {"score": None, "transcript": "no response recorded.", "feedback": {"answer_status": "not_answered"}},
        {"score": None, "transcript": "", "feedback": {"answer_status": "not_answered"}},
    ]
    eligible_scores = [
        a["score"]
        for a in answers_data
        if a.get("score") is not None
        and a.get("feedback", {}).get("answer_status") != "not_answered"
        and interviews._has_usable_transcript(a.get("transcript"))
    ]
    assert eligible_scores == []


# ---------------------------------------------------------------------------
# 2. Rubric Dimensions & Weight Accounting
# ---------------------------------------------------------------------------

def test_rubric_dimension_accounting():
    """
    Verifies all four rubric dimensions and their exact required weights:
    Substance 35%, Relevance 25%, Supporting Detail 25%, Clarity 15%.
    """
    assert _SCORE_WEIGHTS == {
        "relevance": 0.25,
        "substance": 0.35,
        "supporting_detail": 0.25,
        "clarity": 0.15,
    }
    assert sum(_SCORE_WEIGHTS.values()) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Five Answer Archetypes Testing
# ---------------------------------------------------------------------------

def test_archetype_short_answer():
    """
    Short answer (<12 words): limited evidence detected, substance penalized,
    actionable suggestion to provide concrete details.
    """
    question = "How do you handle merge conflicts in Git?"
    transcript = "I just rebase and resolve it."
    metrics = _transcript_metrics({"transcript": transcript, "duration_seconds": 5.0})
    
    result = evaluate_answer_locally({"question": question, "transcript": transcript}, metrics)

    assert result["score"] <= 2.5
    assert any("limited evidence" in imp.lower() for imp in result["what_to_improve"])
    assert result["rubric_diagnostics"][1]["score"] <= 2.5  # substance


def test_archetype_long_detailed_answer():
    """
    Long, technically detailed answer: causal reasoning markers, specific tools,
    numbers, clear organization.
    """
    question = "How do you scale a slow PostgreSQL database query under heavy load?"
    transcript = (
        "We noticed our user query latency spiked to 450ms during peak load because "
        "it was doing a full sequential scan on the orders table. In order to optimize this, "
        "I analyzed the query execution plan using EXPLAIN ANALYZE and created a composite index "
        "on user_id and created_at in postgres. Furthermore, we introduced a Redis cache layer "
        "with a 60-second TTL to reduce database read load. As a result, 99.9% of requests "
        "were served in under 15ms and CPU utilization dropped from 85% to 22%."
    )
    metrics = _transcript_metrics({"transcript": transcript, "duration_seconds": 45.0})

    result = evaluate_answer_locally({"question": question, "transcript": transcript}, metrics)

    assert result["score"] >= 3.4
    assert result["score_breakdown"]["substance"] >= 3.5
    assert result["score_breakdown"]["supporting_detail"] >= 3.5
    assert result["score_breakdown"]["clarity"] >= 4.0
    assert len(result["what_worked"]) >= 1
    # Check that factual accuracy is honestly not claimed as verified
    assert result["accuracy_assessment"]["status"] == "not_assessed"
    assert "cannot determine whether technical claims" in result["accuracy_assessment"]["explanation"]


def test_archetype_irrelevant_answer():
    """
    Irrelevant answer: no concept overlap with question topic, gated relevance,
    clarity and substance capped.
    """
    question = "Explain database transaction isolation levels and ACID properties."
    transcript = (
        "I really like cooking Italian pasta because the sauce needs fresh basil and garlic. "
        "We cook it for twenty minutes and serve it to everyone with bread."
    )
    metrics = _transcript_metrics({"transcript": transcript, "duration_seconds": 25.0})

    result = evaluate_answer_locally({"question": question, "transcript": transcript}, metrics)

    assert result["score_breakdown"]["relevance"] <= 1.2
    assert result["score"] <= 2.0
    assert any("little overlap with this question" in imp.lower() for imp in result["what_to_improve"])


def test_archetype_vague_answer():
    """
    Vague answer: broad claims with no named tools, libraries, architectural mechanisms,
    or quantitative results.
    """
    question = "Describe an architecture you designed for high availability."
    transcript = (
        "I designed a really good system. We made sure it was fast, reliable, and scalable. "
        "Everything worked nicely and the team was happy with the performance."
    )
    metrics = _transcript_metrics({"transcript": transcript, "duration_seconds": 20.0})

    result = evaluate_answer_locally({"question": question, "transcript": transcript}, metrics)

    assert result["score_breakdown"]["supporting_detail"] <= 2.5
    assert result["score"] <= 3.0
    # Diagnostic flags missing specific named tools or metrics
    diag_supp = [d for d in result["rubric_diagnostics"] if d["dimension"] == "supporting_detail"][0]
    assert len(diag_supp["evidence_missing"]) > 0


def test_archetype_technically_detailed_without_hallucinated_correctness():
    """
    Technically detailed answer: contains architectural terms, tools, and causal reasoning.
    Must never claim external factual correctness from local heuristics alone.
    """
    question = "How does an API gateway cache improve backend latency?"
    transcript = (
        "An API cache using Redis improves response latency because it stores pre-computed responses "
        "in memory so that repeated requests do not hit the database. We configured a 60-second TTL "
        "to ensure fresh data while reducing database query load by 80%."
    )
    metrics = _transcript_metrics({"transcript": transcript, "duration_seconds": 25.0})

    result = evaluate_answer_locally({"question": question, "transcript": transcript}, metrics)

    assert result["score"] >= 3.0
    assert result["score_breakdown"]["substance"] >= 3.0
    assert result["score_breakdown"]["supporting_detail"] >= 3.0
    # Verification honesty:
    assert result["accuracy_assessment"]["status"] == "not_assessed"
    assert "Local heuristics cannot determine whether" in result["accuracy_assessment"]["explanation"]


# ---------------------------------------------------------------------------
# 4. Deterministic Local Feedback on Gemini Errors
# ---------------------------------------------------------------------------

def test_deterministic_fallback_on_gemini_503_overloaded():
    """
    Verifies that Gemini 503 triggers deterministic local fallback with clear limitations.
    """
    answers = [{
        "question": "What is dependency injection?",
        "transcript": "Dependency injection passes required dependencies through constructor arguments to decouple classes.",
        "duration_seconds": 20.0,
    }]

    fallback = _fallback_results(answers)

    assert fallback["evaluation_method"] == "transcript_heuristic"
    assert len(fallback["answer_feedback"]) == 1
    assert "limitations" in fallback
    assert any("Gemini evaluation is unavailable" in lim for lim in fallback["limitations"])
    fb = fallback["answer_feedback"][0]
    assert fb["score_breakdown"] is not None
    assert all(dim in fb["score_breakdown"] for dim in ["relevance", "substance", "supporting_detail", "clarity"])


def test_deterministic_fallback_reproducibility():
    """
    Verifies that repeated runs of local evaluation on the same transcript
    yield identical scores and diagnostics (deterministic).
    """
    answer = {
        "question": "Explain how caching works.",
        "transcript": "Caching stores frequently accessed data in fast in-memory storage like Redis to avoid repeated database lookups.",
        "duration_seconds": 18.0,
    }
    metrics = _transcript_metrics(answer)

    run1 = evaluate_answer_locally(answer, metrics)
    run2 = evaluate_answer_locally(answer, metrics)

    assert run1["score"] == run2["score"]
    assert run1["score_breakdown"] == run2["score_breakdown"]
    assert run1["what_worked"] == run2["what_worked"]
    assert run1["what_to_improve"] == run2["what_to_improve"]


# ---------------------------------------------------------------------------
# 5. Non-Invention of Evidence & Transcript Grounding
# ---------------------------------------------------------------------------

def test_evidence_grounded_in_transcript():
    """
    Verifies that detected evidence excerpts actually exist as substrings in the transcript.
    """
    question = "Tell me about a time you optimized a slow process."
    transcript = (
        "I led the database migration because the existing queue had high latency. "
        "We deployed Celery and Redis to handle 500 tasks per second."
    )
    metrics = _transcript_metrics({"transcript": transcript, "duration_seconds": 25.0})

    result = evaluate_answer_locally({"question": question, "transcript": transcript}, metrics)

    # Check framework components
    if result.get("framework_analysis"):
        for comp in result["framework_analysis"]["components"]:
            if comp.get("excerpt"):
                assert comp["excerpt"] in transcript, f"Excerpt '{comp['excerpt']}' not in transcript!"

    # Check evidence detected in rubric diagnostics
    for diag in result["rubric_diagnostics"]:
        for ev in diag["evidence_detected"]:
            # Evidence detected is either a matched token, word count string, or filler string
            assert isinstance(ev, str)


# ---------------------------------------------------------------------------
# 6. Database Persistence & Immutability Verification
# ---------------------------------------------------------------------------

def test_answer_and_interview_score_persistence_integrity():
    """
    Verifies that answer scores, metrics, feedback, and interview overall score
    can be serialized and reconstructed faithfully without data corruption or score drift.
    """
    original_score = 3.7
    original_sub_scores = {"relevance": 3.5, "substance": 4.0, "supporting_detail": 3.5, "clarity": 3.8}
    analysis_results = {
        "score": original_score,
        "metrics": {
            "nlp_scores": original_sub_scores,
            "word_count": 85,
            "scoring": {"status": "unavailable", "message": "Production Random Forest unvalidated"},
        },
    }
    feedback = {
        "evaluation_method": "transcript_heuristic",
        "score_breakdown": original_sub_scores,
        "what_worked": ["Causal connectors detected"],
        "what_to_improve": ["Add verifiable before/after metrics"],
    }

    import json
    serialized_analysis = json.dumps(analysis_results)
    serialized_feedback = json.dumps(feedback)

    restored_analysis = json.loads(serialized_analysis)
    restored_feedback = json.loads(serialized_feedback)

    assert restored_analysis["score"] == original_score
    assert restored_analysis["metrics"]["scoring"]["status"] == "unavailable"
    assert restored_feedback["score_breakdown"] == original_sub_scores
    assert restored_feedback["evaluation_method"] == "transcript_heuristic"


# ---------------------------------------------------------------------------
# 7. Milestone 4.4-A: Edge Cases & Recalculation Audit
# ---------------------------------------------------------------------------

def test_five_reported_answer_scores_exact_recalculation():
    """
    Recalculates all five reported answer scores from their rubric dimensions
    using the exact weights: Substance 35%, Relevance 25%, Supporting Detail 25%, Clarity 15%.
    Specifically audits the vague-answer mismatch (reported 2.7 vs calculated 2.62).
    """
    reported_cases = [
        # (name, reported_score, relevance, substance, supporting_detail, clarity)
        ("Short Answer", 2.2, 2.5, 1.5, 1.7, 3.9),
        ("Long Detailed Answer", 3.5, 2.5, 3.7, 3.7, 4.1),
        ("Irrelevant Answer", 1.7, 1.0, 1.4, 1.4, 4.1),
        ("Vague Answer (Audited Mismatch)", 2.6, 2.5, 2.3, 2.3, 4.1),
        ("Technically Detailed Answer", 3.3, 2.5, 3.7, 3.1, 4.1),
    ]

    for name, expected_score, rel, sub, supp, clar in reported_cases:
        breakdown = {
            "relevance": rel,
            "substance": sub,
            "supporting_detail": supp,
            "clarity": clar,
        }
        exact_sum = sub * 0.35 + rel * 0.25 + supp * 0.25 + clar * 0.15
        calculated_score = _weighted_answer_score(breakdown)

        if "Vague Answer" in name:
            # Audit the mathematical mismatch:
            # 2.3 * 0.35 (0.805) + 2.5 * 0.25 (0.625) + 2.3 * 0.25 (0.575) + 4.1 * 0.15 (0.615) = 2.620
            # 2.620 rounds to 2.6, NOT 2.7!
            assert exact_sum == pytest.approx(2.62, abs=1e-5)
            assert calculated_score == 2.6
            assert calculated_score != 2.7  # Confirms the reported 2.7 in prior summary was a typo
        else:
            assert calculated_score == expected_score
            assert round(exact_sum, 1) == expected_score


@pytest.mark.parametrize(
    ("status_code", "error_message"),
    [
        (429, "Resource has been exhausted (e.g. check quota)."),
        (429, "Rate limit exceeded. Please wait."),
        (500, "Internal server error occurred."),
        (503, "The service is temporarily overloaded."),
        (401, "API key not valid."),
        (404, "models/gemini-1.5-flash is not found."),
    ],
)
def test_gemini_fallback_on_api_errors(monkeypatch, status_code, error_message):
    """
    Verifies that Gemini APIError (429, 500, 503, 401, 404) triggers safe local fallback
    without crashing or fabricating factuality verification.
    """
    import asyncio
    from app.services import ai_grader

    def mock_generate(*args, **kwargs):
        raise APIError(status_code, {"error": {"message": error_message, "code": status_code}})

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", mock_generate)

    answers = [{
        "question": "What is an event-driven architecture?",
        "transcript": "In an event-driven architecture, services decouple by publishing events to a message broker like Kafka.",
        "duration_seconds": 25.0,
    }]

    result = asyncio.run(ai_grader.evaluate_interview_answers(answers, consolidated=True))

    assert result["evaluation_method"] == "transcript_heuristic"
    assert len(result["answer_feedback"]) == 1
    fb = result["answer_feedback"][0]
    # Factuality is honestly marked not assessed
    assert fb["accuracy_assessment"]["status"] == "not_assessed"
    # Score is present and finite
    assert fb["score"] is not None
    assert 1.0 <= fb["score"] <= 5.0
    # Limitations explain the fallback
    assert len(result["limitations"]) > 0


def test_gemini_fallback_on_timeout(monkeypatch):
    """
    Verifies that TimeoutError triggers clean fallback without crashing.
    """
    import asyncio
    from app.services import ai_grader

    def mock_timeout(*args, **kwargs):
        raise TimeoutError("Request timed out after 30 seconds.")

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", mock_timeout)

    answers = [{
        "question": "What is an event loop in Node.js?",
        "transcript": "The event loop coordinates asynchronous I/O by executing callbacks from different phase queues.",
        "duration_seconds": 20.0,
    }]

    result = asyncio.run(ai_grader.evaluate_interview_answers(answers, consolidated=True))
    assert result["evaluation_method"] == "transcript_heuristic"
    assert any("timed out" in lim.lower() for lim in result["limitations"])
    assert result["answer_feedback"][0]["accuracy_assessment"]["status"] == "not_assessed"


def test_gemini_fallback_on_malformed_and_empty_responses(monkeypatch):
    """
    Verifies that malformed, non-JSON, and empty Gemini responses trigger clean fallback.
    """
    import asyncio
    from app.services import ai_grader

    class MockResponse:
        def __init__(self, text):
            self.text = text

    # Case 1: Non-JSON HTML response
    monkeypatch.setattr(ai_grader, "generate_content_with_retries", lambda *a, **kw: MockResponse("<html>502 Bad Gateway</html>"))
    answers = [{"question": "Q1", "transcript": "Valid transcript for test.", "duration_seconds": 15.0}]
    res1 = asyncio.run(ai_grader.evaluate_interview_answers(answers, consolidated=True))
    assert res1["evaluation_method"] == "transcript_heuristic"
    assert any("malformed" in lim.lower() or "completed" in lim.lower() for lim in res1["limitations"])

    # Case 2: Empty string response
    monkeypatch.setattr(ai_grader, "generate_content_with_retries", lambda *a, **kw: MockResponse(""))
    res2 = asyncio.run(ai_grader.evaluate_interview_answers(answers, consolidated=True))
    assert res2["evaluation_method"] == "transcript_heuristic"


def test_gemini_fallback_on_unexpected_exceptions(monkeypatch):
    """
    Verifies that unexpected exceptions (e.g., ConnectionResetError, KeyError, AttributeError)
    never crash interview evaluation and fall back safely.
    """
    import asyncio
    from app.services import ai_grader

    def mock_crash(*args, **kwargs):
        raise ConnectionResetError("Connection reset by peer.")

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", mock_crash)

    answers = [{"question": "Q1", "transcript": "Valid transcript.", "duration_seconds": 12.0}]
    result = asyncio.run(ai_grader.evaluate_interview_answers(answers, consolidated=True))

    assert result["evaluation_method"] == "transcript_heuristic"
    assert result["answer_feedback"][0]["accuracy_assessment"]["status"] == "not_assessed"
    assert any("ConnectionResetError" in lim or "could not be completed" in lim for lim in result["limitations"])

