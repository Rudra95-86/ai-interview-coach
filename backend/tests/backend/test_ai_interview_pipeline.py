import asyncio
import json
from pathlib import Path

import pytest

from app.api import deps
from app.api.v1.endpoints import interviews
from app.main import app
from app.models import Answer, Interview, User
from app.services import ai_grader
from app.services import evaluation_rubrics
from app.services import gemini_client
from app.services import evaluation_engine
from app.services import vision_engine
from app.services import local_evaluator
from app.services.question_engine import (
    generate_contextual_fallback_questions,
    select_role_question_bank,
)
from google.genai.errors import APIError


class FakeModel:
    def __init__(self, text):
        self.text = text
        self.contents = None
        self.model = None

    def generate_content(self, *, model, contents):
        self.model = model
        self.contents = contents
        return type("FakeResponse", (), {"text": self.text})()


class FakeClient:
    def __init__(self, text):
        self.models = FakeModel(text)


def test_gemini_retries_temporary_service_unavailability(monkeypatch):
    gemini_client._RESPONSE_CACHE.clear()
    class FlakyModel:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **request):
            self.calls += 1
            assert request["config"].automatic_function_calling.disable
            if self.calls < 2:
                raise APIError(500, {"error": {"message": "temporarily unavailable"}})
            return type("FakeResponse", (), {"text": "ready"})()

    fake_client = type("FakeClient", (), {"models": FlakyModel()})()
    delays = []
    monkeypatch.setattr(gemini_client, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(gemini_client.time, "sleep", delays.append)
    monkeypatch.setattr(gemini_client.random, "uniform", lambda *_: 0)

    response = gemini_client.generate_content_with_retries(
        model="gemini-3.8-flash",
        contents="synthetic",
    )

    assert response.text == "ready"
    assert fake_client.models.calls == 2
    assert delays == [0.75]


def test_gemini_retries_temporary_service_overload(monkeypatch):
    gemini_client._RESPONSE_CACHE.clear()
    class FlakyOverloadedModel:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **request):
            self.calls += 1
            if self.calls == 1:
                raise APIError(503, {"error": {"message": "temporarily unavailable"}})
            return type("FakeResponse", (), {"text": "ready"})()

    model = FlakyOverloadedModel()
    delays = []
    monkeypatch.setattr(
        gemini_client,
        "get_gemini_client",
        lambda: type("FakeClient", (), {"models": model})(),
    )
    monkeypatch.setattr(gemini_client.time, "sleep", delays.append)
    monkeypatch.setattr(gemini_client.random, "uniform", lambda *_: 0)

    response = gemini_client.generate_content_with_retries(
        model="gemini-3.8-flash",
        contents="synthetic",
    )

    assert response.text == "ready"
    assert model.calls == 2
    assert delays == [0.75]


def test_gemini_caches_successful_identical_requests(monkeypatch):
    gemini_client._RESPONSE_CACHE.clear()

    class CountingModel:
        calls = 0

        def generate_content(self, **request):
            self.calls += 1
            return type("FakeResponse", (), {"text": "cached response"})()

    model = CountingModel()
    monkeypatch.setattr(
        gemini_client,
        "get_gemini_client",
        lambda: type("FakeClient", (), {"models": model})(),
    )
    first = gemini_client.generate_content_with_retries(
        model="gemini-3.8-flash",
        contents="cache test",
    )
    second = gemini_client.generate_content_with_retries(
        model="gemini-3.8-flash",
        contents="cache test",
    )

    assert first.text == second.text == "cached response"
    assert model.calls == 1


def test_gemini_does_not_retry_exhausted_quota(monkeypatch):
    gemini_client._RESPONSE_CACHE.clear()

    class ExhaustedQuotaModel:
        calls = 0

        def generate_content(self, **request):
            self.calls += 1
            raise APIError(429, {"error": {"message": "daily quota exhausted"}})

    model = ExhaustedQuotaModel()
    monkeypatch.setattr(
        gemini_client,
        "get_gemini_client",
        lambda: type("FakeClient", (), {"models": model})(),
    )

    with pytest.raises(APIError):
        gemini_client.generate_content_with_retries(
            model="gemini-3.8-flash",
            contents="quota test",
        )

    assert model.calls == 1


@pytest.mark.parametrize(
    ("question", "interview_type", "category"),
    [
        ("How did you handle a production outage?", "Mixed", "behavioral"),
        ("What would you do if a deployment failed?", "Mixed", "situational"),
        ("Explain database indexes and their trade-offs.", "Mixed", "technical"),
        ("Why are you interested in this role?", "Mixed", "hr"),
    ],
)
def test_question_rubric_classifies_question_type(question, interview_type, category):
    rubric = evaluation_rubrics.get_question_rubric(question, interview_type)

    assert rubric["category"] == category
    assert rubric["version"] == evaluation_rubrics.RUBRIC_VERSION
    assert rubric["criteria"]


def test_local_technical_diagnostics_do_not_claim_correctness():
    transcript = "I designed a queue for asynchronous tasks."
    diagnostics = evaluation_rubrics.transcript_diagnostics(
        "Explain your queue design.",
        transcript,
    )

    accuracy = next(
        item for item in diagnostics["evidence"]
        if item["criterion"] == "conceptual_accuracy"
    )
    assert accuracy["status"] == "unavailable"
    assert accuracy["excerpt"] is None
    assert all(
        item["excerpt"] is None or item["excerpt"] in transcript
        for item in diagnostics["evidence"]
    )


def test_gemini_retries_legacy_configured_model_with_current_default(monkeypatch):
    gemini_client._RESPONSE_CACHE.clear()
    class MissingModelThenFallback:
        def __init__(self):
            self.models = []

        def generate_content(self, **request):
            self.models.append(request["model"])
            if request["model"] == "gemini-2.5-flash":
                raise APIError(404, {"error": {"message": "model not found"}})
            return type("FakeResponse", (), {"text": "ready"})()

    model = MissingModelThenFallback()
    monkeypatch.setattr(
        gemini_client,
        "get_gemini_client",
        lambda: type("FakeClient", (), {"models": model})(),
    )

    response = gemini_client.generate_content_with_retries(
        model="gemini-2.5-flash",
        contents="synthetic",
    )

    assert response.text == "ready"
    assert model.models == ["gemini-2.5-flash", "gemini-3.8-flash"]


def test_gemini_client_uses_a_bounded_request_timeout_and_no_internal_retries(monkeypatch):
    captured = {}
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(gemini_client, "_client", None)
    monkeypatch.setattr(
        gemini_client.genai,
        "Client",
        lambda **kwargs: captured.update(kwargs) or object(),
    )

    gemini_client.get_gemini_client()

    http_options = captured["http_options"]
    assert gemini_client.GEMINI_REQUEST_TIMEOUT_MS == 120_000
    assert http_options.timeout == gemini_client.GEMINI_REQUEST_TIMEOUT_MS
    assert http_options.retry_options.attempts == 1


def test_gemini_model_can_be_switched_for_both_generation_and_grading(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    assert gemini_client.get_gemini_model() == "gemini-2.5-flash"
    assert interviews.get_gemini_model() == "gemini-2.5-flash"
    assert ai_grader.get_gemini_model() == "gemini-2.5-flash"


def test_gemini_model_defaults_to_a_supported_flash_model(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    assert gemini_client.get_gemini_model() == "gemini-3.8-flash"


def test_generate_questions_returns_ten_clean_resume_and_role_questions(client, monkeypatch):
    generated = "\n".join(
        (
            f"{index + 1}. How did your project {index + 1} prepare you for this role?"
            if index % 2 == 0
            else f"- How did your project {index + 1} prepare you for this role?"
        )
        for index in range(10)
    )
    fake_client = FakeClient(generated)
    monkeypatch.setattr(
        interviews,
        "generate_content_with_retries",
        lambda **request: fake_client.models.generate_content(**request),
    )

    response = client.post(
        "/api/v1/interviews/generate-questions",
        json={
            "interview_type": "Technical",
            "difficulty": "Medium",
            "job_description": "Backend engineer role",
            "resume_text": "Built a distributed task processing service",
        },
    )

    assert response.status_code == 200
    questions = response.json()["questions"]
    assert len(questions) == 10
    assert questions[0].startswith("How did your project 1")
    assert all(not question[0].isdigit() for question in questions)
    assert fake_client.models.model == "gemini-3.8-flash"
    assert "Interview type: Technical" in fake_client.models.contents
    assert "Difficulty: Medium" in fake_client.models.contents
    assert "Backend engineer role" in fake_client.models.contents
    assert "distributed task processing service" in fake_client.models.contents


def test_question_parser_pads_short_model_responses_to_ten():
    request = interviews.QuestionGenRequest(
        interview_type="Technical",
        difficulty="Medium",
        job_description="Backend engineer",
        resume_text="Built queue-based services",
    )

    questions = interviews._parse_questions(
        "- How did you design the queue?\n- How did you measure its reliability?",
        request,
    )

    assert len(questions) == 10
    assert questions[0] == "How did you design the queue?"
    assert all(not question.startswith("- ") for question in questions)


def test_context_fallback_uses_resume_job_type_and_difficulty():
    resume = "Built a Python payment reconciliation service."
    job = "Senior platform engineer. Required: Python, Kubernetes, distributed systems."

    behavioral = generate_contextual_fallback_questions(
        "Behavioral", "Easy (Beginner)", job, resume
    )
    behavioral_hard = generate_contextual_fallback_questions(
        "Behavioral", "Hard (Advanced)", job, resume
    )
    technical_easy = generate_contextual_fallback_questions(
        "Technical", "Easy (Beginner)", job, resume
    )
    technical_hard = generate_contextual_fallback_questions(
        "Technical", "Hard (Advanced)", job, resume
    )
    mixed = generate_contextual_fallback_questions("Mixed", "Medium", job, resume)

    assert all(len(questions) == 10 for questions in (
        behavioral, behavioral_hard, technical_easy, technical_hard, mixed
    ))
    assert behavioral != technical_hard
    assert behavioral != behavioral_hard
    assert technical_easy != technical_hard
    assert any("payment reconciliation service" in question for question in behavioral)
    assert any("python" in question.casefold() for question in technical_hard)
    assert any("tenfold" in question for question in technical_hard)
    assert mixed[0].lower().startswith("explain the design")
    assert "tell me about" in mixed[1].lower()


def test_context_fallback_does_not_copy_concatenated_job_description_text():
    questions = generate_contextual_fallback_questions(
        "Technical",
        "Easy",
        "AI & Machine Learning Engineer. GUItoinputresourceconstraints,visualizecurrentusage,andloghistoricalproductiondata",
        "Built a model monitoring service.",
    )

    assert len(questions) == 10
    assert all("GUItoinputresourceconstraints" not in question for question in questions)
    assert all("visualizecurrentusage" not in question for question in questions)


def test_generate_questions_uses_contextual_fallback_when_key_is_missing(client, monkeypatch):
    def missing_client(**request):
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY to enable Gemini.")

    monkeypatch.setattr(interviews, "generate_content_with_retries", missing_client)
    response = client.post(
        "/api/v1/interviews/generate-questions",
        json={
            "interview_type": "Behavioral",
            "difficulty": "Hard (Advanced)",
            "job_description": "Senior platform engineer. Required: Python, Kubernetes.",
            "resume_text": "Built a Python payment reconciliation service.",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["generation_mode"] == "context_fallback"
    assert len(result["questions"]) == 10
    assert any("payment reconciliation service" in question for question in result["questions"])
    assert all("Senior platform engineer" not in question for question in result["questions"])
    assert result["warning"]


def test_generate_questions_uses_role_question_bank_for_ai_ml_engineer(client, monkeypatch):
    def unexpected_gemini_call(**request):
        raise AssertionError("Known-role interviews should use the local question bank.")

    monkeypatch.setattr(interviews, "generate_content_with_retries", unexpected_gemini_call)
    response = client.post(
        "/api/v1/interviews/generate-questions",
        json={
            "interview_type": "Technical",
            "difficulty": "Medium (Intermediate)",
            "job_description": "We are seeking a driven and innovative AI & Machine Learning Engineer to help design, build, and optimize cutting-edge models.",
            "resume_text": "Built a model serving API.",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["generation_mode"] == "role_question_bank"
    assert result["question_source"] == "local_role_question_bank"
    assert len(result["questions"]) == 10
    assert "99% accuracy" in result["questions"][1]
    assert all("We are hiring" not in question for question in result["questions"])


def test_role_question_bank_filters_role_type_and_difficulty():
    technical = select_role_question_bank(
        "Machine Learning Engineer", "Technical", "Hard (Advanced)"
    )
    behavioral = select_role_question_bank(
        "AI & Machine Learning Engineer", "Behavioral", "Easy (Beginner)"
    )
    mixed = select_role_question_bank(
        "AI/ML Engineer", "Mixed", "Medium (Intermediate)"
    )

    assert len(technical) == len(behavioral) == len(mixed) == 10
    assert all(question.endswith(("?", ".")) for question in technical + behavioral + mixed)
    assert technical[0] != behavioral[0]


def test_generate_questions_reports_temporary_overload_without_blame_on_credentials(client, monkeypatch):
    def overloaded(**request):
        raise APIError(503, {"error": {"message": "high demand"}})

    monkeypatch.setattr(interviews, "generate_content_with_retries", overloaded)
    response = client.post(
        "/api/v1/interviews/generate-questions",
        json={
            "interview_type": "Technical",
            "difficulty": "Medium",
            "job_description": "Backend engineer role",
            "resume_text": "Built distributed services",
        },
    )

    assert response.status_code == 200
    assert response.json()["generation_mode"] == "context_fallback"
    assert "temporarily overloaded" in response.json()["warning"]
    assert "API key" not in response.json()["warning"]
    assert len(response.json()["questions"]) == 10


def test_generate_questions_rejects_incomplete_request(client):
    response = client.post(
        "/api/v1/interviews/generate-questions",
        json={"interview_type": "Technical"},
    )

    assert response.status_code == 422


def test_evaluate_answers_strips_markdown_and_returns_exact_schema(monkeypatch):
    result = {
        "overall_score": 4,
        "answer_scores": [4.5, 3.5],
        "sub_scores": {
            "nlp_relevance": 4.0,
            "nlp_clarity": 3.0,
            "speech_pacing": 3.5,
            "technical_depth": 4.5,
            "unexpected": 1.0,
        },
        "limitations": ["Only transcript text was available."],
        "strengths": ["Gave a concise implementation detail."],
        "improvements": ["Add the outcome."],
        "next_steps": ["Retry with a measurable result."],
        "confidence_analysis": {
            "score": 3.5,
            "observations": ["Used direct first-person language."],
        },
        "answer_feedback": [
            {
                "what_worked": ["Named the queue design."],
                "what_to_improve": ["Explain the result."],
                "score_breakdown": {
                    "relevance": 4.5,
                    "substance": 4.5,
                    "supporting_detail": 4.5,
                    "clarity": 4.5,
                },
                "suggestion": "Add the impact of the queue.",
                "structure": {"situation": True, "task": False, "action": True, "result": False},
                "structure_applicable": False,
                "accuracy_assessment": {
                    "status": "uncertain",
                    "explanation": "The design claim depends on workload assumptions.",
                    "claims_to_verify": ["The queue improved throughput."],
                },
                "verbal_confidence_score": 3.5,
                "verbal_confidence_observations": ["Used direct language."],
            },
            {
                "what_worked": ["Named integration tests."],
                "what_to_improve": ["Explain coverage."],
                "score_breakdown": {
                    "relevance": 3.5,
                    "substance": 3.5,
                    "supporting_detail": 3.5,
                    "clarity": 3.5,
                },
                "suggestion": "Describe what the tests verified.",
                "structure": {"situation": False, "task": False, "action": True, "result": False},
                "accuracy_assessment": {
                    "status": "consistent",
                    "explanation": "Integration tests can verify behavior across service boundaries.",
                    "claims_to_verify": [],
                },
                "verbal_confidence_score": 3,
                "verbal_confidence_observations": ["Used direct language."],
            },
        ],
        "extra": "must not be returned",
    }
    calls = []

    def generate_one_answer(**request):
        calls.append(request["contents"])
        answer_index = 0 if "Question: Explain the design." in request["contents"] else 1
        single_result = {
            **result,
            "answer_scores": [result["answer_scores"][answer_index]],
            "answer_feedback": [result["answer_feedback"][answer_index]],
        }
        return type(
            "FakeResponse",
            (),
            {"text": f"Evaluation complete:\n```json\n{json.dumps(single_result)}\n```"},
        )()

    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        generate_one_answer,
    )

    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers(
            [
                {
                    "question": "Explain the design.",
                    "transcript": "I used a queue.",
                    "interview_type": "Technical",
                    "target_role": "Backend Engineer",
                },
                {"question": "How did you test it?", "transcript": "With integration tests."},
            ]
        )
    )

    assert {
        "overall_score",
        "answer_scores",
        "sub_scores",
        "limitations",
        "strengths",
        "improvements",
        "next_steps",
        "confidence_analysis",
        "answer_feedback",
        "answer_metrics",
    }.issubset(evaluated)
    assert set(evaluated["sub_scores"]) == {
        "nlp_relevance",
        "nlp_clarity",
        "speech_pacing",
        "technical_depth",
    }
    assert evaluated["answer_scores"] == [4.5, 3.5]
    assert evaluated["overall_score"] == 4.0
    assert evaluated["evaluation_method"] == "gemini"
    assert evaluated["limitations"] == [
        "Only transcript text was available.",
        "Only transcript text was available; audio and visual delivery were not scored by the AI grader.",
    ]
    assert evaluated["answer_feedback"][0]["suggestion"] == "Add the impact of the queue."
    assert evaluated["answer_feedback"][0]["accuracy_assessment"] == {
        "status": "uncertain",
        "explanation": "The design claim depends on workload assumptions.",
        "claims_to_verify": ["The queue improved throughput."],
    }
    assert evaluated["answer_feedback"][0]["structure_assessed"] is False
    assert evaluated["confidence_analysis"]["score"] == 3.5
    assert evaluated["answer_metrics"][0]["word_count"] == 4
    assert evaluated["answer_metrics"][0]["words_per_minute"] is None
    assert len(calls) == 2
    assert "Question: Explain the design." in calls[0]
    assert "Backend Engineer" in calls[0]
    assert "Interview type: Technical" in calls[0]
    assert "Question rubric (version" in calls[0]
    assert "Question: How did you test it?" in calls[1]
    assert "Question: How did you test it?" not in calls[0]


def test_grader_evaluates_answers_sequentially_and_continues_after_failure(monkeypatch):
    calls = []

    def generate_one_answer(**request):
        contents = request["contents"]
        calls.append(contents)
        if "Question: First question?" in contents:
            raise APIError(503, {"error": {"message": "service unavailable"}})
        answer = {
            "overall_score": 4,
            "answer_scores": [4],
            "sub_scores": {},
            "answer_feedback": [{
                "score_breakdown": {
                    "relevance": 4,
                    "substance": 4,
                    "supporting_detail": 4,
                    "clarity": 4,
                },
                "accuracy_assessment": {
                    "status": "consistent",
                    "explanation": "The claim is consistent with established practice.",
                    "claims_to_verify": [],
                },
            }],
        }
        return type("FakeResponse", (), {"text": json.dumps(answer)})()

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", generate_one_answer)
    evaluated = asyncio.run(ai_grader.evaluate_interview_answers([
        {"question": "First question?", "transcript": "I designed and built the first service."},
        {"question": "Second question?", "transcript": "I used integration tests to verify the service."},
    ]))

    assert len(calls) == 2
    assert "Question: First question?" in calls[0]
    assert "Question: Second question?" in calls[1]
    assert evaluated["evaluation_method"] == "mixed"
    assert evaluated["answer_feedback"][0]["evaluation_method"] == "transcript_heuristic"
    assert evaluated["answer_feedback"][1]["evaluation_method"] == "gemini"
    assert evaluated["answer_feedback"][1]["accuracy_assessment"]["status"] == "consistent"
    assert any("temporarily overloaded for this answer" in item for item in evaluated["limitations"])


def test_grader_retries_an_ai_response_missing_factuality_assessment(monkeypatch):
    calls = []

    def generate_response(**request):
        calls.append(request["contents"])
        feedback = {
            "score_breakdown": {
                "relevance": 4,
                "substance": 4,
                "supporting_detail": 4,
                "clarity": 4,
            },
        }
        if len(calls) > 1:
            feedback["accuracy_assessment"] = {
                "status": "uncertain",
                "explanation": "The transcript lacks enough context to verify the claim.",
                "claims_to_verify": ["The service handled the stated peak load."],
            }
        return type(
            "FakeResponse",
            (),
            {"text": json.dumps({"answer_feedback": [feedback]})},
        )()

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", generate_response)
    evaluated = asyncio.run(ai_grader.evaluate_interview_answers([
        {"question": "Explain the design.", "transcript": "I designed a queue for background work."},
    ]))

    assert len(calls) == 2
    assert "omitted a valid accuracy_assessment" in calls[1]
    assert evaluated["answer_feedback"][0]["evaluation_method"] == "gemini"
    assert evaluated["answer_feedback"][0]["accuracy_assessment"]["status"] == "uncertain"


def test_grader_discards_evidence_excerpt_not_found_in_transcript(monkeypatch):
    result = {
        "answer_feedback": [{
            "score_breakdown": {
                "relevance": 4,
                "substance": 4,
                "supporting_detail": 4,
                "clarity": 4,
            },
            "accuracy_assessment": {
                "status": "consistent",
                "explanation": "The claim is consistent with established knowledge.",
                "claims_to_verify": [],
            },
            "evidence": [{
                "criterion": "reasoning",
                "status": "directly_observed",
                "excerpt": "This fabricated quote is not in the answer.",
                "finding": "The answer explained its reasoning.",
                "why_it_matters": "Reasoning makes the answer easier to assess.",
                "confidence": "high",
            }],
        }],
    }
    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        lambda **request: type("FakeResponse", (), {"text": json.dumps(result)})(),
    )

    evaluated = asyncio.run(ai_grader.evaluate_interview_answers([{
        "question": "Explain your design.",
        "transcript": "I used a queue for background tasks.",
    }]))

    evidence = evaluated["answer_feedback"][0]["evidence"]
    assert all(
        item["excerpt"] is None or item["excerpt"] in "I used a queue for background tasks."
        for item in evidence
    )
    assert any(
        "did not match the saved transcript" in item
        for item in evaluated["limitations"]
    )


def test_grader_gives_no_credit_for_missing_or_placeholder_transcript(monkeypatch):
    def unavailable(**request):
        raise RuntimeError("Gemini is not configured.")

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", unavailable)
    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([
            {"question": "Explain model evaluation.", "transcript": "No response recorded."},
        ])
    )

    assert evaluated["answer_scores"] == [None]
    assert evaluated["overall_score"] is None
    assert evaluated["answer_metrics"][0]["word_count"] == 0
    assert evaluated["answer_feedback"][0]["answer_status"] == "not_answered"
    assert evaluated["answer_feedback"][0]["what_worked"] == []
    assert "speech_pacing" not in evaluated["sub_scores"]


def test_ai_scores_and_feedback_are_discarded_without_a_transcript(monkeypatch):
    result = {
        "overall_score": 5.0,
        "sub_scores": {"technical_depth": 5.0},
        "strengths": ["Demonstrated strong technical skill."],
        "confidence_analysis": {"score": 5.0, "observations": ["Very confident."]},
        "answer_feedback": [{
            "score_breakdown": {
                "relevance": 5,
                "substance": 5,
                "supporting_detail": 5,
                "clarity": 5,
            },
            "what_worked": ["Excellent explanation."],
            "what_to_improve": [],
        }],
    }
    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        lambda **request: type("FakeResponse", (), {"text": json.dumps(result)})(),
    )

    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([{
            "question": "Explain the architecture.",
            "transcript": "No transcript recorded.",
        }])
    )

    feedback = evaluated["answer_feedback"][0]
    assert evaluated["overall_score"] is None
    assert evaluated["answer_scores"] == [None]
    assert evaluated["sub_scores"] == {}
    assert evaluated["strengths"] == []
    assert evaluated["confidence_analysis"]["score"] is None
    assert feedback["score_breakdown"] is None
    assert feedback["what_worked"] == []
    assert feedback["answer_status"] == "not_answered"


def test_overall_score_excludes_unanswered_questions(monkeypatch):
    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        lambda **request: (_ for _ in ()).throw(RuntimeError("Gemini is not configured.")),
    )

    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([
            {"question": "Explain model evaluation.", "transcript": "No response recorded."},
            {
                "question": "Explain model evaluation.",
                "transcript": (
                    "I compared model predictions against a held-out test set and reviewed "
                    "precision and recall before deployment."
                ),
            },
        ])
    )

    assert evaluated["answer_scores"][0] is None
    assert evaluated["answer_scores"][1] is not None
    assert evaluated["overall_score"] == evaluated["answer_scores"][1]
    assert evaluated["answer_feedback"][0]["evaluation_method"] == "not_evaluated"


def test_fallback_scores_usable_short_answer_with_nlp_rubric(monkeypatch):
    def unavailable(**request):
        raise RuntimeError("Gemini is not configured.")

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", unavailable)
    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([
            {"question": "Explain how you evaluated your model.", "transcript": "I liked it."},
        ])
    )

    assert evaluated["answer_scores"][0] is not None
    assert evaluated["overall_score"] == evaluated["answer_scores"][0]
    assert evaluated["answer_feedback"][0]["what_worked"] == []
    assert evaluated["answer_feedback"][0]["evaluation_method"] == "transcript_heuristic"
    assert evaluated["answer_feedback"][0]["score_breakdown"] is not None
    assert "nlp_relevance" in evaluated["sub_scores"]
    assert "nlp_clarity" in evaluated["sub_scores"]
    assert any("transcript heuristics" in note for note in evaluated["limitations"])
    assert evaluated["answer_feedback"][0]["accuracy_assessment"]["status"] == "not_assessed"


def test_transcript_fallback_does_not_claim_unverified_star_or_fact_check(monkeypatch):
    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        lambda **request: (_ for _ in ()).throw(RuntimeError("Gemini is not configured.")),
    )

    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([{
            "question": "Explain how you handled a production outage.",
            "transcript": (
                "Our checkout service was failing during a release. I diagnosed the "
                "database connection pool and rolled back the deployment."
            ),
        }])
    )

    feedback = evaluated["answer_feedback"][0]
    assert feedback["structure_applicable"] is True
    assert feedback["structure_assessed"] is False
    assert feedback["accuracy_assessment"]["status"] == "not_assessed"
    assert "not available for this answer" in feedback["accuracy_assessment"]["explanation"]
    assert "Gemini was unavailable" not in feedback["accuracy_assessment"]["explanation"]
    assert "before-and-after result" in " ".join(feedback["what_to_improve"])
    assert "Use Situation, Task, Action, Result" not in feedback["suggestion"]


def test_keyword_only_result_does_not_count_as_outcome_or_strength(monkeypatch):
    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        lambda **request: (_ for _ in ()).throw(RuntimeError("Gemini is not configured.")),
    )

    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([{
            "question": "Explain your design decision.",
            "transcript": (
                "The result was a queue for asynchronous tasks. It kept the worker "
                "separate from the request handler."
            ),
        }])
    )

    feedback = evaluated["answer_feedback"][0]
    assert feedback["structure_applicable"] is False
    assert feedback["what_worked"] == []
    assert feedback["structure_assessed"] is False


def test_filler_metrics_ignore_content_word_like_but_count_vocal_filler():
    conversational_like = ai_grader._transcript_metrics({
        "transcript": "I like the design because it keeps the service simple.",
    })
    spoken_filler = ai_grader._transcript_metrics({
        "transcript": "Um, I built the service.",
    })

    assert conversational_like["filler_count"] == 0
    assert spoken_filler["filler_count"] == 1
    assert spoken_filler["fillers"] == {"um": 1}


def test_grader_does_not_apply_a_word_count_cap_to_ai_scored_answers(monkeypatch):
    result = {
        "overall_score": 5.0,
        "answer_scores": [5.0, 4.0],
        "sub_scores": {
            "nlp_relevance": 5.0,
            "nlp_clarity": 5.0,
            "speech_pacing": 5.0,
            "technical_depth": 5.0,
        },
        "answer_feedback": [
            {
                "score_breakdown": {
                    "relevance": 5,
                    "substance": 5,
                    "supporting_detail": 5,
                    "clarity": 5,
                },
                "accuracy_assessment": {
                    "status": "consistent",
                    "explanation": "The answer accurately describes this metric.",
                    "claims_to_verify": [],
                },
            },
            {
                "score_breakdown": {
                    "relevance": 4,
                    "substance": 4,
                    "supporting_detail": 4,
                    "clarity": 4,
                },
                "accuracy_assessment": {
                    "status": "consistent",
                    "explanation": "The deployment statement is plausible.",
                    "claims_to_verify": [],
                },
            },
        ],
    }

    def generate_one_answer(**request):
        answer_index = (
            0
            if "Question: Explain model evaluation." in request["contents"]
            else 1
        )
        single_result = {
            **result,
            "answer_scores": [result["answer_scores"][answer_index]],
            "answer_feedback": [result["answer_feedback"][answer_index]],
        }
        return type("FakeResponse", (), {"text": json.dumps(single_result)})()

    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        generate_one_answer,
    )
    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([
            {"question": "Explain model evaluation.", "transcript": "AUC."},
            {
                "question": "How did you deploy the model?",
                "transcript": "I deployed it with a monitored service.",
            },
        ])
    )

    assert evaluated["answer_scores"] == [5.0, 4.0]
    assert evaluated["overall_score"] == 4.5
    assert evaluated["sub_scores"]["nlp_relevance"] == 5.0


def test_ai_score_uses_the_explained_weighted_rubric(monkeypatch):
    result = {
        "overall_score": 5.0,
        "answer_scores": [5.0],
        "sub_scores": {},
        "answer_feedback": [{
            "score_breakdown": {
                "relevance": 4,
                "substance": 2,
                "supporting_detail": 3,
                "clarity": 5,
            },
            "score_basis": "The answer is relevant but gives little explanation.",
            "what_worked": ["Answered the question directly."],
            "what_to_improve": ["Explain why the approach works."],
        }],
    }
    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        lambda **request: type("FakeResponse", (), {"text": json.dumps(result)})(),
    )

    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([{
            "question": "Explain how you evaluated your model.",
            "transcript": (
                "I compared the model against a held-out test set and reviewed its "
                "precision and recall before deployment."
            ),
        }])
    )

    feedback = evaluated["answer_feedback"][0]
    assert evaluated["answer_scores"] == [3.2]
    assert evaluated["overall_score"] == 3.2
    assert feedback["score_breakdown"] == {
        "relevance": 4.0,
        "substance": 2.0,
        "supporting_detail": 3.0,
        "clarity": 5.0,
    }
    assert feedback["score_basis"] == "The answer is relevant but gives little explanation."


def test_explicit_i_dont_know_is_not_scored_for_repeating_question_term(monkeypatch):
    result = {
        "overall_score": 4.0,
        "answer_scores": [4.0],
        "sub_scores": {},
        "answer_feedback": [{
            "score_breakdown": {
                "relevance": 4,
                "substance": 4,
                "supporting_detail": 4,
                "clarity": 4,
            },
            "what_worked": ["Good answer."],
            "what_to_improve": [],
        }],
    }
    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        lambda **request: type("FakeResponse", (), {"text": json.dumps(result)})(),
    )
    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([{
            "question": "What is overfitting?",
            "transcript": "Sorry. I don't know what overfitting is.",
        }])
    )

    assert evaluated["answer_scores"] == [0.0]
    assert evaluated["overall_score"] == 0.0
    feedback = evaluated["answer_feedback"][0]
    assert feedback["evaluation_method"] == "transcript_heuristic"
    assert feedback["what_worked"] == []
    assert feedback["score_breakdown"] == {
        "relevance": 0.0,
        "substance": 0.0,
        "supporting_detail": 0.0,
        "clarity": 0.0,
    }
    assert "no explanation" in feedback["what_to_improve"][0]
    assert "definition question" in feedback["suggestion"]


def test_gemini_factuality_assessment_survives_fallback_scoring(monkeypatch):
    result = {
        "overall_score": 4.0,
        "answer_scores": [4.0],
        "sub_scores": {},
        "answer_feedback": [{
            "accuracy_assessment": {
                "status": "consistent",
                "explanation": "The queue behavior described is consistent with the claim.",
                "claims_to_verify": [],
            },
        }],
    }
    monkeypatch.setattr(
        ai_grader,
        "generate_content_with_retries",
        lambda **request: type("FakeResponse", (), {"text": json.dumps(result)})(),
    )

    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([{
            "question": "Explain your design.",
            "transcript": "I built a queue for asynchronous tasks.",
        }])
    )

    feedback = evaluated["answer_feedback"][0]
    assert feedback["evaluation_method"] == "transcript_heuristic"
    assert feedback["accuracy_assessment"]["status"] == "consistent"
    assert feedback["accuracy_assessment"]["explanation"] == (
        "The queue behavior described is consistent with the claim."
    )


def test_grader_reports_provider_http_status_when_using_fallback(monkeypatch):
    def unavailable(**request):
        raise APIError(503, {"error": {"message": "service unavailable"}})

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", unavailable)
    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([
            {"question": "Explain your design.", "transcript": "I used a queue."}
        ])
    )

    assert any("temporarily overloaded" in limitation for limitation in evaluated["limitations"])


@pytest.mark.parametrize(
    ("provider_message", "expected_limitation"),
    [
        ("daily quota exhausted", "exhausted project quota"),
        ("requests per minute exceeded", "rate-limited this answer"),
    ],
)
def test_grader_handles_provider_http_429_without_crashing(
    monkeypatch, provider_message, expected_limitation
):
    def rate_limited(**request):
        raise APIError(429, {"error": {"message": provider_message}})

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", rate_limited)
    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([
            {"question": "Explain your design.", "transcript": "I used a queue."}
        ])
    )

    assert any(
        expected_limitation in limitation
        for limitation in evaluated["limitations"]
    )


def test_grader_explains_how_to_fix_gemini_authentication(monkeypatch):
    def unauthorized(**request):
        raise APIError(401, {"error": {"message": "unauthorized"}})

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", unauthorized)
    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([
            {"question": "Explain your design.", "transcript": "I designed a queue for background work."}
        ])
    )

    limitation = evaluated["limitations"][0]
    assert "HTTP 401" in limitation
    assert "project-root .env" in limitation
    assert "restart the backend" in limitation
    assert "transcript-based fallback" in limitation


def test_grader_uses_fallback_when_provider_request_times_out(monkeypatch):
    def timeout(**request):
        raise TimeoutError("request exceeded its deadline")

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", timeout)
    evaluated = asyncio.run(
        ai_grader.evaluate_interview_answers([
            {"question": "Explain your design.", "transcript": "I designed and built the service."}
        ])
    )

    assert len(evaluated["answer_feedback"]) == 1
    assert any("timed out" in limitation for limitation in evaluated["limitations"])


def test_submit_interview_persists_answer_score_in_analysis_results(
    client, db_session, monkeypatch
):
    user = User(email="pipeline-test@example.com", hashed_password="test-password")
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    app.dependency_overrides[deps.get_current_user] = lambda: user
    monkeypatch.setattr(
        interviews,
        "evaluate_interview_answers",
        lambda answers: asyncio.sleep(
            0,
            result={
                "overall_score": 4.0,
                "answer_scores": [4.5],
                "sub_scores": {"nlp_relevance": 4.0},
                "limitations": [],
                "strengths": ["Clear example."],
                "improvements": ["Add a result."],
                "next_steps": ["Retry with STAR."],
                "confidence_analysis": {"score": None, "observations": []},
                "answer_feedback": [{
                    "what_worked": ["Used a project example."],
                    "what_to_improve": ["State the result."],
                    "suggestion": "Add a measurable result.",
                    "structure": {"situation": True, "task": False, "action": True, "result": False},
                    "verbal_confidence_score": None,
                    "verbal_confidence_observations": [],
                }],
                "answer_metrics": [{
                    "word_count": 3,
                    "duration_seconds": 10,
                    "words_per_minute": 18.0,
                    "filler_count": 0,
                    "fillers": {},
                }],
            },
        ),
    )

    try:
        response = client.post(
            "/api/v1/interviews/",
            json={
                "answers": [{"question": "Explain your project.", "transcript": "I built it."}],
                "interview_type": "Technical",
                "target_role": "Backend Engineer",
            },
        )
        report = client.get(f"/api/v1/interviews/{response.json()['id']}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert response.status_code == 200
    assert len(response.json()["answer_ids"]) == 1
    assert report.status_code == 200
    answer = db_session.query(Answer).one()
    assert answer.analysis_results["score"] == 4.5
    assert answer.analysis_results["metrics"]["word_count"] == 3
    assert answer.question_text == "Explain your project."
    assert answer.feedback["what_worked"] == ["Used a project example."]
    assert answer.feedback["interview_summary"]["next_steps"] == ["Retry with STAR."]
    assert answer.feedback["interview_summary"]["interview_type"] == "Technical"
    assert answer.feedback["interview_summary"]["target_role"] == "Backend Engineer"
    assert report.json()["answers"][0]["feedback"]["suggestion"] == "Add a measurable result."
    assert report.json()["next_steps"] == ["Retry with STAR."]


def test_recording_upload_persists_video_and_is_available_to_owner(
    client, db_session, tmp_path, monkeypatch
):
    user = User(email="recording-test@example.com", hashed_password="test-password")
    db_session.add(user)
    db_session.commit()
    interview = Interview(user_id=user.id, status="completed", overall_score=3.0)
    db_session.add(interview)
    db_session.commit()
    answer = Answer(
        interview_id=interview.id,
        question_text="Explain the design.",
        transcript="I used a queue.",
        analysis_results={"score": 3.0},
        feedback={},
    )
    db_session.add(answer)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    monkeypatch.setattr(interviews, "evaluate_interview_answers", _pipeline_evaluation)

    try:
        upload = client.post(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/recording",
            files={"recording": ("answer.webm", b"fake-webm-bytes", "video/webm")},
        )
        playback = client.get(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/recording"
        )
        report = client.get(f"/api/v1/interviews/{interview.id}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert upload.status_code == 200
    assert playback.status_code == 200
    assert playback.content == b"fake-webm-bytes"
    assert playback.headers["content-disposition"].startswith("inline;")
    assert report.status_code == 200
    assert report.json()["answers"][0]["recording_urls"] == [
        f"/interviews/{interview.id}/answers/{answer.id}/recording?version=0"
    ]
    db_session.refresh(answer)
    assert answer.video_path
    assert answer.feedback["recording_history"] == [answer.video_path]


def test_report_finds_saved_recording_file_when_answer_path_metadata_is_missing(
    client, db_session, tmp_path, monkeypatch
):
    user = User(email="orphan-recording@example.com", hashed_password="test-password")
    db_session.add(user)
    db_session.commit()
    interview = Interview(user_id=user.id, status="completed", overall_score=3.0)
    db_session.add(interview)
    db_session.commit()
    answer = Answer(
        interview_id=interview.id,
        question_text="Describe your approach.",
        transcript="I planned the work.",
        analysis_results={"score": 3.0},
        feedback={},
    )
    db_session.add(answer)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    answer_directory = tmp_path / str(interview.id)
    answer_directory.mkdir()
    recording_path = answer_directory / f"{answer.id}-orphan.webm"
    recording_path.write_bytes(b"orphaned-recording")

    try:
        report = client.get(f"/api/v1/interviews/{interview.id}")
        playback = client.get(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/recording?version=0"
        )
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert report.status_code == 200
    assert report.json()["answers"][0]["recording_available"] is True
    assert report.json()["answers"][0]["recording_urls"] == [
        f"/interviews/{interview.id}/answers/{answer.id}/recording?version=0"
    ]
    assert playback.status_code == 200
    assert playback.content == b"orphaned-recording"


def test_retry_updates_answer_and_persists_before_after_scores(
    client, db_session, monkeypatch
):
    user = User(email="retry-test@example.com", hashed_password="test-password")
    db_session.add(user)
    db_session.commit()
    interview = Interview(user_id=user.id, status="completed", overall_score=2.0)
    db_session.add(interview)
    db_session.commit()
    answer = Answer(
        interview_id=interview.id,
        question_text="Tell me about a project.",
        transcript="I worked on a project.",
        analysis_results={"score": 2.0},
        feedback={"what_worked": ["Started with context."]},
    )
    db_session.add(answer)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    async def evaluate_retry(answers):
        return {
            "overall_score": 4.0,
            "answer_scores": [4.0],
            "answer_feedback": [{
                "what_worked": ["Clear action and result."],
                "what_to_improve": [],
                "suggestion": "Keep this structure.",
                "structure": {"situation": True, "task": True, "action": True, "result": True},
                "verbal_confidence_score": 4.0,
                "verbal_confidence_observations": ["Used direct language."],
            }],
            "answer_metrics": [{"word_count": 22}],
            "sub_scores": {},
            "limitations": [],
            "strengths": [],
            "improvements": [],
            "next_steps": [],
            "confidence_analysis": {},
        }

    monkeypatch.setattr(interviews, "evaluate_interview_answers", evaluate_retry)
    try:
        response = client.post(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/retry",
            json={"transcript": "I planned it, led the implementation, and reduced latency by 30%.", "duration_seconds": 20},
        )
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert response.status_code == 200
    assert response.json()["score_change"] == 2.0
    db_session.refresh(answer)
    assert answer.transcript.startswith("I planned it")
    assert answer.analysis_results["score"] == 4.0
    assert answer.feedback["original_attempt"]["score"] == 2.0
    assert answer.feedback["retry_comparison"]["retry_score"] == 4.0


async def _pipeline_evaluation(answers):
    return {
        "overall_score": 3.5,
        "answer_scores": [3.5],
        "sub_scores": {
            "nlp_relevance": 3.5,
            "nlp_clarity": 4.0,
            "speech_pacing": 3.0,
            "technical_depth": 3.5,
        },
        "limitations": [],
        "strengths": ["Explained a relevant example."],
        "improvements": ["Add a measurable result."],
        "next_steps": ["Use a concise STAR structure."],
        "confidence_analysis": {"score": None, "observations": []},
        "answer_feedback": [{
            "what_worked": ["Explained a relevant example."],
            "what_to_improve": ["Add a measurable result."],
            "suggestion": "State the impact of your work.",
            "structure": {"situation": True, "task": True, "action": True, "result": False},
            "verbal_confidence_score": None,
            "verbal_confidence_observations": [],
        }],
        "answer_metrics": [{
            "word_count": 18,
            "duration_seconds": 12,
            "words_per_minute": 90.0,
            "filler_count": 0,
            "fillers": {},
        }],
    }


def _create_answer_owner(db_session, email):
    user = User(email=email, hashed_password="test-password")
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    app.dependency_overrides[deps.get_current_user] = lambda: user
    return user


def test_results_report_excludes_unanswered_questions_and_shows_coverage(
    client, db_session
):
    user = _create_answer_owner(db_session, "coverage-report@example.com")
    interview = Interview(user_id=user.id, status="completed", overall_score=0.0)
    db_session.add(interview)
    db_session.flush()
    db_session.add_all([
        Answer(
            interview_id=interview.id,
            question_text="Describe your approach.",
            transcript="No response recorded.",
            analysis_results={"score": None, "metrics": {}},
            feedback={
                "answer_status": "not_answered",
                "evaluation_method": "not_evaluated",
                "interview_summary": {"score_method": "answer_mean_v2"},
            },
        ),
        Answer(
            interview_id=interview.id,
            question_text="Explain the result.",
            transcript="I compared the before and after results.",
            analysis_results={"score": 4.0, "metrics": {}},
            feedback={
                "answer_status": "answered",
                "evaluation_method": "gemini",
            },
        ),
    ])
    db_session.commit()

    response = client.get(f"/api/v1/interviews/{interview.id}")

    assert response.status_code == 200
    report = response.json()
    assert report["overall_score"] == 4.0
    assert report["score_method"] == "answer_mean_v2"
    assert report["assessment_coverage"] == {
        "total_answers": 2,
        "evaluated_answers": 1,
        "answers_needing_review": 1,
        "ai_evaluated_answers": 1,
        "fallback_evaluated_answers": 0,
        "coverage_percent": 50,
    }
    assert report["answers"][0]["score"] is None


def test_delete_interview_removes_answers_and_recordings(
    client, db_session, tmp_path, monkeypatch
):
    user = _create_answer_owner(db_session, "delete-interview@example.com")
    interview = Interview(user_id=user.id, status="completed", overall_score=4.0)
    db_session.add(interview)
    db_session.flush()
    answer = Answer(
        interview_id=interview.id,
        question_text="Describe a project.",
        transcript="I delivered a project.",
    )
    db_session.add(answer)
    db_session.commit()
    db_session.refresh(interview)
    db_session.refresh(answer)

    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    answer_directory = tmp_path / str(interview.id)
    answer_directory.mkdir()
    video_path = answer_directory / f"{answer.id}-video.webm"
    audio_path = answer_directory / f"{answer.id}-audio.webm"
    video_path.write_bytes(b"video")
    audio_path.write_bytes(b"audio")
    answer.video_path = str(video_path)
    answer.audio_path = str(audio_path)
    answer.feedback = {"recording_history": [str(video_path)]}
    db_session.commit()
    interview_id = interview.id
    answer_id = answer.id

    try:
        response = client.delete(f"/api/v1/interviews/{interview_id}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert response.status_code == 204
    assert db_session.query(Interview).filter(Interview.id == interview_id).first() is None
    assert db_session.query(Answer).filter(Answer.id == answer_id).first() is None
    assert not video_path.exists()
    assert not audio_path.exists()


def test_delete_interview_does_not_delete_another_users_interview(client, db_session):
    owner = User(email="interview-owner@example.com", hashed_password="test-password")
    other_user = User(email="other-interview-owner@example.com", hashed_password="test-password")
    db_session.add_all([owner, other_user])
    db_session.commit()
    interview = Interview(user_id=owner.id, status="completed", overall_score=4.0)
    db_session.add(interview)
    db_session.commit()
    interview_id = interview.id
    app.dependency_overrides[deps.get_current_user] = lambda: other_user

    try:
        response = client.delete(f"/api/v1/interviews/{interview_id}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert response.status_code == 404
    assert db_session.query(Interview).filter(Interview.id == interview_id).first() is not None


def test_recording_upload_transcribes_and_persists_multimodal_metrics(
    client, db_session, tmp_path, monkeypatch
):
    user = _create_answer_owner(db_session, "multimodal-test@example.com")
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    monkeypatch.setattr(interviews, "evaluate_interview_answers", _pipeline_evaluation)
    monkeypatch.setattr(
        interviews,
        "transcribe_audio",
        lambda path, content_type: {
            "status": "transcribed",
            "transcript": "I designed the service and reduced latency by thirty percent.",
            "message": None,
        },
    )
    monkeypatch.setattr(
        interviews,
        "analyze_video_vision",
        lambda path: {
            "status": "analyzed",
            "face_visibility_pct": 96.0,
            "forward_orientation_pct": 82.0,
            "camera_gaze_proxy_pct": 75.0,
            "sampled_frames": 12,
            "message": "Approximate visual cues only.",
        },
    )
    monkeypatch.setattr(
        interviews,
        "analyze_audio_speech",
        lambda path: {
            "status": "analyzed",
            "speech_pause_ratio": 0.1,
            "speech_pitch_variance": None,
            "speech_energy_variance": 0.04,
            "message": "Insufficient voiced frames for pitch measurement.",
        },
    )
    class FeatureGateOnly:
        available = True
        load_message = "Test scorer."

        @staticmethod
        def missing_features(features):
            return [
                "speech_pitch_variance"
            ] if features.get("speech_pitch_variance") is None else []

        @staticmethod
        def calculate_score(features):
            raise AssertionError("The test recording is missing a required feature.")

    monkeypatch.setattr(interviews, "performance_scorer", FeatureGateOnly())

    try:
        created = client.post(
            "/api/v1/interviews/",
            json={
                "answers": [{
                    "question": "Describe a challenging project.",
                    "transcript": "Browser speech transcript.",
                    "duration_seconds": 12,
                }],
                "difficulty": "Hard (Advanced)",
            },
        )
        interview_id = created.json()["id"]
        answer_id = created.json()["answer_ids"][0]
        uploaded = client.post(
            f"/api/v1/interviews/{interview_id}/answers/{answer_id}/recording",
            files={
                "recording": ("answer.webm", b"video-data", "video/webm"),
                "audio_recording": ("answer.webm", b"audio-data", "audio/webm"),
            },
            data={"analyze_visual": "true"},
        )
        report = client.get(f"/api/v1/interviews/{interview_id}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert created.status_code == 200
    assert uploaded.status_code == 200
    answer = db_session.query(Answer).one()
    db_session.refresh(answer)
    assert answer.transcript.startswith("I designed the service")
    assert answer.audio_path and Path(answer.audio_path).read_bytes() == b"audio-data"
    assert answer.analysis_results["metrics"]["transcription"]["status"] == "transcribed"
    assert answer.analysis_results["metrics"]["transcription"]["source"] == "deepgram"
    assert answer.analysis_results["metrics"]["visual_analysis"]["face_visibility_pct"] == 96.0
    assert answer.analysis_results["metrics"]["nlp_scores"]["nlp_clarity"] == 4.0
    assert answer.analysis_results["metrics"]["model_feature_vector"]["speech_pitch_variance"] is None
    assert answer.analysis_results["metrics"]["scoring"]["status"] == "insufficient_features"
    assert report.json()["answers"][0]["transcript"].startswith("I designed the service")


def test_recording_upload_falls_back_when_transcription_vision_and_model_are_unavailable(
    client, db_session, tmp_path, monkeypatch
):
    user = _create_answer_owner(db_session, "fallback-pipeline@example.com")
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    monkeypatch.setattr(interviews, "evaluate_interview_answers", _pipeline_evaluation)
    monkeypatch.setattr(
        interviews,
        "analyze_video_vision",
        lambda path: {"status": "unavailable", "message": "Video could not be decoded."},
    )

    class MissingModel:
        available = False
        load_message = "Trained Random Forest artifacts are not installed."

    monkeypatch.setattr(interviews, "performance_scorer", MissingModel())
    monkeypatch.setattr(
        interviews,
        "transcribe_audio",
        lambda path, content_type: {
            "status": "failed",
            "transcript": None,
            "message": "Provider unavailable.",
        },
    )

    try:
        created = client.post(
            "/api/v1/interviews/",
            json={"answers": [{
                "question": "Describe a project.",
                "transcript": "The browser transcript is still available.",
                "duration_seconds": 10,
            }]},
        )
        interview_id = created.json()["id"]
        answer_id = created.json()["answer_ids"][0]
        uploaded = client.post(
            f"/api/v1/interviews/{interview_id}/answers/{answer_id}/recording",
            files={
                "recording": ("answer.webm", b"video-data", "video/webm"),
                "audio_recording": ("answer.webm", b"audio-data", "audio/webm"),
            },
            data={"analyze_visual": "true"},
        )
        report = client.get(f"/api/v1/interviews/{interview_id}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert uploaded.status_code == 200
    answer = db_session.query(Answer).one()
    db_session.refresh(answer)
    assert answer.transcript == "The browser transcript is still available."
    assert answer.analysis_results["metrics"]["transcription"]["status"] == "browser_fallback"
    assert answer.analysis_results["metrics"]["visual_analysis"]["status"] == "unavailable"
    assert answer.analysis_results["metrics"]["scoring"]["status"] == "unavailable"
    assert "Random Forest artifacts are not installed" in answer.analysis_results["metrics"]["scoring"]["message"]
    assert report.json()["answers"][0]["transcript"] == "The browser transcript is still available."


def test_transcription_without_api_key_reports_unavailable(tmp_path, monkeypatch):
    audio_path = tmp_path / "answer.webm"
    audio_path.write_bytes(b"audio")
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)

    result = evaluation_engine.transcribe_audio(str(audio_path))

    assert result["status"] == "unavailable"
    assert result["transcript"] is None
    assert result["message"]


def test_transcription_provider_failure_is_explicit_and_does_not_leak_response(
    tmp_path, monkeypatch
):
    import requests

    audio_path = tmp_path / "answer.webm"
    audio_path.write_bytes(b"audio")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")

    def timeout(*args, **kwargs):
        raise requests.Timeout("secret provider details")

    monkeypatch.setattr(evaluation_engine.requests, "post", timeout)
    result = evaluation_engine.transcribe_audio(str(audio_path))

    assert result["status"] == "failed"
    assert result["transcript"] is None
    assert "secret provider details" not in result["message"]


def test_transcription_retries_a_temporary_provider_timeout(tmp_path, monkeypatch):
    import requests

    audio_path = tmp_path / "answer.webm"
    audio_path.write_bytes(b"audio")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    calls = []
    delays = []

    class SuccessfulResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": {
                    "channels": [{"alternatives": [{"transcript": "Recovered spoken answer."}]}]
                }
            }

    def timeout_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise requests.Timeout("temporary timeout")
        return SuccessfulResponse()

    monkeypatch.setattr(evaluation_engine.requests, "post", timeout_once)
    monkeypatch.setattr(evaluation_engine.time, "sleep", delays.append)

    result = evaluation_engine.transcribe_audio(str(audio_path))

    assert result["status"] == "transcribed"
    assert result["transcript"] == "Recovered spoken answer."
    assert len(calls) == 2
    assert delays == [0.5]


def test_saved_audio_transcription_retry_updates_the_answer(
    client, db_session, tmp_path, monkeypatch
):
    user = _create_answer_owner(db_session, "transcription-retry@example.com")
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    monkeypatch.setattr(interviews, "evaluate_interview_answers", _pipeline_evaluation)
    interview = Interview(user_id=user.id, status="completed", overall_score=0.0)
    db_session.add(interview)
    db_session.flush()
    answer = Answer(
        interview_id=interview.id,
        question_text="Describe a project.",
        transcript="",
        analysis_results={
            "score": 0.0,
            "metrics": {"transcription": {"status": "unavailable"}, "difficulty": "medium"},
        },
        feedback={},
    )
    db_session.add(answer)
    db_session.flush()
    audio_directory = tmp_path / str(interview.id)
    audio_directory.mkdir()
    audio_path = audio_directory / f"{answer.id}-retry.webm"
    audio_path.write_bytes(b"saved audio")
    answer.audio_path = str(audio_path)
    db_session.commit()
    db_session.refresh(interview)
    db_session.refresh(answer)
    monkeypatch.setattr(
        interviews,
        "transcribe_audio",
        lambda path, content_type: {
            "status": "transcribed",
            "transcript": "I designed the service and reduced latency by thirty percent.",
            "message": None,
        },
    )

    try:
        response = client.post(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/transcribe"
        )
        report = client.get(f"/api/v1/interviews/{interview.id}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert response.status_code == 200
    db_session.refresh(answer)
    assert answer.transcript.startswith("I designed the service")
    assert answer.analysis_results["metrics"]["transcription"]["status"] == "transcribed"
    assert answer.analysis_results["metrics"]["transcription"]["source"] == "deepgram"
    assert report.json()["answers"][0]["transcript"].startswith("I designed the service")
    assert report.json()["answers"][0]["transcription_retry_available"] is True


def test_saved_audio_with_no_speech_is_not_reported_as_provider_unavailable(
    client, db_session, tmp_path, monkeypatch
):
    user = _create_answer_owner(db_session, "empty-transcription@example.com")
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    interview = Interview(user_id=user.id, status="completed", overall_score=0.0)
    db_session.add(interview)
    db_session.flush()
    answer = Answer(
        interview_id=interview.id,
        question_text="Explain your answer.",
        transcript="",
        analysis_results={"score": 0.0, "metrics": {}},
        feedback={},
    )
    db_session.add(answer)
    db_session.flush()
    audio_directory = tmp_path / str(interview.id)
    audio_directory.mkdir()
    audio_path = audio_directory / f"{answer.id}-audio.webm"
    audio_path.write_bytes(b"recorded audio")
    answer.audio_path = str(audio_path)
    db_session.commit()
    monkeypatch.setattr(
        interviews,
        "transcribe_audio",
        lambda path, content_type: {
            "status": "empty",
            "transcript": None,
            "message": "No speech was detected in the recording.",
        },
    )

    try:
        response = client.post(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/transcribe"
        )
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert response.status_code == 422
    assert "selected microphone and input level" in response.json()["detail"]


def test_saved_audio_no_speech_uses_existing_browser_transcript(
    client, db_session, tmp_path, monkeypatch
):
    user = _create_answer_owner(db_session, "browser-transcript-fallback@example.com")
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    monkeypatch.setattr(interviews, "evaluate_interview_answers", _pipeline_evaluation)
    interview = Interview(user_id=user.id, status="completed", overall_score=0.0)
    db_session.add(interview)
    db_session.flush()
    browser_transcript = "I planned the migration and reduced processing time."
    answer = Answer(
        interview_id=interview.id,
        question_text="Explain your answer.",
        transcript=browser_transcript,
        analysis_results={"score": 0.0, "metrics": {}},
        feedback={},
    )
    db_session.add(answer)
    db_session.flush()
    audio_directory = tmp_path / str(interview.id)
    audio_directory.mkdir()
    audio_path = audio_directory / f"{answer.id}-audio.webm"
    audio_path.write_bytes(b"recorded audio")
    answer.audio_path = str(audio_path)
    db_session.commit()
    monkeypatch.setattr(
        interviews,
        "transcribe_audio",
        lambda path, content_type: {
            "status": "empty",
            "transcript": None,
            "message": "No speech was detected in the recording.",
        },
    )

    try:
        response = client.post(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/transcribe"
        )
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert response.status_code == 200
    db_session.refresh(answer)
    assert answer.transcript == browser_transcript
    assert answer.analysis_results["metrics"]["transcription"]["status"] == "browser_fallback"
    assert answer.analysis_results["metrics"]["transcription"]["source"] == "browser"


def test_vision_returns_unavailable_for_undecodable_recording(tmp_path):
    video_path = tmp_path / "invalid.webm"
    video_path.write_bytes(b"not a video")

    result = vision_engine.analyze_video_vision(str(video_path))

    assert result["status"] == "unavailable"
    assert result["message"]


def test_mediapipe_face_mesh_graph_initializes():
    face_mesh = vision_engine.mp.solutions.face_mesh.FaceMesh(static_image_mode=True)

    face_mesh.close()


def test_visual_opt_out_skips_vision_processing(client, db_session, tmp_path, monkeypatch):
    user = _create_answer_owner(db_session, "visual-opt-out@example.com")
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    monkeypatch.setattr(interviews, "evaluate_interview_answers", _pipeline_evaluation)
    monkeypatch.setattr(
        interviews,
        "analyze_video_vision",
        lambda path: (_ for _ in ()).throw(AssertionError("visual analysis should be skipped")),
    )

    try:
        created = client.post(
            "/api/v1/interviews/",
            json={"answers": [{
                "question": "Describe a project.",
                "transcript": "A browser transcript with enough detail.",
                "duration_seconds": 10,
            }]},
        )
        interview_id = created.json()["id"]
        answer_id = created.json()["answer_ids"][0]
        uploaded = client.post(
            f"/api/v1/interviews/{interview_id}/answers/{answer_id}/recording",
            files={"recording": ("answer.webm", b"video-data", "video/webm")},
            data={"analyze_visual": "false"},
        )
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert uploaded.status_code == 200
    answer = db_session.query(Answer).one()
    db_session.refresh(answer)
    assert answer.analysis_results["metrics"]["visual_analysis"]["status"] == "not_requested"


def test_correcting_transcript_regrades_without_losing_original_retry(client, db_session, monkeypatch):
    user = _create_answer_owner(db_session, "transcript-correction@example.com")
    interview = Interview(user_id=user.id, status="completed", overall_score=2.0)
    db_session.add(interview)
    db_session.commit()
    answer = Answer(
        interview_id=interview.id,
        question_text="Tell me about a project.",
        transcript="An inaccurate transcript.",
        analysis_results={
            "score": 2.0,
            "metrics": {
                "word_count": 4,
                "duration_seconds": 12,
                "words_per_minute": 20.0,
                "visual_analysis": {"status": "not_requested"},
                "difficulty": "medium",
            },
        },
        feedback={
            "original_attempt": {
                "transcript": "Original retry answer.",
                "score": 2.0,
                "metrics": {"word_count": 4},
            },
            "recording_history": [],
        },
    )
    db_session.add(answer)
    db_session.commit()
    monkeypatch.setattr(interviews, "evaluate_interview_answers", _pipeline_evaluation)

    try:
        response = client.patch(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/transcript",
            json={"transcript": "Corrected transcript with the accurate project details."},
        )
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert response.status_code == 200
    db_session.refresh(answer)
    assert answer.transcript.startswith("Corrected transcript")
    assert answer.feedback["original_attempt"]["transcript"] == "Original retry answer."
    assert answer.analysis_results["metrics"]["transcription"]["status"] == "user_corrected"


def test_reevaluate_endpoint_refreshes_existing_answer_without_changing_transcript(
    client, db_session, tmp_path, monkeypatch
):
    user = _create_answer_owner(db_session, "reevaluate-answer@example.com")
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    interview = Interview(user_id=user.id, status="completed", overall_score=1.0)
    db_session.add(interview)
    db_session.flush()
    answer = Answer(
        interview_id=interview.id,
        question_text="Describe a project.",
        transcript="I designed and deployed a service.",
        analysis_results={
            "score": 1.0,
            "metrics": {
                "duration_seconds": 12,
                "difficulty": "medium",
                "visual_analysis": {"status": "unavailable"},
                "transcription": {"status": "transcribed", "source": "deepgram"},
                "speech_analysis": {"status": "analyzed", "speech_pause_ratio": 0.1},
            },
        },
        feedback={
            "analysis_limitations": [
                "Gemini returned HTTP 404; this report uses transcript-based fallback feedback.",
                "Visual analysis could not process this recording (RuntimeError).",
            ],
            "interview_summary": {
                "limitations": [
                    "Gemini returned HTTP 404; this report uses transcript-based fallback feedback.",
                ],
                "strengths": ["Stale fallback strength."],
            },
        },
    )
    db_session.add(answer)
    db_session.flush()
    video_path = tmp_path / str(interview.id) / f"{answer.id}-video.mp4"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"saved video")
    answer.video_path = str(video_path)
    db_session.commit()
    monkeypatch.setattr(interviews, "evaluate_interview_answers", _pipeline_evaluation)
    monkeypatch.setattr(
        interviews,
        "analyze_video_vision",
        lambda path: {"status": "analyzed", "face_visibility_pct": 95},
    )

    try:
        response = client.post(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/reevaluate"
        )
        report = client.get(f"/api/v1/interviews/{interview.id}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert response.status_code == 200
    db_session.refresh(answer)
    db_session.refresh(interview)
    assert answer.transcript == "I designed and deployed a service."
    assert answer.analysis_results["score"] == 3.5
    assert answer.analysis_results["metrics"]["visual_analysis"] == {
        "status": "analyzed",
        "face_visibility_pct": 95,
    }
    assert answer.analysis_results["metrics"]["transcription"]["source"] == "deepgram"
    assert interview.overall_score == 3.5
    assert not any("HTTP 404" in item for item in report.json()["limitations"])
    assert not any("could not process" in item for item in report.json()["limitations"])
    assert "Stale fallback strength." not in report.json()["strengths"]


def test_retry_recording_reanalysis_updates_score_comparison_and_history(
    client, db_session, tmp_path, monkeypatch
):
    user = _create_answer_owner(db_session, "retry-recording@example.com")
    interview = Interview(user_id=user.id, status="completed", overall_score=2.0)
    db_session.add(interview)
    db_session.commit()
    monkeypatch.setattr(interviews, "RECORDING_DIRECTORY", tmp_path)
    monkeypatch.setattr(interviews, "evaluate_interview_answers", _pipeline_evaluation)
    original_path = tmp_path / str(interview.id) / "1-original.webm"
    original_path.parent.mkdir(parents=True)
    original_path.write_bytes(b"original-video")
    answer = Answer(
        interview_id=interview.id,
        question_text="Describe a project.",
        transcript="Original answer transcript.",
        video_path=str(original_path),
        analysis_results={"score": 2.0, "metrics": {"duration_seconds": 10, "difficulty": "medium"}},
        feedback={
            "original_attempt": {
                "transcript": "Original answer transcript.",
                "score": 2.0,
                "metrics": {"word_count": 4},
            },
            "retry_comparison": {
                "original_score": 2.0,
                "retry_score": 3.0,
                "score_change": 1.0,
            },
            "recording_history": [str(original_path)],
        },
    )
    db_session.add(answer)
    db_session.commit()

    try:
        uploaded = client.post(
            f"/api/v1/interviews/{interview.id}/answers/{answer.id}/recording",
            files={"recording": ("retry.webm", b"retry-video", "video/webm")},
            data={"analyze_visual": "false"},
        )
        report = client.get(f"/api/v1/interviews/{interview.id}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

    assert uploaded.status_code == 200
    db_session.refresh(answer)
    comparison = answer.feedback["retry_comparison"]
    assert comparison["original_score"] == 2.0
    assert comparison["retry_score"] == 3.5
    assert answer.feedback["original_attempt"]["transcript"] == "Original answer transcript."
    assert len(answer.feedback["recording_history"]) == 2
    assert len(report.json()["answers"][0]["recording_urls"]) == 2


@pytest.mark.parametrize(
    "phrase",
    [
        "don't know the answer",
        "I don't know the answer",
        "i do not know the answer to this question",
        "dont know the answer",
        "no idea",
        "I have no idea about this",
        "not sure",
        "cannot answer this",
        "I don't have an answer for this",
        "skip",
        "pass",
    ],
)
def test_nlp_evaluator_scores_zero_for_dont_know_variations(phrase):
    ans = {"question": "What is overfitting?", "transcript": phrase}
    res = local_evaluator.evaluate_answer_locally(ans, {})
    assert res["score"] == 0.0
    assert res["score_breakdown"] == {
        "relevance": 0.0,
        "substance": 0.0,
        "supporting_detail": 0.0,
        "clarity": 0.0,
    }
    assert res["evaluation_method"] == "transcript_heuristic"
    assert "no explanation" in res["what_to_improve"][0]


def test_get_interview_results_backfills_nlp_score_for_unevaluated_transcripts(client, db_session):
    user = _create_answer_owner(db_session, "nlp-backfill@example.com")
    interview = Interview(user_id=user.id, status="completed", overall_score=None)
    db_session.add(interview)
    db_session.flush()
    answer1 = Answer(
        interview_id=interview.id,
        question_text="Explain overfitting in machine learning.",
        transcript="Overfitting happens when a model memorizes the training data noise instead of the underlying distribution, causing poor validation performance.",
        analysis_results={"score": None, "metrics": {"word_count": 21}},
        feedback={},
    )
    answer2 = Answer(
        interview_id=interview.id,
        question_text="What is a neural network?",
        transcript="I don't know the answer to this question.",
        analysis_results={"score": None, "metrics": {"word_count": 8}},
        feedback={},
    )
    db_session.add_all([answer1, answer2])
    db_session.commit()

    try:
        report = client.get(f"/api/v1/interviews/{interview.id}")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)
    assert report.status_code == 200
    data = report.json()
    assert len(data["answers"]) == 2
    # Answer 1 gets a positive NLP score
    assert data["answers"][0]["score"] is not None
    assert data["answers"][0]["score"] > 1.0
    assert data["answers"][0]["feedback"]["evaluation_method"] == "transcript_heuristic"
    # Answer 2 gets zero score for "don't know"
    assert data["answers"][1]["score"] == 0.0
    assert data["answers"][1]["feedback"]["score_breakdown"] == {
        "relevance": 0.0,
        "substance": 0.0,
        "supporting_detail": 0.0,
        "clarity": 0.0,
    }
    # Overall score is computed and saved
    assert data["overall_score"] is not None
    assert data["overall_score"] > 0.0
    db_session.refresh(interview)
    assert interview.overall_score == data["overall_score"]


def test_answers_schema_includes_evaluation_status_and_loads_interview_results(db_session, client):
    from sqlalchemy import inspect
    inspector = inspect(db_session.bind)
    columns = {c["name"]: c for c in inspector.get_columns("answers")}
    assert "evaluation_status" in columns
    assert columns["evaluation_status"]["nullable"] is True

    user = User(
        email="test_eval_status@example.com",
        hashed_password="pw",
        is_active=True,
        is_admin=False,
    )
    db_session.add(user)
    db_session.commit()

    interview = Interview(user_id=user.id, status="completed")
    db_session.add(interview)
    db_session.commit()

    answer1 = Answer(
        interview_id=interview.id,
        question_text="Question 1",
        transcript="Test transcript response.",
        analysis_results={"score": 4.5, "metrics": {"word_count": 3}},
        feedback={"what_worked": ["Great answer"]},
        evaluation_status="completed",
    )
    answer2 = Answer(
        interview_id=interview.id,
        question_text="Question 2",
        transcript=None,
        analysis_results=None,
        feedback=None,
    )
    db_session.add_all([answer1, answer2])
    db_session.commit()
    db_session.refresh(answer2)
    assert answer2.evaluation_status == "queued"

    app.dependency_overrides[deps.get_current_user] = lambda: user
    try:
        res = client.get(f"/api/v1/interviews/{interview.id}")
        assert res.status_code == 200
        data = res.json()
        assert len(data["answers"]) == 2
        assert data["answers"][0]["evaluation_status"] == "completed"
        assert data["answers"][1]["evaluation_status"] == "queued"

        status_res = client.get(f"/api/v1/interviews/{interview.id}/status")
        assert status_res.status_code == 200
        status_data = status_res.json()
        assert status_data["total_answers"] == 2
        assert status_data["evaluated_answers"] == 1
        assert status_data["pending_answers"] == 1
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)

