import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.evaluation_rubrics import TRANSCRIPT_QUALITY_WARNING, assess_transcript_quality
from app.services.local_evaluator import evaluate_answer_locally


def _eval(question: str, transcript: str, interview_type: str = "technical") -> dict:
    return evaluate_answer_locally(
        {
            "interview_id": 999,
            "answer_id": 1,
            "question": question,
            "transcript": transcript,
            "interview_type": interview_type,
        },
        {"word_count": len(transcript.split()), "filler_count": 0, "duration_seconds": 35.0},
    )


def test_weighted_rubric_formula_is_preserved():
    result = _eval(
        "Why does RAG reduce hallucinations compared to standalone LLMs?",
        "Retrieval augmented generation fetches verified external documents before generation, "
        "so the language model grounds its response in retrieved context instead of guessing from parameters.",
    )
    sb = result["score_breakdown"]
    expected = round(
        sb["substance"] * 0.35
        + sb["relevance"] * 0.25
        + sb["supporting_detail"] * 0.25
        + sb["clarity"] * 0.15,
        1,
    )
    assert result["score"] == expected


def test_paraphrased_technical_answer_receives_fair_relevance_and_substance():
    result = _eval(
        "How do you handle missing values and outliers in a dataset?",
        "For incomplete entries I use median imputation so extreme values do not skew the distribution, "
        "and I inspect anomalies before deciding whether to clip or drop them.",
    )
    assert result["score_breakdown"]["relevance"] >= 2.5
    assert result["score_breakdown"]["substance"] >= 2.8
    assert result["score"] >= 2.8


def test_concise_complete_answer_is_not_penalized_for_brevity():
    result = _eval(
        "What is the difference between training, validation, and test sets?",
        "The training set fits model weights, the validation set tunes hyperparameters, "
        "and the test set evaluates generalization on unseen data.",
    )
    assert result["score_breakdown"]["clarity"] >= 3.5
    assert result["score"] >= 3.0


def test_detailed_relevant_answer_scores_higher_than_shallow_answer():
    q = "How would you evaluate a customer-support chatbot prompt template before rollout?"
    detailed = _eval(
        q,
        "I would build a diverse test suite with multi-turn edge cases and ambiguous queries, "
        "score outputs against a rubric, roll out behind feature flags, and monitor deflection rate and CSAT.",
    )
    shallow = _eval(q, "I would test it with users and see if it works well.")
    assert detailed["score"] > shallow["score"]
    assert detailed["score"] >= 3.2


def test_practical_example_answer_earns_supporting_detail():
    result = _eval(
        "Describe a backend performance bottleneck you fixed.",
        "In our FastAPI service, Postgres queries were slow under load because a table lacked an index. "
        "I added a composite index and Redis caching, which reduced p95 latency from 420ms to 65ms.",
        interview_type="behavioral",
    )
    assert result["score_breakdown"]["supporting_detail"] >= 3.2
    assert result["score"] >= 3.3


def test_irrelevant_keyword_stuffing_is_rejected():
    result = _eval(
        "Why does RAG reduce hallucinations?",
        "Kubernetes, Docker, Redis, Kafka, Postgres, React, FastAPI, microservices, CI/CD, AWS, GCP, Azure.",
    )
    assert result["score_breakdown"]["relevance"] <= 1.2
    assert result["score"] <= 1.5


def test_vague_generic_answer_scores_low():
    result = _eval(
        "How do you prevent overfitting in machine learning models?",
        "I always try my best to work hard, collaborate with the team, and deliver great results on time.",
    )
    assert result["score_breakdown"]["relevance"] <= 1.5
    assert result["score"] <= 2.2


def test_incomplete_unknown_answer_scores_zero():
    result = _eval("Explain gradient descent.", "I don't know the answer.")
    assert result["score"] == 0.0
    assert result["score_breakdown"]["substance"] == 0.0


def test_garbled_stt_transcript_triggers_quality_warning():
    garbled = (
        "I will create a diverse taste shoot with multiton h classes cases and Ambience queries "
        "and check diffraction rate using rubik's behind feature flags"
    )
    quality = assess_transcript_quality(
        garbled,
        "How would you evaluate a customer-support chatbot prompt template?",
    )
    assert quality["needs_review"] is True
    assert quality["warning"] == TRANSCRIPT_QUALITY_WARNING
    result = _eval("How would you evaluate a customer-support chatbot prompt template?", garbled)
    assert result["transcript_quality"]["needs_review"] is True


def test_technical_abbreviations_and_valid_paraphrasing_recognized():
    result = _eval(
        "How does Retrieval Augmented Generation improve Large Language Model accuracy?",
        "RAG connects an LLM to a vector database via embeddings so the model uses retrieved context.",
    )
    assert result["score_breakdown"]["relevance"] >= 2.5
    assert result["score_breakdown"]["supporting_detail"] >= 2.5

