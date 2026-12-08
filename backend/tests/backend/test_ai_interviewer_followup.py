import pytest
from app.services.interviewer_engine import (
    generate_interviewer_followup,
    get_personality_profile,
)
import app.services.gemini_client as gemini_client


@pytest.mark.anyio
async def test_followup_respects_max_limit():
    res = await generate_interviewer_followup(
        question="How do you handle missing values?",
        transcript="I check the distribution and use median imputation.",
        follow_up_count=2,
        max_follow_ups=2,
        personality="professional",
    )
    assert res["should_follow_up"] is False
    assert res["follow_up_question"] is None
    assert res["source"] == "limit_reached"


@pytest.mark.anyio
async def test_followup_handles_empty_transcript():
    res = await generate_interviewer_followup(
        question="Describe a caching bottleneck.",
        transcript="   ",
        follow_up_count=0,
        max_follow_ups=2,
    )
    assert res["should_follow_up"] is False
    assert res["source"] == "empty_transcript"


@pytest.mark.anyio
async def test_followup_deterministic_fallback_on_gemini_error(monkeypatch):
    async def fail_gemini(*args, **kwargs):
        raise RuntimeError("429 Quota exceeded")

    monkeypatch.setattr(gemini_client, "generate_content_with_retries", fail_gemini)

    res = await generate_interviewer_followup(
        question="How would you handle missing values in a machine learning dataset?",
        transcript="I would use mean or median imputation.",
        follow_up_count=0,
        max_follow_ups=2,
        personality="technical",
        interview_type="Technical",
    )
    assert res["fallback_used"] is True
    assert res["source"] == "fallback"
    assert res["should_follow_up"] is True
    assert isinstance(res["follow_up_question"], str) and len(res["follow_up_question"]) > 10


@pytest.mark.anyio
async def test_followup_skips_when_answer_already_detailed(monkeypatch):
    async def fail_gemini(*args, **kwargs):
        raise RuntimeError("503 Unavailable")

    monkeypatch.setattr(gemini_client, "generate_content_with_retries", fail_gemini)

    detailed = (
        "In our payment service, p99 latency spiked to 1.8 seconds because of a Redis cache stampede. "
        "I implemented request coalescing with singleflight and probabilistic early expiration because "
        "multiple concurrent workers were hitting PostgreSQL simultaneously. That trade-off slightly "
        "increased memory usage by 5% but reduced p99 latency to 140 ms and cut database CPU usage by 62%."
    )
    res = await generate_interviewer_followup(
        question="Describe a caching bottleneck you resolved.",
        transcript=detailed,
        follow_up_count=0,
        max_follow_ups=2,
        personality="professional",
    )
    assert res["should_follow_up"] is False
    assert res["follow_up_question"] is None


def test_personality_profiles_exist():
    for key in ("professional", "friendly", "challenging", "technical"):
        prof = get_personality_profile(key)
        assert prof["name"]
        assert prof["tone"]
        assert prof["transition"]

