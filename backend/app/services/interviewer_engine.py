"""Conversational AI Interviewer follow-up generation with Gemini + deterministic fallback."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import app.services.gemini_client as gemini_client
from app.services.local_evaluator import usable_transcript

PERSONALITY_PROFILES: dict[str, dict[str, str]] = {
    "professional": {
        "name": "Morgan",
        "title": "Principal Interviewer",
        "tone": "formal, balanced, concise, and respectful",
        "transition": "Thank you for sharing that. Let's move on to the next question.",
    },
    "friendly": {
        "name": "Alex",
        "title": "Talent Partner & Coach",
        "tone": "warm, encouraging, supportive, and conversational",
        "transition": "Appreciate you walking me through that! Let's look at the next question.",
    },
    "challenging": {
        "name": "Jordan",
        "title": "Bar Raiser",
        "tone": "direct, analytical, probing for edge cases, trade-offs, and measurable impact",
        "transition": "Understood. Let's move forward to the next area.",
    },
    "technical": {
        "name": "Dr. Patel",
        "title": "Staff Systems Architect",
        "tone": "technically rigorous, focused on architecture, mechanisms, constraints, and practical depth",
        "transition": "Got it. Let's transition to the next technical prompt.",
    },
}

_DETAIL_MARKERS = re.compile(
    r"\b(\d+%|\d+\s*(?:ms|s|sec|seconds|minutes|hours|x|users|requests)|because|therefore|trade-off|tradeoff|latency|throughput|index|cache|queue|measured|reduced|improved|implemented|designed)\b",
    re.I,
)


def get_personality_profile(personality: str | None) -> dict[str, str]:
    key = (personality or "professional").strip().lower()
    return PERSONALITY_PROFILES.get(key, PERSONALITY_PROFILES["professional"])


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _is_duplicate_question(candidate_q: str, main_question: str, previous_follow_ups: list[dict[str, str]]) -> bool:
    norm = re.sub(r"\W+", " ", candidate_q.lower()).strip()
    if not norm or len(norm) < 12:
        return True
    if norm == re.sub(r"\W+", " ", main_question.lower()).strip():
        return True
    for prev in previous_follow_ups:
        prev_q = re.sub(r"\W+", " ", (prev.get("question") or "").lower()).strip()
        if prev_q and (norm == prev_q or norm in prev_q or prev_q in norm):
            return True
    return False


def _deterministic_followup(
    *,
    question: str,
    transcript: str,
    previous_follow_ups: list[dict[str, str]],
    follow_up_count: int,
    max_follow_ups: int,
    personality: str,
    interview_type: str,
    fallback_reason: str,
) -> dict[str, Any]:
    profile = get_personality_profile(personality)
    clean_transcript = usable_transcript(transcript)

    if not clean_transcript:
        return {
            "should_follow_up": False,
            "follow_up_question": None,
            "acknowledgment": "I didn't catch a spoken response for that question. Let's continue when you're ready.",
            "source": "fallback",
            "fallback_used": True,
            "reason": "No usable transcript provided.",
        }

    if follow_up_count >= max_follow_ups:
        return {
            "should_follow_up": False,
            "follow_up_question": None,
            "acknowledgment": profile["transition"],
            "source": "limit_reached",
            "fallback_used": False,
            "reason": "Maximum follow-up limit reached for this question.",
        }

    words = clean_transcript.split()
    has_detail = bool(_DETAIL_MARKERS.search(clean_transcript))

    # If the first answer is already thorough with concrete metrics/mechanisms, no follow-up needed
    if len(words) >= 55 and has_detail:
        return {
            "should_follow_up": False,
            "follow_up_question": None,
            "acknowledgment": profile["transition"],
            "source": "fallback",
            "fallback_used": True,
            "reason": f"Answer already includes concrete detail ({fallback_reason}).",
        }

    # If we already asked one follow-up and the follow-up answer adds detail, move on
    if follow_up_count >= 1 and len(words) >= 25:
        return {
            "should_follow_up": False,
            "follow_up_question": None,
            "acknowledgment": profile["transition"],
            "source": "fallback",
            "fallback_used": True,
            "reason": f"Sufficient follow-up context gathered ({fallback_reason}).",
        }

    is_behavioral = "behavior" in (interview_type or "").lower() or any(
        k in question.lower() for k in ("tell me about a time", "describe a situation", "disagreed", "mistake", "conflict")
    )

    if personality == "friendly":
        ack = "Thanks for sharing that."
    elif personality == "challenging":
        ack = "That's a starting point, though I'd like to dig deeper."
    elif personality == "technical":
        ack = "I see the high-level approach."
    else:
        ack = "Thank you for that overview."

    if follow_up_count == 0:
        if is_behavioral:
            candidate_q = "Can you walk me through the specific action you personally took and the measurable outcome?"
        elif personality == "technical" or "tech" in (interview_type or "").lower():
            candidate_q = "What key trade-offs or failure modes did you consider with that approach, and why was it the best fit?"
        else:
            candidate_q = "Could you share a concrete example or metric from your experience that illustrates that approach?"
    else:
        candidate_q = "If you had to revisit that decision under tighter constraints, what would you change or measure differently?"

    if _is_duplicate_question(candidate_q, question, previous_follow_ups):
        return {
            "should_follow_up": False,
            "follow_up_question": None,
            "acknowledgment": profile["transition"],
            "source": "fallback",
            "fallback_used": True,
            "reason": "Avoided duplicate follow-up.",
        }

    return {
        "should_follow_up": True,
        "follow_up_question": candidate_q,
        "acknowledgment": ack,
        "source": "fallback",
        "fallback_used": True,
        "reason": fallback_reason,
    }


async def generate_interviewer_followup(
    *,
    question: str,
    transcript: str,
    previous_follow_ups: list[dict[str, str]] | None = None,
    follow_up_count: int = 0,
    max_follow_ups: int = 2,
    target_role: str = "",
    interview_type: str = "Technical",
    experience_level: str = "Mid-level",
    personality: str = "professional",
) -> dict[str, Any]:
    prev_list = previous_follow_ups or []
    profile = get_personality_profile(personality)
    clean_transcript = usable_transcript(transcript)

    if follow_up_count >= max_follow_ups:
        return {
            "should_follow_up": False,
            "follow_up_question": None,
            "acknowledgment": profile["transition"],
            "source": "limit_reached",
            "fallback_used": False,
            "reason": "Maximum follow-up limit reached.",
        }

    if not clean_transcript:
        return {
            "should_follow_up": False,
            "follow_up_question": None,
            "acknowledgment": "No spoken response was captured for this prompt. Let's continue.",
            "source": "empty_transcript",
            "fallback_used": False,
            "reason": "Empty transcript.",
        }

    history_block = ""
    if prev_list:
        lines = []
        for idx, item in enumerate(prev_list, 1):
            lines.append(f"Follow-up {idx} Q: {item.get('question', '')}")
            lines.append(f"Follow-up {idx} A: {item.get('answer', '')}")
        history_block = "\nPrevious follow-up turns:\n" + "\n".join(lines)

    prompt = f"""You are {profile['name']}, a {profile['title']} conducting a {interview_type} interview for a {target_role or 'Software'} ({experience_level}) role.
Your communication style must be: {profile['tone']}.

Main Question: {question}
Candidate's Latest Response: {clean_transcript}
{history_block}

Current follow-ups asked on this main question: {follow_up_count} (maximum allowed: {max_follow_ups}).

Decide whether a concise, relevant follow-up question is genuinely needed:
- Set "should_follow_up" to false if the candidate's response already clearly answers the main question with concrete reasoning/examples, or if continuing would feel repetitive.
- Set "should_follow_up" to true ONLY if the answer is brief, vague, missing trade-offs/examples/outcomes, or raises a natural technical/behavioral probe.
- NEVER repeat the main question or any previous follow-up question.
- Keep "acknowledgment" to 1 short natural sentence matching your interviewer style.
- Keep "follow_up_question" to 1 concise, direct question (under 28 words), or null if should_follow_up is false.

Return ONLY valid JSON with keys:
{{"acknowledgment": string, "should_follow_up": boolean, "follow_up_question": string | null, "reason": string}}"""

    try:
        response = await asyncio.wait_for(
            gemini_client.generate_content_with_retries(
                model=gemini_client.get_gemini_model(),
                contents=prompt,
                max_attempts=1,
                cache_ttl_seconds=0,
            ),
            timeout=7.0,
        )
        raw = getattr(response, "text", None) or ""
        parsed = _extract_json_object(raw)
        if not parsed or "should_follow_up" not in parsed:
            return _deterministic_followup(
                question=question,
                transcript=clean_transcript,
                previous_follow_ups=prev_list,
                follow_up_count=follow_up_count,
                max_follow_ups=max_follow_ups,
                personality=personality,
                interview_type=interview_type,
                fallback_reason="Malformed AI response; used local follow-up logic.",
            )

        should_fu = bool(parsed.get("should_follow_up"))
        fu_q = parsed.get("follow_up_question")
        ack = str(parsed.get("acknowledgment") or "").strip() or profile["transition"]
        reason = str(parsed.get("reason") or "Contextual review").strip()

        if should_fu:
            if not isinstance(fu_q, str) or not fu_q.strip() or _is_duplicate_question(fu_q, question, prev_list):
                return _deterministic_followup(
                    question=question,
                    transcript=clean_transcript,
                    previous_follow_ups=prev_list,
                    follow_up_count=follow_up_count,
                    max_follow_ups=max_follow_ups,
                    personality=personality,
                    interview_type=interview_type,
                    fallback_reason="Invalid or duplicate AI follow-up; used local logic.",
                )
            return {
                "should_follow_up": True,
                "follow_up_question": fu_q.strip(),
                "acknowledgment": ack,
                "source": "ai",
                "fallback_used": False,
                "reason": reason,
            }

        return {
            "should_follow_up": False,
            "follow_up_question": None,
            "acknowledgment": ack,
            "source": "ai",
            "fallback_used": False,
            "reason": reason,
        }
    except Exception:
        return _deterministic_followup(
            question=question,
            transcript=clean_transcript,
            previous_follow_ups=prev_list,
            follow_up_count=follow_up_count,
            max_follow_ups=max_follow_ups,
            personality=personality,
            interview_type=interview_type,
            fallback_reason="AI follow-up service unavailable; used local deterministic follow-up.",
        )

