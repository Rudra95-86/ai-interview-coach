import json
import re
from collections import defaultdict
from pathlib import Path


_STOP_WORDS = {
    "about", "after", "also", "and", "are", "been", "being", "build", "built",
    "candidate", "client", "company", "data", "develop", "development", "experience",
    "for", "from", "have", "into", "including", "job", "knowledge", "looking",
    "must", "our", "position", "required", "responsibilities", "role", "should",
    "skill", "skills", "team", "their", "this", "through", "using", "with", "work",
    "years", "you", "your",
}

_QUESTION_BANK_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "processed"
    / "role_question_bank.jsonl"
)

_NORMALIZED_BANK_CACHE: list[dict] | None = None


def _get_normalized_question_bank() -> list[dict]:
    global _NORMALIZED_BANK_CACHE
    if _NORMALIZED_BANK_CACHE is not None:
        return _NORMALIZED_BANK_CACHE

    bank: list[dict] = []
    candidates = [
        Path(__file__).resolve().parents[2] / "data" / "processed" / "role_interview_question_bank.jsonl",
        Path(__file__).resolve().parents[3] / "backend" / "data" / "processed" / "role_interview_question_bank.jsonl",
        Path(__file__).resolve().parents[3] / "data" / "processed" / "role_interview_question_bank.jsonl",
    ]
    for p in candidates:
        if p.exists():
            try:
                with p.open(encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            bank.append(json.loads(line))
                if bank:
                    break
            except Exception:
                continue

    _NORMALIZED_BANK_CACHE = bank
    return _NORMALIZED_BANK_CACHE


def infer_target_role(job_description: str) -> str | None:
    if not job_description or not isinstance(job_description, str):
        return None
    jd = job_description.lower()
    if re.search(
        r"\b(?:(?:ai\s*(?:&|and)\s*machine learning)|(?:ai\s*/\s*ml)|machine learning|ml|artificial intelligence)\s+engineer\b",
        jd,
    ):
        return "AI & Machine Learning Engineer"
    if re.search(r"\bdata scientist\b", jd):
        return "Data Scientist"
    if re.search(r"\b(?:data analyst|business intelligence analyst|bi analyst)\b", jd):
        return "Data Analyst"
    if re.search(r"\b(?:devops|cloud engineer|site reliability engineer|sre)\b", jd):
        return "DevOps & Cloud Engineer"
    if re.search(r"\b(?:frontend|front-end|ui developer|web developer)\b", jd):
        return "Frontend Developer"
    if re.search(r"\b(?:backend|back-end|python developer|java developer)\b", jd):
        return "Backend Developer"
    if re.search(r"\b(?:product manager|product owner)\b", jd):
        return "Product Manager"
    if re.search(r"\b(?:qa engineer|quality assurance|test automation)\b", jd):
        return "QA & Test Engineer"
    if re.search(r"\b(?:cybersecurity|security engineer|infosec)\b", jd):
        return "Cybersecurity Engineer"
    if re.search(r"\b(?:software engineer|software developer|full stack|full-stack)\b", jd):
        return "Software Engineer"
    return None


def format_interview_prompt(text: str) -> str:
    """Ensures interview prompts retain natural punctuation: '.' for instructions/tasks, '?' for questions."""
    q_str = str(text).strip()
    if not q_str:
        return ""

    lower = q_str.lower()
    # Interrogatives
    is_interrogative = any(lower.startswith(q_prefix) for q_prefix in [
        "what", "how", "why", "when", "where", "which", "who", "whom", "whose",
        "can you", "could you", "would you", "do you", "did you", "have you", "is it", "are there", "explain why", "explain how"
    ]) or lower.endswith("?")

    # Imperative tasks / coding instructions
    is_task = any(lower.startswith(prefix) for prefix in [
        "implement", "design", "write", "reverse", "find", "check", "given", "solve",
        "count", "merge", "remove", "construct", "clone", "create", "print", "sort",
        "calculate", "convert", "build"
    ]) and not is_interrogative

    if is_task:
        if q_str.endswith("?"):
            q_str = q_str[:-1] + "."
        elif not q_str.endswith("."):
            q_str += "."
    else:
        if q_str.endswith("."):
            q_str = q_str[:-1] + "?"
        elif not q_str.endswith("?"):
            q_str += "?"

    return q_str


def select_role_question_bank(
    target_role: str,
    interview_type: str = "Mixed",
    difficulty: str = "medium",
    experience_level: str = "mid",
) -> list[str]:
    normalized_role = re.sub(r"[^a-z0-9]+", " ", target_role.casefold()).strip()

    difficulty_key = difficulty.casefold()
    if "easy" in difficulty_key or "beginner" in difficulty_key:
        selected_difficulty = "easy"
    elif "hard" in difficulty_key or "advanced" in difficulty_key:
        selected_difficulty = "hard"
    else:
        selected_difficulty = "medium"

    norm_exp = "entry" if any(k in experience_level.lower() for k in ["entry", "fresher", "junior", "0", "1", "2"]) else "senior" if any(k in experience_level.lower() for k in ["senior", "lead", "advanced", "5", "6", "7"]) else "mid"

    question_type = interview_type.casefold()
    include_technical = "behavior" not in question_type
    include_behavioral = "technical" not in question_type

    # 1. Backward-compatible fast path for AI & Machine Learning Engineer (mid-level benchmark)
    is_ai_ml = any(
        phrase in normalized_role
        for phrase in (
            "ai machine learning engineer",
            "ai ml engineer",
            "machine learning engineer",
            "ml engineer",
            "ai engineer",
            "artificial intelligence engineer",
        )
    )

    if is_ai_ml and norm_exp == "mid" and selected_difficulty == "medium" and _QUESTION_BANK_PATH.exists():
        matching_questions: dict[str, list[str]] = {"Technical": [], "Behavioral": []}
        try:
            with _QUESTION_BANK_PATH.open(encoding="utf-8") as question_file:
                for line in question_file:
                    record = json.loads(line)
                    if (
                        record.get("target_role") == "AI & Machine Learning Engineer"
                        and record.get("difficulty") == selected_difficulty
                        and record.get("category") in matching_questions
                        and isinstance(record.get("question_text"), str)
                    ):
                        matching_questions[record["category"]].append(record["question_text"])

            if include_technical and include_behavioral:
                questions = [
                    question
                    for pair in zip(
                        matching_questions["Technical"][:5],
                        matching_questions["Behavioral"][:5],
                    )
                    for question in pair
                ]
            elif include_technical:
                questions = matching_questions["Technical"]
            elif include_behavioral:
                questions = matching_questions["Behavioral"]
            else:
                questions = []

            if len(questions) >= 10:
                formatted_qs = [format_interview_prompt(q) for q in questions[:10]]
                return formatted_qs
        except Exception:
            pass

    # 2. General role-based pipeline selection from normalized dataset bank
    bank = _get_normalized_question_bank()
    if not bank:
        return []

    if "behavior" in question_type:
        quotas = {"Behavioral": 7, "Scenario-based": 2, "Technical": 1}
    elif "technical" in question_type:
        quotas = {"Technical": 7, "Scenario-based": 2, "Behavioral": 1}
    else:
        quotas = {"Technical": 5, "Behavioral": 3, "Scenario-based": 2}

    by_category: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    role_tokens = set(normalized_role.split())

    for item in bank:
        item_role = item.get("role", "").lower()
        item_role_norm = re.sub(r"[^a-z0-9]+", " ", item_role).strip()
        item_tokens = set(item_role_norm.split())

        score = 0
        if normalized_role == item_role_norm:
            score += 120
        elif normalized_role in item_role_norm or item_role_norm in normalized_role:
            score += 100
        elif role_tokens & item_tokens:
            score += 60
        elif "general" in item_role_norm:
            score += 25
        else:
            continue

        # DEF-01: Strong experience-level weighting
        if item.get("experience_level") == norm_exp:
            score += 60
        elif (norm_exp == "senior" and item.get("experience_level") == "mid") or (norm_exp == "entry" and item.get("experience_level") == "mid"):
            score += 20

        if item.get("difficulty") == selected_difficulty:
            score += 25

        cat = item.get("category", "Technical")
        if cat not in quotas:
            cat = "Technical"
        by_category[cat].append((score, item))

    for cat in by_category:
        by_category[cat].sort(key=lambda x: x[0], reverse=True)

    selected: list[str] = []
    seen_texts: set[str] = set()

    # Pass 1: Target category quotas
    for cat, quota in quotas.items():
        count = 0
        for score, item in by_category[cat]:
            q_text = format_interview_prompt(item.get("question", ""))
            if not q_text:
                continue
            canon = re.sub(r"[^a-z0-9]+", " ", q_text.lower()).strip()
            if canon not in seen_texts:
                seen_texts.add(canon)
                selected.append(q_text)
                count += 1
                if count >= quota:
                    break

    # Pass 2: Backfill if any quota fell short
    if len(selected) < 10:
        for cat in ["Technical", "Behavioral", "Scenario-based"]:
            for score, item in by_category[cat]:
                q_text = format_interview_prompt(item.get("question", ""))
                if not q_text:
                    continue
                canon = re.sub(r"[^a-z0-9]+", " ", q_text.lower()).strip()
                if canon not in seen_texts:
                    seen_texts.add(canon)
                    selected.append(q_text)
                    if len(selected) == 10:
                        break
            if len(selected) == 10:
                break

    # Pass 3: If still under 10 (e.g. extremely niche role), pull from General bank
    if len(selected) < 10:
        for item in bank:
            if "general" in item.get("role", "").lower():
                q_text = format_interview_prompt(item.get("question", ""))
                if not q_text:
                    continue
                canon = re.sub(r"[^a-z0-9]+", " ", q_text.lower()).strip()
                if canon not in seen_texts:
                    seen_texts.add(canon)
                    selected.append(q_text)
                    if len(selected) == 10:
                        break

    return selected[:10]


def _sentences(text: str) -> list[str]:
    return [
        re.sub(r"\s+", " ", part).strip(" -\t")
        for part in re.split(r"[\r\n.!?;]+", text)
        if len(part.strip()) >= 12
    ]


def _context_phrase(text: str, default: str) -> str:
    parts = _sentences(text)
    if not parts:
        return default
    phrase = max(parts, key=lambda part: (len(part.split()), len(part)))[:120]
    phrase = re.sub(
        r"^(?:(?:built|created|developed|implemented|designed|led|worked on)\s+)+",
        "",
        phrase,
        flags=re.IGNORECASE,
    )
    return re.sub(
        r"^(?:required|responsibilities|qualifications|skills|experience)\s*:\s*",
        "",
        phrase,
        flags=re.IGNORECASE,
    )


def generate_contextual_fallback_questions(
    interview_type: str,
    difficulty: str,
    job_description: str,
    resume_text: str,
) -> list[str]:
    job_context = infer_target_role(job_description) or "the target role"
    resume_context = _context_phrase(resume_text, "your most relevant project")
    if len(resume_context.split()) > 8:
        resume_context = "your most relevant project"
    resume_terms = {
        term.lower()
        for term in re.findall(r"\b[A-Za-z][A-Za-z0-9+#.-]{2,}\b", resume_text)
        if term.lower() not in _STOP_WORDS and len(term) <= 24
    }
    job_terms = {
        term.lower()
        for term in re.findall(r"\b[A-Za-z][A-Za-z0-9+#.-]{2,}\b", job_description)
        if term.lower() not in _STOP_WORDS and len(term) <= 24
    }
    shared_terms = sorted(resume_terms & job_terms)
    role_skill = shared_terms[0] if shared_terms else "the key requirements"
    difficulty_key = difficulty.lower()
    interview_key = interview_type.lower()

    if "hard" in difficulty_key or "advanced" in difficulty_key:
        technical_questions = [
            f"For {job_context}, design a production-scale approach based on {resume_context}; explain the trade-offs and failure modes.",
            f"How would you extend your work on {resume_context} to meet the reliability and scale expected by {job_context}?",
            f"Compare two viable approaches to {role_skill} in {resume_context} for this role and defend your choice using measurable constraints from {job_context}.",
            f"Describe a difficult defect or performance issue related to {resume_context}; how would you isolate its root cause under pressure?",
            f"What would you change in {resume_context} if the workload increased tenfold, and how would you validate the redesign?",
            f"How would you secure and monitor a system based on {resume_context} to meet {job_context}, and what risks would you prioritize?",
            f"Which assumptions in your experience with {resume_context} might fail in this role, and how would you test them?",
            f"How would you migrate a system aligned with {job_context} without downtime, and what rollback plan would you use?",
            f"Tell me how you would resolve a disagreement over changes to {resume_context} needed for {job_context}, using evidence and trade-offs.",
            f"What technical decision from {resume_context} would you revisit, and how would you quantify the cost of that decision?",
        ]
        behavioral_questions = [
            f"Describe a high-stakes challenge in {resume_context}; what did you own, what trade-offs did you make, and what was the measurable result?",
            f"Tell me about a time you had to deliver work like {job_context} with conflicting constraints. How did you prioritize?",
            f"Describe a technically difficult disagreement on work related to {resume_context}. How did you influence the outcome?",
            f"When did a project similar to {resume_context} fail to meet expectations, and how did you take responsibility?",
            f"Give an example of how you changed a team's approach after finding a serious risk in work like {job_context}.",
            f"Describe a time you had to make a high-impact decision with incomplete evidence relevant to {job_context}.",
            f"How have you raised the technical bar for others while delivering work such as {resume_context}?",
            f"Tell me about a time you had to persuade senior stakeholders to change direction on a project like {job_context}.",
            f"Describe a setback in {resume_context}; what did you learn and what did you change afterward?",
            f"What is the most consequential result you have delivered in {resume_context}, and how would you improve it now?",
        ]
    elif "easy" in difficulty_key or "beginner" in difficulty_key:
        technical_questions = [
            f"Walk me through your experience with {resume_context} and how it relates to {job_context}.",
            f"What did you personally build or contribute in {resume_context}?",
            f"Which tools or skills from {resume_context} would help you with {job_context}?",
            f"How did you check that your work in {resume_context} was working correctly?",
            f"What was one challenge in {resume_context}, and how did you solve it?",
            f"Explain {role_skill} in your own words and describe where you used it.",
            f"What would you like to learn first to take on work described by {job_context}?",
            f"How did you organize the steps you took in {resume_context}?",
            f"What is one result from {resume_context} that you are proud of?",
            f"How would you explain {resume_context} to a teammate new to the project?",
        ]
        behavioral_questions = [
            f"Tell me about your role in {resume_context} and what you learned.",
            f"How did you work with others while completing {resume_context}?",
            f"Describe a small problem you encountered during {resume_context} and how you handled it.",
            f"What part of {resume_context} are you most proud of, and why?",
            f"How did you organize your work when contributing to {resume_context}?",
            f"Tell me about feedback you received while doing work like {resume_context}.",
            f"How do you stay focused when adapting {resume_context} to a requirement such as {job_context}?",
            f"Describe a time you helped a teammate on a project like {resume_context}.",
            f"What new skill did you learn during {resume_context}?",
            f"What interests you about applying your experience in {resume_context} to {job_context}?",
        ]
    else:
        technical_questions = [
            f"Explain the design of {resume_context} and how it maps to {job_context}.",
            f"Which technical decisions did you make in {resume_context} to address {job_context}, and what alternatives did you consider?",
            f"How would you apply your experience in {resume_context} to solve the specific requirement {job_context}?",
            f"What testing strategy did you use for {resume_context}, and what would you improve?",
            f"Which part of {resume_context} had the greatest technical risk, and how did you manage it?",
            f"How would you measure the success of adapting {resume_context} to meet {job_context}?",
            f"Where did you use {role_skill} in your experience, and what constraints did you encounter?",
            f"How would you improve the maintainability or performance of {resume_context} to better meet {job_context}?",
            f"Describe a technical trade-off in {resume_context} and explain its impact on a requirement from {job_context}.",
            f"What would you prioritize during your first month applying {resume_context} to work on {job_context}?",
        ]
        behavioral_questions = [
            f"Tell me about a challenge you faced while working on {resume_context} and how you resolved it.",
            f"How did you collaborate with others to deliver {resume_context}?",
            f"Describe a decision you made on {resume_context} and how you evaluated its outcome.",
            f"Tell me about a time priorities changed while doing work like {job_context}.",
            f"What feedback helped you improve your contribution to {resume_context}?",
            f"Describe how you handled an obstacle that threatened delivery of {resume_context}.",
            f"How have you explained technical work like {resume_context} to a non-technical stakeholder?",
            f"Tell me about a time you took initiative on a requirement similar to {job_context}.",
            f"Which accomplishment in {resume_context} best demonstrates your fit for {job_context}?",
            f"What did you learn from {resume_context} that you would bring to this role?",
        ]

    if "behavior" in interview_key:
        questions = behavioral_questions
    elif "technical" in interview_key:
        questions = technical_questions
    else:
        questions = [
            question
            for pair in zip(technical_questions, behavioral_questions)
            for question in pair
        ]

    return questions[:10]


def generate_interview_questions(resume_data: dict, job_data: dict) -> list[str]:
    """
    Foundational question generator.
    Will be replaced by a local LLM endpoint in the advanced NLP phase.
    """
    resume_skills = set(resume_data.get("skills", []))
    job_skills = set(job_data.get("requirements", []))
    
    overlap = resume_skills.intersection(job_skills)
    missing = job_skills.difference(resume_skills)
    
    questions = [
        "Can you walk me through your background and how it aligns with this role?"
    ]
    
    if overlap:
        skill = list(overlap)[0]
        questions.append(f"I see you have experience with {skill.upper()}. Can you describe a complex project where you utilized it?")
        
    if missing:
        skill = list(missing)[0]
        questions.append(f"This role requires {skill.upper()}, which isn't explicitly on your resume. How would you approach learning or adapting to this technology?")
        
    questions.append("Can you tell me about a time you had to overcome a technical challenge under a tight deadline?")
    
    return questions