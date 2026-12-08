import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy import Column, Integer, String, case, func, or_
from sqlalchemy.orm import Session

from app.models.role import RoleCatalog


ROLE_ALIASES: dict[str, str] = {
    "AI & Machine Learning Engineer": "ai ml machine learning artificial intelligence deep learning llm nlp cv",
    "DevOps & Cloud Engineer": "devops cloud sre site reliability platform infrastructure aws azure gcp k8s kubernetes",
    "QA & Test Engineer": "qa quality assurance test automation tester sdet software testing selenium cypress",
    "Frontend Developer": "frontend front-end ui web developer react vue angular javascript typescript web",
    "Backend Developer": "backend back-end api microservices server python node java golang django fastapi",
    "Software Engineer": "swe software developer full stack fullstack engineer coding programmer dsa",
    "Data Scientist": "ds data science machine learning statistics analytics modeling python r",
    "Data Analyst": "analytics bi analyst business intelligence sql dashboard powerbi tableau",
    "Data Engineer": "etl data pipeline big data spark hadoop sql data warehouse lakehouse",
    "Product Manager": "pm product owner apm technical product manager product strategy roadmap",
    "Cybersecurity Engineer": "security infosec cyber information security network security appsec soc",
    "UX/UI Designer": "ui ux product designer user experience user interface figma interaction design",
    "Solutions Architect": "cloud architect enterprise architect system design solutions",
    "Database Administrator": "dba database admin sql postgres mysql oracle mongodb",
    "Technical Support Engineer": "tech support customer engineer helpdesk tier 2 tier 3",
}


def _find_question_bank_path() -> Path | None:
    candidates = [
        Path(__file__).resolve().parents[2] / "data" / "processed" / "role_interview_question_bank.jsonl",
        Path(__file__).resolve().parents[3] / "backend" / "data" / "processed" / "role_interview_question_bank.jsonl",
        Path(__file__).resolve().parents[3] / "data" / "processed" / "role_interview_question_bank.jsonl",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def ensure_roles_seeded(db: Session) -> int:
    """
    Seeds the role_catalog table from the normalized role question bank
    if not already populated. Returns the count of seeded roles.
    """
    RoleCatalog.__table__.create(bind=db.get_bind(), checkfirst=True)

    existing_count = db.query(func.count(RoleCatalog.id)).scalar() or 0
    if existing_count > 0:
        return existing_count

    bank_path = _find_question_bank_path()
    if not bank_path:
        return 0

    role_counts = Counter()
    role_cats = defaultdict(set)

    with bank_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                role = record.get("role")
                if role and isinstance(role, str):
                    role_counts[role] += 1
                    cat = record.get("category")
                    if cat:
                        role_cats[role].add(cat)
            except Exception:
                continue

    if not role_counts:
        return 0

    new_records = []
    for role_name, count in role_counts.items():
        norm_name = re.sub(r"[^a-z0-9]+", " ", role_name.casefold()).strip()
        cat_summary = ", ".join(sorted(role_cats.get(role_name, [])))
        aliases = ROLE_ALIASES.get(role_name, "")
        new_records.append(
            RoleCatalog(
                role_name=role_name,
                normalized_name=norm_name,
                question_count=count,
                category_summary=cat_summary,
                aliases=aliases,
            )
        )

    db.bulk_save_objects(new_records)
    db.commit()
    return len(new_records)


def search_roles(
    db: Session,
    query: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """
    Performs case-insensitive, ranked search across canonical roles in the database.
    Supports partial match, prefix prioritization, and alias discovery.
    """
    ensure_roles_seeded(db)

    limit = max(1, min(limit, 100))
    offset = max(0, offset)

    base_query = db.query(RoleCatalog)

    if query and query.strip():
        q_raw = query.strip()
        q_lower = q_raw.lower()
        q_norm = re.sub(r"[^a-z0-9]+", " ", q_lower).strip()

        pattern_raw = f"%{q_raw}%"
        pattern_norm = f"%{q_norm}%" if q_norm else pattern_raw

        base_query = base_query.filter(
            or_(
                RoleCatalog.role_name.ilike(pattern_raw),
                RoleCatalog.normalized_name.ilike(pattern_norm),
                RoleCatalog.aliases.ilike(pattern_raw),
                RoleCatalog.aliases.ilike(pattern_norm),
            )
        )

        exact_norm = case((RoleCatalog.normalized_name == q_norm, 0), else_=1)
        prefix_norm = case((RoleCatalog.normalized_name.startswith(q_norm), 0), else_=1)
        word_norm = case((RoleCatalog.normalized_name.contains(" " + q_norm), 0), else_=1)
        exact_alias = case((RoleCatalog.aliases.contains(q_lower), 0), else_=1)

        base_query = base_query.order_by(
            exact_norm,
            prefix_norm,
            word_norm,
            exact_alias,
            RoleCatalog.question_count.desc(),
            RoleCatalog.role_name.asc(),
        )
    else:
        base_query = base_query.order_by(
            RoleCatalog.question_count.desc(),
            RoleCatalog.role_name.asc(),
        )

    total = base_query.count()
    items = base_query.offset(offset).limit(limit).all()

    return {
        "roles": [
            {
                "id": item.id,
                "role": item.role_name,
                "question_count": item.question_count,
                "category_summary": item.category_summary,
            }
            for item in items
        ],
        "total": total,
        "limit": limit,
        "offset": offset,
        "query": query.strip() if query else "",
    }


def get_all_canonical_roles(db: Session) -> list[str]:
    """Returns a sorted list of all distinct canonical role names."""
    ensure_roles_seeded(db)
    results = db.query(RoleCatalog.role_name).order_by(RoleCatalog.role_name.asc()).all()
    return [r[0] for r in results]

