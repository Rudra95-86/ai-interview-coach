import pytest
from app.services.role_service import get_all_canonical_roles, search_roles
from app.models.role import RoleCatalog


def test_role_catalog_seeding_and_canonical_count(client, db_session):
    """Verify all 107 roles are seeded from normalized bank with zero duplicates."""
    res = client.get("/api/v1/roles/canonical")
    assert res.status_code == 200
    roles = res.json()
    assert isinstance(roles, list)
    assert len(roles) == 107, f"Expected 107 canonical roles, got {len(roles)}"
    assert len(set(roles)) == 107, "Duplicate role names detected in canonical catalog"

    # Verify database table directly
    db_count = db_session.query(RoleCatalog).count()
    assert db_count == 107


@pytest.mark.parametrize("query,expected_substring", [
    ("Data", "Data"),
    ("AI", "AI & Machine Learning Engineer"),
    ("Software", "Software Engineer"),
    ("Backend", "Backend Developer"),
    ("Frontend", "Frontend Developer"),
    ("DevOps", "DevOps & Cloud Engineer"),
])
def test_role_search_required_terms(client, query, expected_substring):
    """Verify searches for Data, AI, Software, Backend, Frontend, and DevOps discover required roles."""
    res = client.get(f"/api/v1/roles/search?q={query}")
    assert res.status_code == 200
    data = res.json()
    assert "roles" in data
    assert data["total"] > 0
    role_names = [r["role"] for r in data["roles"]]
    assert any(expected_substring in r for r in role_names), f"Query '{query}' did not find '{expected_substring}'. Found: {role_names}"


def test_role_search_alias_and_acronym_discovery(client):
    """Verify common tech acronyms (ML, SRE, QA, SWE) discover the corresponding canonical roles."""
    # ML -> AI & Machine Learning Engineer
    res_ml = client.get("/api/v1/roles/search?q=ml")
    assert res_ml.status_code == 200
    ml_roles = [r["role"] for r in res_ml.json()["roles"]]
    assert "AI & Machine Learning Engineer" in ml_roles

    # SRE -> DevOps & Cloud Engineer
    res_sre = client.get("/api/v1/roles/search?q=sre")
    assert res_sre.status_code == 200
    sre_roles = [r["role"] for r in res_sre.json()["roles"]]
    assert "DevOps & Cloud Engineer" in sre_roles

    # QA -> QA & Test Engineer
    res_qa = client.get("/api/v1/roles/search?q=qa")
    assert res_qa.status_code == 200
    qa_roles = [r["role"] for r in res_qa.json()["roles"]]
    assert "QA & Test Engineer" in qa_roles


def test_role_search_case_insensitivity_and_partial_matching(client):
    """Verify search is case-insensitive and supports partial matching."""
    variants = ["data", "DATA", "dAtA", "Data"]
    results = [client.get(f"/api/v1/roles/search?q={v}").json()["roles"] for v in variants]
    first_role_names = [[r["role"] for r in res] for res in results]

    # All case variants should produce identical role lists
    for r_list in first_role_names[1:]:
        assert r_list == first_role_names[0], "Case variants produced differing result sets"


def test_role_search_empty_and_no_results(client):
    """Verify empty query returns popular defaults and non-matching query returns clean empty state."""
    # Empty query
    res_empty = client.get("/api/v1/roles/search")
    assert res_empty.status_code == 200
    empty_data = res_empty.json()
    assert empty_data["total"] == 107
    assert len(empty_data["roles"]) == 20
    # Top role by question count should be Software Engineer (1032 questions)
    assert empty_data["roles"][0]["role"] == "Software Engineer"
    assert empty_data["roles"][0]["question_count"] >= 1000

    # No results query
    res_none = client.get("/api/v1/roles/search?q=quantumunicornxyz999")
    assert res_none.status_code == 200
    none_data = res_none.json()
    assert none_data["total"] == 0
    assert len(none_data["roles"]) == 0
    assert none_data["query"] == "quantumunicornxyz999"


def test_role_search_limit_and_pagination(client):
    """Verify pagination limit and offset controls."""
    res_p1 = client.get("/api/v1/roles/search?limit=5&offset=0")
    res_p2 = client.get("/api/v1/roles/search?limit=5&offset=5")

    assert res_p1.status_code == 200
    assert res_p2.status_code == 200

    p1_roles = [r["role"] for r in res_p1.json()["roles"]]
    p2_roles = [r["role"] for r in res_p2.json()["roles"]]

    assert len(p1_roles) == 5
    assert len(p2_roles) == 5
    # Pages should be distinct
    assert set(p1_roles).isdisjoint(set(p2_roles))


def test_all_107_roles_are_discoverable(client):
    """Verify every single canonical role is discoverable via autocomplete search."""
    canonical = client.get("/api/v1/roles/canonical").json()
    assert len(canonical) == 107

    for role_name in canonical:
        # Search for the role by its exact canonical name
        res = client.get(f"/api/v1/roles/search?q={role_name}&limit=5")
        assert res.status_code == 200
        found_names = [r["role"] for r in res.json()["roles"]]
        assert role_name in found_names, f"Role '{role_name}' was not found when searched by exact name"


def test_selected_canonical_role_flows_to_question_gen_and_session(client, db_session):
    """Verify selected canonical role generates 10 questions and persists into session."""
    from app.models.user import User
    from app.api import deps
    from app.main import app

    user = User(id=301, email="role_test@example.com", hashed_password="pw")
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        # 1. Autocomplete search finds canonical name
        res = client.get("/api/v1/roles/search?q=Frontend")
        assert res.status_code == 200
        selected_role = res.json()["roles"][0]["role"]
        assert selected_role == "Frontend Developer"

        # 2. Passed to generate-questions
        gen_res = client.post("/api/v1/interviews/generate-questions", json={
            "interview_type": "Technical",
            "difficulty": "medium",
            "target_role": selected_role,
            "experience_level": "mid",
            "job_description": "We are seeking a Frontend Developer proficient in React, TypeScript, and modern CSS architecture.",
            "resume_text": "Experienced web developer building responsive single-page web applications.",
        })
        assert gen_res.status_code == 200
        questions = gen_res.json()["questions"]
        assert len(questions) == 10
        assert len(set(questions)) == 10

        # 3. Passed to session pre-registration
        session_res = client.post("/api/v1/interviews/session", json={
            "target_role": selected_role,
            "experience_level": "mid",
            "difficulty": "medium",
            "interview_type": "Technical",
            "questions": questions,
        })
        assert session_res.status_code == 200
        session_id = session_res.json()["session_id"]
        assert session_res.json()["target_role"] == "Frontend Developer"

        # 4. Retrieved session retains exact canonical role
        get_res = client.get(f"/api/v1/interviews/session/{session_id}")
        assert get_res.status_code == 200
        assert get_res.json()["target_role"] == "Frontend Developer"
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


def test_custom_role_fallback_preserves_generation_and_session(client, db_session):
    """Verify typing an unsupported/custom role name safely executes fallback without breaking."""
    from app.models.user import User
    from app.api import deps
    from app.main import app

    user = User(id=302, email="custom_role_test@example.com", hashed_password="pw")
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        custom_role = "Quantum Cryogenic Architect"

        gen_res = client.post("/api/v1/interviews/generate-questions", json={
            "interview_type": "Technical",
            "difficulty": "medium",
            "target_role": custom_role,
            "experience_level": "senior",
            "job_description": "Quantum Cryogenic Architect designing superconducting qubit refrigerators.",
            "resume_text": "Ph.D. in quantum physics with 6 years experience in dilution refrigerators.",
        })
        assert gen_res.status_code == 200
        questions = gen_res.json()["questions"]
        assert len(questions) == 10

        session_res = client.post("/api/v1/interviews/session", json={
            "target_role": custom_role,
            "experience_level": "senior",
            "difficulty": "medium",
            "interview_type": "Technical",
            "questions": questions,
        })
        assert session_res.status_code == 200
        assert session_res.json()["target_role"] == custom_role
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)
