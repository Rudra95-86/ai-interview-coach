def _register_and_login(client, email: str, password: str = "securepassword"):
    reg = client.post("/api/v1/auth/register", json={"email": email, "password": password})
    assert reg.status_code == 201
    login = client.post("/api/v1/auth/login", data={"username": email, "password": password})
    assert login.status_code == 200
    token = login.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_profile_update_and_validation(client):
    headers = _register_and_login(client, "profile@example.com")

    bad = client.patch("/api/v1/auth/profile", json={"full_name": "   "}, headers=headers)
    assert bad.status_code == 422

    unauth = client.patch("/api/v1/auth/profile", json={"full_name": "Alex Rivera"})
    assert unauth.status_code == 401

    ok = client.patch("/api/v1/auth/profile", json={"full_name": "  Alex Rivera  "}, headers=headers)
    assert ok.status_code == 200
    assert ok.json()["full_name"] == "Alex Rivera"

    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["full_name"] == "Alex Rivera"


def test_change_password_flow_and_validation(client):
    headers = _register_and_login(client, "pw@example.com", "oldpassword1")

    wrong = client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "wrongpassword", "new_password": "newpassword1"},
        headers=headers,
    )
    assert wrong.status_code == 400

    same = client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "oldpassword1", "new_password": "oldpassword1"},
        headers=headers,
    )
    assert same.status_code == 400

    short = client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "oldpassword1", "new_password": "123"},
        headers=headers,
    )
    assert short.status_code == 422

    ok = client.post(
        "/api/v1/auth/change-password",
        json={"current_password": "oldpassword1", "new_password": "newpassword1"},
        headers=headers,
    )
    assert ok.status_code == 200

    old_login = client.post("/api/v1/auth/login", data={"username": "pw@example.com", "password": "oldpassword1"})
    assert old_login.status_code == 400

    new_login = client.post("/api/v1/auth/login", data={"username": "pw@example.com", "password": "newpassword1"})
    assert new_login.status_code == 200


def test_preferences_merge_and_persistence(client):
    headers = _register_and_login(client, "prefs@example.com")

    first = client.patch(
        "/api/v1/auth/preferences",
        json={
            "preferred_role": "Backend Developer",
            "default_category": "Technical",
            "preferred_mode": "ai_interviewer",
            "reduce_motion": True,
            "font_size": "large",
            "notifications": {"email_notifications": True},
        },
        headers=headers,
    )
    assert first.status_code == 200
    prefs = first.json()["preferences"]
    assert prefs["preferred_role"] == "Backend Developer"
    assert prefs["reduce_motion"] is True
    assert prefs["notifications"]["email_notifications"] is True

    # Partial update preserves earlier keys and nested notifications
    second = client.patch(
        "/api/v1/auth/preferences",
        json={
            "speech_language": "en-GB",
            "notifications": {"in_app_product_updates": True},
        },
        headers=headers,
    )
    assert second.status_code == 200
    merged = second.json()["preferences"]
    assert merged["preferred_role"] == "Backend Developer"
    assert merged["speech_language"] == "en-GB"
    assert merged["notifications"]["email_notifications"] is True
    assert merged["notifications"]["in_app_product_updates"] is True


def test_export_data_and_history_isolation(client):
    h1 = _register_and_login(client, "user1@example.com")
    h2 = _register_and_login(client, "user2@example.com")

    s1 = client.post(
        "/api/v1/interviews/session",
        json={
            "target_role": "Software Engineer",
            "questions": ["Explain REST vs GraphQL."],
        },
        headers=h1,
    )
    assert s1.status_code == 200
    s2 = client.post(
        "/api/v1/interviews/session",
        json={
            "target_role": "Data Scientist",
            "questions": ["Explain bias-variance tradeoff."],
        },
        headers=h2,
    )
    assert s2.status_code == 200

    export = client.get("/api/v1/auth/export-data", headers=h1)
    assert export.status_code == 200
    payload = export.json()
    assert payload["account"]["email"] == "user1@example.com"
    assert "hashed_password" not in payload["account"]
    assert len(payload["interviews"]) == 1

    # Deleting user1 history leaves user2 intact
    cleared = client.delete("/api/v1/interviews/history/all", headers=h1)
    assert cleared.status_code == 200
    assert cleared.json()["deleted_interviews"] == 1

    u1_list = client.get("/api/v1/interviews/", headers=h1)
    u2_list = client.get("/api/v1/interviews/", headers=h2)
    assert len(u1_list.json()) == 0
    assert len(u2_list.json()) == 1


def test_delete_account_requires_valid_password(client):
    headers = _register_and_login(client, "delete@example.com", "secretpass1")

    bad = client.request("DELETE", "/api/v1/auth/account", json={"password": "wrong"}, headers=headers)
    assert bad.status_code == 400

    ok = client.request("DELETE", "/api/v1/auth/account", json={"password": "secretpass1"}, headers=headers)
    assert ok.status_code == 204

    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 401


def test_two_user_resource_id_isolation_and_recording_deletion(client):
    h_a = _register_and_login(client, "user_a@example.com")
    h_b = _register_and_login(client, "user_b@example.com")

    s_b = client.post(
        "/api/v1/interviews/session",
        json={"target_role": "Backend Developer", "questions": ["Explain ACID properties."]},
        headers=h_b,
    )
    assert s_b.status_code == 200
    inv_b_id = s_b.json()["session_id"]
    detail_b = client.get(f"/api/v1/interviews/{inv_b_id}", headers=h_b)
    assert detail_b.status_code == 200
    ans_b_id = detail_b.json()["answers"][0]["id"]

    # User A cannot read, export, delete interview, or delete recording owned by User B
    assert client.get(f"/api/v1/interviews/{inv_b_id}", headers=h_a).status_code == 404
    assert client.delete(f"/api/v1/interviews/{inv_b_id}", headers=h_a).status_code == 404
    assert (
        client.delete(
            f"/api/v1/interviews/{inv_b_id}/answers/{ans_b_id}/recording",
            headers=h_a,
        ).status_code
        == 404
    )

    export_a = client.get("/api/v1/auth/export-data", headers=h_a)
    assert export_a.status_code == 200
    assert export_a.json()["interviews"] == []

    # User B can delete their own answer recording without deleting the interview
    del_rec = client.delete(
        f"/api/v1/interviews/{inv_b_id}/answers/{ans_b_id}/recording",
        headers=h_b,
    )
    assert del_rec.status_code == 200
    assert del_rec.json()["deleted"] is True
    assert client.get(f"/api/v1/interviews/{inv_b_id}", headers=h_b).status_code == 200


def test_all_settings_and_data_endpoints_require_auth(client):
    assert client.patch("/api/v1/auth/profile", json={"full_name": "No Auth"}).status_code == 401
    assert (
        client.post(
            "/api/v1/auth/change-password",
            json={"current_password": "a", "new_password": "password123"},
        ).status_code
        == 401
    )
    assert client.patch("/api/v1/auth/preferences", json={"reduce_motion": True}).status_code == 401
    assert client.get("/api/v1/auth/export-data").status_code == 401
    assert client.request("DELETE", "/api/v1/auth/account", json={"password": "a"}).status_code == 401
    assert client.delete("/api/v1/interviews/history/all").status_code == 401
    assert client.delete("/api/v1/interviews/1/answers/1/recording").status_code == 401


