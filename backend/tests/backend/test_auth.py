def test_register_user(client):
    response = client.post(
        "/api/v1/auth/register",
        json={"email": "test@example.com", "password": "securepassword"}
    )
    assert response.status_code == 201
    assert response.json()["email"] == "test@example.com"
    assert "password" not in response.json()

def test_duplicate_registration(client):
    client.post("/api/v1/auth/register", json={"email": "test@example.com", "password": "pass"})
    response = client.post("/api/v1/auth/register", json={"email": "test@example.com", "password": "pass"})
    assert response.status_code == 400

def test_login_success(client):
    client.post("/api/v1/auth/register", json={"email": "test@example.com", "password": "securepassword"})
    response = client.post(
        "/api/v1/auth/login",
        data={"username": "test@example.com", "password": "securepassword"}
    )
    assert response.status_code == 200
    assert "access_token" in response.json()

def test_login_failure(client):
    response = client.post("/api/v1/auth/login", data={"username": "test@example.com", "password": "wrong"})
    assert response.status_code == 400

def test_access_protected_route(client):
    client.post("/api/v1/auth/register", json={"email": "test@example.com", "password": "securepassword"})
    login_res = client.post("/api/v1/auth/login", data={"username": "test@example.com", "password": "securepassword"})
    token = login_res.json()["access_token"]
    
    me_res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "test@example.com"

def test_unauthorized_access(client):
    response = client.get("/api/v1/auth/me")
    assert response.status_code == 401