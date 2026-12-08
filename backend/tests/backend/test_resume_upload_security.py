import asyncio
import io
import zipfile
from types import SimpleNamespace

import pytest
from docx import Document
from fastapi import HTTPException

from app.api.deps import get_current_user
from app.core.config import settings
from app.core.security_guards import read_upload_bounded, secure_filename
from app.main import app
from app.models.document import Resume
from app.models.user import User


def _build_valid_pdf_bytes(text: str = "Python FastAPI Developer") -> bytes:
    # Minimal valid single-page PDF readable by pypdf
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return buf.getvalue()


def _build_valid_docx_bytes(text: str = "Python React Engineer") -> bytes:
    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_user(db_session, email: str) -> User:
    user = User(email=email, hashed_password="hashed_pw_for_test", is_active=True)
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user


def _auth_as(user: User):
    app.dependency_overrides[get_current_user] = lambda: user


def test_valid_pdf_upload(client, db_session):
    user = _make_user(db_session, "pdf_user@example.com")
    _auth_as(user)

    pdf_bytes = _build_valid_pdf_bytes("Senior Python FastAPI Engineer")
    res = client.post(
        "/api/v1/resume/upload",
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["message"] == "Resume processed successfully."
    assert "python" in data["parsed_data"]["skills"]

    row = db_session.query(Resume).filter(Resume.id == data["id"]).one()
    assert row.user_id == user.id
    assert row.file_path.startswith(f"uploads/resumes/{user.id}/")
    assert row.file_path.endswith("_resume.pdf")


def test_valid_docx_upload(client, db_session):
    user = _make_user(db_session, "docx_user@example.com")
    _auth_as(user)

    docx_bytes = _build_valid_docx_bytes("Backend Docker SQL Developer")
    res = client.post(
        "/api/v1/resume/upload",
        files={
            "file": (
                "cv.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert "docker" in data["parsed_data"]["skills"]


def test_missing_and_empty_filename_rejected(client, db_session):
    user = _make_user(db_session, "nofilename@example.com")
    _auth_as(user)

    res_empty = client.post(
        "/api/v1/resume/upload",
        files={"file": ("", b"%PDF-1.4\n", "application/pdf")},
    )
    assert res_empty.status_code in (400, 422)

    res_ws = client.post(
        "/api/v1/resume/upload",
        files={"file": ("   ", b"%PDF-1.4\n", "application/pdf")},
    )
    assert res_ws.status_code == 400
    assert db_session.query(Resume).count() == 0


def test_uppercase_extensions_supported(client, db_session):
    user = _make_user(db_session, "upper@example.com")
    _auth_as(user)

    r1 = client.post(
        "/api/v1/resume/upload",
        files={"file": ("MY_CV.PDF", _build_valid_pdf_bytes(), "application/pdf")},
    )
    assert r1.status_code == 200

    r2 = client.post(
        "/api/v1/resume/upload",
        files={"file": ("MY_CV.DOCX", _build_valid_docx_bytes(), "application/octet-stream")},
    )
    assert r2.status_code == 200


def test_unsupported_extensions_return_415(client, db_session):
    user = _make_user(db_session, "badext@example.com")
    _auth_as(user)

    for fname in ("payload.exe", "notes.txt", "script.sh", "video.mp4"):
        res = client.post(
            "/api/v1/resume/upload",
            files={"file": (fname, b"arbitrary", "application/octet-stream")},
        )
        assert res.status_code == 415
    assert db_session.query(Resume).count() == 0


def test_path_traversal_filename_sanitized(client, db_session):
    user = _make_user(db_session, "trav@example.com")
    _auth_as(user)

    for bad_name in ("../../etc/passwd.pdf", "..\\..\\Windows\\System32\\evil.pdf"):
        res = client.post(
            "/api/v1/resume/upload",
            files={"file": (bad_name, _build_valid_pdf_bytes(), "application/pdf")},
        )
        assert res.status_code == 200
        row = db_session.query(Resume).filter(Resume.id == res.json()["id"]).one()
        assert row.file_path.startswith(f"uploads/resumes/{user.id}/")
        assert ".." not in row.file_path
        assert "\\" not in row.file_path

    assert secure_filename("../../etc/passwd.pdf") == "passwd.pdf"


def test_invalid_pdf_signature_rejected_and_no_db_row(client, db_session):
    user = _make_user(db_session, "badpdf@example.com")
    _auth_as(user)

    res = client.post(
        "/api/v1/resume/upload",
        files={"file": ("fake.pdf", b"NOT_A_PDF_HEADER_CONTENT", "application/pdf")},
    )
    assert res.status_code == 400
    assert db_session.query(Resume).count() == 0


def test_invalid_docx_signature_and_missing_structure_rejected(client, db_session):
    user = _make_user(db_session, "baddocx@example.com")
    _auth_as(user)

    # Non-ZIP bytes
    r1 = client.post(
        "/api/v1/resume/upload",
        files={"file": ("fake.docx", b"plain text pretending to be docx", "application/octet-stream")},
    )
    assert r1.status_code == 400

    # Valid ZIP but missing [Content_Types].xml / word/document.xml
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("hello.txt", "not a docx")
    r2 = client.post(
        "/api/v1/resume/upload",
        files={"file": ("not_really.docx", zip_buf.getvalue(), "application/zip")},
    )
    assert r2.status_code == 400
    assert db_session.query(Resume).count() == 0


def test_upload_exceeding_max_size_returns_413(client, db_session, monkeypatch):
    user = _make_user(db_session, "big@example.com")
    _auth_as(user)

    pdf_bytes = _build_valid_pdf_bytes("Python Developer")
    monkeypatch.setattr(settings, "MAX_RESUME_UPLOAD_BYTES", len(pdf_bytes) - 1)

    res = client.post(
        "/api/v1/resume/upload",
        files={"file": ("big.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 413
    assert db_session.query(Resume).count() == 0


def test_upload_exactly_at_configured_limit_succeeds(client, db_session, monkeypatch):
    user = _make_user(db_session, "exact@example.com")
    _auth_as(user)

    pdf_bytes = _build_valid_pdf_bytes("Python Exact Limit")
    monkeypatch.setattr(settings, "MAX_RESUME_UPLOAD_BYTES", len(pdf_bytes))

    res = client.post(
        "/api/v1/resume/upload",
        files={"file": ("exact.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 200


def test_chunked_reading_stops_immediately_after_limit():
    class SpyUploadFile:
        def __init__(self, total_bytes: int):
            self.remaining = total_bytes
            self.read_calls = 0
            self.bytes_delivered = 0

        async def read(self, size: int = -1) -> bytes:
            self.read_calls += 1
            if self.remaining <= 0:
                return b""
            n = min(size if size > 0 else self.remaining, self.remaining)
            self.remaining -= n
            self.bytes_delivered += n
            return b"A" * n

    # 500 KB stream, 10 KB limit, 4 KB chunks -> must abort on 3rd chunk (~12 KB) without reading all 500 KB
    spy = SpyUploadFile(total_bytes=500 * 1024)
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(read_upload_bounded(spy, max_size_bytes=10 * 1024, chunk_size=4 * 1024))
    assert exc_info.value.status_code == 413
    assert spy.bytes_delivered < 20 * 1024
    assert spy.remaining > 450 * 1024


def test_authenticated_user_isolation(client, db_session):
    # Unauthenticated upload must fail with 401
    unauth = client.post(
        "/api/v1/resume/upload",
        files={"file": ("resume.pdf", _build_valid_pdf_bytes(), "application/pdf")},
    )
    assert unauth.status_code == 401

    user_a = _make_user(db_session, "user_a@example.com")
    user_b = _make_user(db_session, "user_b@example.com")

    _auth_as(user_a)
    ra = client.post(
        "/api/v1/resume/upload",
        files={"file": ("shared.pdf", _build_valid_pdf_bytes("User A"), "application/pdf")},
    )
    assert ra.status_code == 200

    _auth_as(user_b)
    rb = client.post(
        "/api/v1/resume/upload",
        files={"file": ("shared.pdf", _build_valid_pdf_bytes("User B"), "application/pdf")},
    )
    assert rb.status_code == 200

    row_a = db_session.query(Resume).filter(Resume.id == ra.json()["id"]).one()
    row_b = db_session.query(Resume).filter(Resume.id == rb.json()["id"]).one()
    assert row_a.user_id == user_a.id
    assert row_b.user_id == user_b.id
    assert row_a.file_path.startswith(f"uploads/resumes/{user_a.id}/")
    assert row_b.file_path.startswith(f"uploads/resumes/{user_b.id}/")
    assert row_a.file_path != row_b.file_path

