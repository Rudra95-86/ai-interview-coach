import io
import os
import re
import zipfile
from typing import Optional, Set

from fastapi import HTTPException, UploadFile

# Hardcoded limits to prevent denial-of-service (DoS) via massive files
MAX_FILE_SIZE_MB = 50
ALLOWED_EXTENSIONS: Set[str] = {".pdf", ".docx", ".mp4", ".webm", ".wav"}
RESUME_ALLOWED_EXTENSIONS: Set[str] = {".pdf", ".docx"}
DEFAULT_UPLOAD_CHUNK_SIZE = 64 * 1024


def secure_filename(filename: str) -> str:
    """
    Prevents Path Traversal attacks by stripping out directory paths
    (including POSIX and Windows separators) and removing dangerous characters.
    """
    raw = (filename or "").strip().replace("\\", "/")
    base = os.path.basename(raw)
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "_", base).lstrip(".")
    if not cleaned or cleaned in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename provided.")
    return cleaned


def validate_uploaded_file(
    file: UploadFile,
    *,
    allowed_extensions: Optional[Set[str]] = None,
    max_size_bytes: Optional[int] = None,
) -> str:
    """
    Validates filename presence, normalized lowercase extension, and declared size.
    Returns the normalized lowercase extension (e.g. '.pdf').
    """
    filename = (file.filename or "").strip()
    if not filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    ext = os.path.splitext(filename)[1].lower()
    allowed = allowed_extensions if allowed_extensions is not None else ALLOWED_EXTENSIONS
    if ext not in allowed:
        allowed_list = ", ".join(sorted(allowed))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {ext or 'none'}. Allowed types: {allowed_list}",
        )

    limit = max_size_bytes if max_size_bytes is not None else (MAX_FILE_SIZE_MB * 1024 * 1024)
    if file.size is not None and file.size > limit:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum allowed size is {limit} bytes.",
        )

    return ext


async def read_upload_bounded(
    file: UploadFile,
    max_size_bytes: int,
    chunk_size: int = DEFAULT_UPLOAD_CHUNK_SIZE,
) -> bytes:
    """
    Reads an UploadFile in bounded chunks and aborts immediately with HTTP 413
    if the payload exceeds max_size_bytes.
    """
    chunks = bytearray()
    total_read = 0
    step = max(1, min(chunk_size, max_size_bytes + 1))

    while True:
        chunk = await file.read(step)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_size_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum allowed size is {max_size_bytes} bytes.",
            )
        chunks.extend(chunk)

    if total_read == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return bytes(chunks)


def validate_document_signature(file_bytes: bytes, ext: str) -> None:
    """
    Verifies actual file signatures rather than trusting extension or MIME type.
    - .pdf: must start with '%PDF-'
    - .docx: must be a valid ZIP container with '[Content_Types].xml' and 'word/document.xml'
    """
    normalized = ext.lower()
    if normalized == ".pdf":
        if not file_bytes.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file signature.",
            )
        return

    if normalized == ".docx":
        if not file_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06")):
            raise HTTPException(
                status_code=400,
                detail="Invalid DOCX container signature.",
            )
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
                names = set(archive.namelist())
        except zipfile.BadZipFile as exc:
            raise HTTPException(
                status_code=400,
                detail="Corrupted or invalid DOCX archive.",
            ) from exc

        if "[Content_Types].xml" not in names or "word/document.xml" not in names:
            raise HTTPException(
                status_code=400,
                detail="Archive does not contain required DOCX structure.",
            )
        return

    raise HTTPException(status_code=415, detail=f"Unsupported document type: {ext}")
