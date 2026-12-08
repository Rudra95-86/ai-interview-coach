import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.api import deps
from app.core.config import settings
from app.core.security_guards import (
    RESUME_ALLOWED_EXTENSIONS,
    read_upload_bounded,
    secure_filename,
    validate_document_signature,
    validate_uploaded_file,
)
from app.models.document import Resume
from app.models.user import User
from app.services.resume_parser import (
    extract_text_from_docx,
    extract_text_from_pdf,
    parse_resume_text,
)

router = APIRouter()


@router.post("/upload")
async def upload_resume(
    file: UploadFile = File(...),
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    ext = validate_uploaded_file(
        file,
        allowed_extensions=RESUME_ALLOWED_EXTENSIONS,
        max_size_bytes=settings.MAX_RESUME_UPLOAD_BYTES,
    )
    safe_name = secure_filename(file.filename or f"resume{ext}")

    file_bytes = await read_upload_bounded(
        file,
        max_size_bytes=settings.MAX_RESUME_UPLOAD_BYTES,
    )
    validate_document_signature(file_bytes, ext)

    try:
        if ext == ".pdf":
            raw_text = extract_text_from_pdf(file_bytes)
        else:
            raw_text = extract_text_from_docx(file_bytes)

        parsed_data = parse_resume_text(raw_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to parse uploaded {ext.lstrip('.').upper()} document.",
        ) from exc

    storage_id = f"uploads/resumes/{current_user.id}/{uuid.uuid4().hex}_{safe_name}"

    try:
        db_resume = Resume(
            user_id=current_user.id,
            file_path=storage_id,
            parsed_data=parsed_data,
        )
        db.add(db_resume)
        db.commit()
        db.refresh(db_resume)
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to save resume metadata.",
        ) from exc

    return {
        "id": db_resume.id,
        "parsed_data": parsed_data,
        "raw_text": raw_text,
        "message": "Resume processed successfully.",
    }
