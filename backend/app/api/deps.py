from typing import Generator
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
import jwt
from sqlalchemy.orm import Session
from app.db.database import SessionLocal
from app.core.config import settings
from app.schemas.token import TokenPayload
from app.schemas.user import UserResponse
from app.models.user import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")

def get_db() -> Generator:
    try:
        db = SessionLocal()
        yield db
    finally:
        db.close()

def get_current_user(db: Session = Depends(get_db), token: str = Depends(oauth2_scheme)) -> UserResponse:
    """Retrieve the currently authenticated user and return a Pydantic DTO.

    The function decodes the JWT, fetches the ORM ``User`` object while the
    database session is still active, and then creates a ``UserResponse`` model
    from that instance. Returning the DTO prevents FastAPI from trying to
    serialise a detached SQLAlchemy object after the session is closed.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        token_data = TokenPayload(**payload)
        if token_data.sub is None:
            raise credentials_exception
    except jwt.InvalidTokenError:
        raise credentials_exception

    user_orm = db.query(User).filter(User.id == int(token_data.sub)).first()
    if user_orm is None:
        raise credentials_exception
    # Convert the ORM instance to the response schema while the session is still alive
    return UserResponse.model_validate(user_orm, from_attributes=True)