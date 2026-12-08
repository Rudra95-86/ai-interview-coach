from sqlalchemy import func
from sqlalchemy.orm import Session
from app.models.user import User
from app.schemas.user import UserCreate
from app.core.security import get_password_hash


def normalize_email(email: str) -> str:
    return email.strip().lower()


def get_user_by_email(db: Session, email: str):
    normalized = normalize_email(email)
    return db.query(User).filter(func.lower(User.email) == normalized).first()


def create_user(db: Session, user: UserCreate):
    db_user = User(
        email=normalize_email(user.email),
        hashed_password=get_password_hash(user.password),
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user
