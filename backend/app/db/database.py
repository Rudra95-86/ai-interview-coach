import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    "postgresql://interview_admin:dev_password_change_me@localhost:5432/interview_coach_db"
)

# SQLAlchemy engine
engine = create_engine(DATABASE_URL, echo=False)

# Session local class for dependency injection
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)

Base = declarative_base()