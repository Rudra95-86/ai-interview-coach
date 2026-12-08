from sqlalchemy import Column, Integer, String
from app.db.database import Base


class RoleCatalog(Base):
    __tablename__ = "role_catalog"

    id = Column(Integer, primary_key=True, index=True)
    role_name = Column(String(120), unique=True, nullable=False, index=True)
    normalized_name = Column(String(120), unique=True, nullable=False, index=True)
    question_count = Column(Integer, default=0, nullable=False)
    category_summary = Column(String(255), default="", nullable=False)
    aliases = Column(String(255), default="", nullable=False)

