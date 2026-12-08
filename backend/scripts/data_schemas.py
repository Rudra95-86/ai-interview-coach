from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import date

# Base Metadata schema that all processed records must inherit
class UnifiedMetadata(BaseModel):
    dataset_id: str = Field(..., description="ID linking back to dataset_metadata.json")
    original_id: Optional[str] = Field(None, description="ID in the original source dataset")

# Domain-specific schemas
class JobDescription(BaseModel):
    meta: UnifiedMetadata
    title: str
    industry: str
    required_skills: List[str]
    description_text: str

class InterviewQuestion(BaseModel):
    meta: UnifiedMetadata
    question_text: str
    category: str = Field(..., description="E.g., Behavioral, Technical, Situational")
    target_role: Optional[str]
    ideal_answer_concepts: List[str] = []

class Resume(BaseModel):
    meta: UnifiedMetadata
    professional_title: str
    years_experience: int
    skills: List[str]
    anonymized_text: str