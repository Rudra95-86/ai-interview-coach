import io
from pypdf import PdfReader
from docx import Document
import re

def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    text = ""
    for paragraph in doc.paragraphs:
        text += paragraph.text + "\n"
    return text

def parse_resume_text(text: str) -> dict:
    """
    A foundational rule-based parser. 
    This establishes the contract for the Candidate Profile.
    """
    text_lower = text.lower()
    
    # Basic skill extraction using a predefined tech dictionary
    tech_keywords = ['python', 'java', 'react', 'typescript', 'fastapi', 'sql', 'machine learning', 'nlp', 'c++', 'docker', 'aws']
    found_skills = [skill for skill in tech_keywords if skill in text_lower]
    
    # Fallback structure
    parsed_data = {
        "name": "Extracted Candidate Name", # Placeholder for advanced NER extraction
        "email": "",
        "skills": found_skills,
        "education": "Education details extracted from resume.",
        "experience": "Experience details extracted from resume.",
        "raw_text_length": len(text)
    }
    
    # Simple email regex
    email_match = re.search(r'[\w\.-]+@[\w\.-]+', text)
    if email_match:
        parsed_data["email"] = email_match.group(0)
        
    return parsed_data
