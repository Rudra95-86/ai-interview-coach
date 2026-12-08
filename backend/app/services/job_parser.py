def parse_job_description(text: str) -> dict:
    """
    Foundational rule-based parser for Job Descriptions.
    Will be upgraded to NLP/LLM extraction in later phases.
    """
    text_lower = text.lower()
    
    # Basic skill extraction heuristic
    tech_keywords = ['python', 'java', 'react', 'typescript', 'fastapi', 'sql', 'machine learning', 'nlp', 'c++', 'docker', 'aws', 'agile']
    found_skills = [skill for skill in tech_keywords if skill in text_lower]
    
    return {
        "required_skills": found_skills,
        "raw_text_length": len(text)
    }