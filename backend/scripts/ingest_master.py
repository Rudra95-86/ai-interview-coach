import os
import json
import pandas as pd
from data_schemas import Resume, JobDescription, UnifiedMetadata

def ingest_resumes(raw_path: str, dataset_id: str, output_path: str):
    print(f"Processing Resumes from {raw_path}...")
    df = pd.read_csv(raw_path)
    
    processed_records = []
    for index, row in df.iterrows():
        try:
            record = Resume(
                meta=UnifiedMetadata(dataset_id=dataset_id, original_id=str(index)),
                professional_title=str(row.get('Category', 'Unknown Role')),
                years_experience=0, # Not reliably extractable from raw text without NLP
                skills=[],
                anonymized_text=str(row.get('Resume', ''))
            )
            processed_records.append(record.model_dump())
        except Exception as e:
            continue
            
    with open(output_path, 'w', encoding='utf-8') as f:
        for record in processed_records:
            f.write(json.dumps(record) + '\n')
    print(f"✅ Saved {len(processed_records)} resumes to {output_path}")

def ingest_jobs(raw_path: str, dataset_id: str, output_path: str):
    print(f"Processing Job Descriptions from {raw_path}...")
    df = pd.read_csv(raw_path)
    df = df.dropna(subset=['description']) # Drop empty jobs
    
    processed_records = []
    for index, row in df.iterrows():
        try:
            record = JobDescription(
                meta=UnifiedMetadata(dataset_id=dataset_id, original_id=str(index)),
                title=str(row.get('position', 'Unknown Title')),
                industry="Tech", # Dataset specific
                required_skills=[],
                description_text=str(row.get('description', ''))
            )
            processed_records.append(record.model_dump())
        except Exception as e:
            continue
            
    with open(output_path, 'w', encoding='utf-8') as f:
        for record in processed_records:
            f.write(json.dumps(record) + '\n')
    print(f"✅ Saved {len(processed_records)} jobs to {output_path}")

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    
    # Paths for Resumes
    resume_csv = os.path.join(base_dir, "data", "raw", "resumes.csv")
    resume_out = os.path.join(base_dir, "data", "processed", "unified_resumes.jsonl")
    
    # Paths for Jobs
    jobs_csv = os.path.join(base_dir, "data", "raw", "jobs.csv")
    jobs_out = os.path.join(base_dir, "data", "processed", "unified_jobs.jsonl")
    
    if os.path.exists(resume_csv):
        ingest_resumes(resume_csv, "ds_resumes_cc0", resume_out)
    else:
        print(f"Missing {resume_csv}. Please download it first.")
        
    if os.path.exists(jobs_csv):
        ingest_jobs(jobs_csv, "ds_jobs_cc0", jobs_out)
    else:
        print(f"Missing {jobs_csv}. Please download it first.")