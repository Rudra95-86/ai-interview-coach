import json
import pandas as pd
from datetime import date
from data_schemas import InterviewQuestion, UnifiedMetadata

def ingest_kaggle_questions(raw_csv_path: str, dataset_id: str, output_path: str):
    # 1. Load raw data
    df = pd.read_csv(raw_csv_path)
    
    # 2. Track preprocessing steps (to log in dataset_metadata.json later)
    preprocessing_log = ["Loaded raw CSV", "Dropped rows missing question text"]
    df = df.dropna(subset=['question'])
    
    processed_records = []
    
    # 3. Map to Unified Schema
    for index, row in df.iterrows():
        try:
            # Prevent blind merging by forcing data into the strict schema
            record = InterviewQuestion(
                meta=UnifiedMetadata(
                    dataset_id=dataset_id,
                    original_id=str(row.get('id', index))
                ),
                question_text=row['question'],
                category=row.get('type', 'General').capitalize(),
                target_role=row.get('role', None),
                ideal_answer_concepts=[]
            )
            processed_records.append(record.model_dump())
        except Exception as e:
            print(f"Skipping row {index} due to schema mismatch: {e}")
            
    # 4. Export to standardized format
    with open(output_path, 'w') as f:
        for record in processed_records:
            f.write(json.dumps(record) + '\n')
            
    print(f"Successfully processed {len(processed_records)} records.")
    print(f"Update your metadata registry with these steps: {preprocessing_log}")

if __name__ == "__main__":
    import os
    
    # Resolve absolute paths based on the script's location
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    raw_csv = os.path.join(base_dir, "data", "raw", "test_questions.csv")
    output_jsonl = os.path.join(base_dir, "data", "processed", "unified_questions.jsonl")
    
    ingest_kaggle_questions(
        raw_csv_path=raw_csv,
        dataset_id="test_ds_001",
        output_path=output_jsonl
    )