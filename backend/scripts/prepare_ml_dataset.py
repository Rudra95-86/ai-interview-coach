import os
import sys

# Point Python to the main backend folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.api.deps import get_db
from app.models.dataset_models import DatasetAnswer, HumanRating
from ml.feature_engineering import (
    build_preprocessing_pipeline,
    split_data_without_leakage,
    save_pipeline,
    MODEL_FEATURES,
)

def extract_raw_features_from_db():
    print("Extracting records and resolving human ratings from Phase 15 DB...")
    db_generator = get_db()
    db = next(db_generator)
    
    answers = db.query(DatasetAnswer).join(HumanRating).all()
    try:
        next(db_generator)
    except StopIteration:
        pass

    if len(answers) < 20:
        raise ValueError(
            f"Only {len(answers)} human-rated answers are available; at least 20 "
            "measured, rated answers are required. Mock training rows are disabled."
        )
    raise ValueError(
        "The dataset-answer schema stores transcripts and media paths but does not "
        "persist the complete measured model feature vector. Feature extraction and "
        "validation must be completed before training data can be prepared."
    )

def run():
    print("--- Starting Phase 16 Feature Engineering ---")
    
    # 1. Load Data
    df = extract_raw_features_from_db()
    print(f"Total records loaded: {len(df)}")
    
    # 2. Split Data (Preventing Leakage)
    train_df, test_df = split_data_without_leakage(df, test_size=0.2)
    print(f"Train set: {len(train_df)} records. Test set: {len(test_df)} records.")
    
    # Verify strict participant separation
    train_participants = set(train_df['participant_id'])
    test_participants = set(test_df['participant_id'])
    leakage = train_participants.intersection(test_participants)
    assert len(leakage) == 0, f"DATA LEAKAGE DETECTED! Participants in both sets: {leakage}"
    print("✅ Participant leakage check passed. Zero overlap.")
    
    # 3. Fit Preprocessing Pipeline
    feature_cols = MODEL_FEATURES
    X_train = train_df[feature_cols]
    
    pipeline = build_preprocessing_pipeline()
    X_train_processed = pipeline.fit_transform(X_train)
    
    print(f"✅ Pipeline applied. Processed feature vector shape: {X_train_processed.shape[1]} dimensions.")
    
    # 4. Save Artifacts for Phase 17 (Model Training)
    base_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
    os.makedirs(base_path, exist_ok=True)
    
    # Save datasets
    train_df.to_csv(os.path.join(base_path, "train_features.csv"), index=False)
    test_df.to_csv(os.path.join(base_path, "test_features.csv"), index=False)
    
    # Save Pipeline
    model_dir = os.path.join(os.path.dirname(__file__), "..", "..", "models")
    save_pipeline(pipeline, os.path.join(model_dir, "feature_pipeline.pkl"))
    print(f"✅ Saved feature datasets to data/processed/")
    print(f"✅ Saved preprocessing pipeline to models/feature_pipeline.pkl")

if __name__ == "__main__":
    run()