import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.model_selection import GroupShuffleSplit
import joblib
import os

# Define feature categories based on the dictionary
NUMERIC_FEATURES = [
    'nlp_relevance_score', 'nlp_clarity_score', 'nlp_technical_depth', 
    'nlp_answer_length_words', 'speech_speaking_rate_wpm', 'speech_pause_ratio', 
    'speech_pitch_variance', 'speech_energy_variance', 'cv_eye_contact_ratio', 
    'cv_face_visibility_ratio', 'cv_head_pose_variance'
]
CATEGORICAL_FEATURES = ['meta_question_difficulty']
PASSTHROUGH_FEATURES = ['nlp_star_presence'] # Already binary 0/1
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + PASSTHROUGH_FEATURES

def build_preprocessing_pipeline() -> ColumnTransformer:
    """
    Builds the Scikit-Learn preprocessing pipeline.
    - Uses median SimpleImputer for missing CV/Speech frames.
    - Uses RobustScaler to minimize the impact of extreme outliers (e.g., sudden loud noises).
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES),
            ('pass', 'passthrough', PASSTHROUGH_FEATURES)
        ])
    
    return preprocessor

def split_data_without_leakage(df: pd.DataFrame, test_size=0.2):
    """
    Splits the dataset strictly by participant_id.
    Ensures a single human candidate's answers don't appear in both Train and Test sets.
    """
    if 'participant_id' not in df.columns:
        raise ValueError("Dataframe must contain 'participant_id' to prevent data leakage.")
        
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=df['participant_id']))
    
    return df.iloc[train_idx], df.iloc[test_idx]

def save_pipeline(pipeline, filepath: str):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(pipeline, filepath)