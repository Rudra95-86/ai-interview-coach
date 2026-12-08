import joblib
import pandas as pd
from typing import Dict

class ModelExplainer:
    def __init__(self, model_path: str, pipeline_path: str):
        self.model = joblib.load(model_path)
        self.pipeline = joblib.load(pipeline_path)

    def get_global_feature_importance(self) -> pd.DataFrame:
        """
        Extracts feature weights from the Random Forest and maps them 
        to the original feature names from the ColumnTransformer.
        """
        try:
            # get_feature_names_out() gets the exact names post-transformation
            feature_names = self.pipeline.get_feature_names_out()
            # Clean up Scikit-Learn prefixes (e.g., 'num__nlp_relevance_score' -> 'nlp_relevance_score')
            feature_names = [name.split('__')[-1] for name in feature_names]
        except AttributeError:
            # Fallback for older scikit-learn versions
            feature_names = [f"feature_{i}" for i in range(len(self.model.feature_importances_))]

        importances = self.model.feature_importances_
        
        # Build a sorted dataframe of feature importances
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values(by='importance', ascending=False).reset_index(drop=True)
        
        return df
        
    def get_feedback_weights(self) -> Dict[str, float]:
        """
        Returns the importances as a dictionary to be used by the FastAPI scoring engine
        to generate personalized, explainable feedback.
        """
        df = self.get_global_feature_importance()
        return df.set_index('feature')['importance'].to_dict()