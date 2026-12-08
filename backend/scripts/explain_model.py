import os
import sys

# Point Python to the main backend folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.explainability import ModelExplainer

def run():
    print("--- Phase 18: Model Explainability ---")
    # Resolve the root project directory (ai-interview-coach/)
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    
    model_path = os.path.join(base_dir, "models", "rf_model.pkl")
    pipeline_path = os.path.join(base_dir, "models", "feature_pipeline.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(pipeline_path):
        print("Error: Model or pipeline not found. Please run Phase 17 first.")
        return

    explainer = ModelExplainer(model_path, pipeline_path)
    importance_df = explainer.get_global_feature_importance()
    
    print("\nGlobal Feature Importances (Weight of each feature in decision making):")
    print("-" * 65)
    print(f"{'Feature Name':<35} | {'Importance Weight':<20}")
    print("-" * 65)
    
    for _, row in importance_df.iterrows():
        # Display as a percentage for readability
        weight_pct = row['importance'] * 100
        print(f"{row['feature']:<35} | {weight_pct:.2f}%")
        
    print("-" * 65)
    print("✅ Explainability engine ready. These exact weights will drive the feedback UI.")

if __name__ == "__main__":
    run()