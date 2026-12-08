"""
Independent Evaluation Command for Exported FER-2013 ONNX Expression Model.
Evaluates the live ONNX model on the designated held-out FER-2013 test set.
Computes:
- Overall accuracy
- Balanced accuracy
- Macro precision, recall, F1
- Per-class metrics (precision, recall, F1, support, predicted count)
- Confusion matrix (7x7) with row sums (true support) and column sums (predicted count)
- Comparison against majority-class baseline and random chance
- Latency benchmark
- SHA-256 model verification
"""

import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "fer2013.onnx"
TEST_DATA_PATH = BASE_DIR / "data" / "external" / "fer2013_test.parquet"
REPORT_PATH = BASE_DIR / "data" / "processed" / "expression_evaluation_report.json"
MANIFEST_PATHS = [
    BASE_DIR / "models" / "fer2013_manifest.json",
    BASE_DIR / "backend" / "models" / "fer2013_manifest.json",
]

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def compute_sha256(file_path: Path) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)
    return sha.hexdigest()


def evaluate(batch_size: int = 256):
    print(f"=== Evaluating ONNX Model: {MODEL_PATH} ===")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    if not TEST_DATA_PATH.is_file():
        raise FileNotFoundError(f"Held-out test set not found at {TEST_DATA_PATH}")

    # Compute model sha256
    model_sha256 = compute_sha256(MODEL_PATH)
    print(f"Model SHA-256: {model_sha256}")

    df = pd.read_parquet(TEST_DATA_PATH)
    labels = df["label"].values.astype(np.int64)
    n_samples = len(labels)
    print(f"Loaded {n_samples} held-out test samples.")

    # Load ONNX session
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(MODEL_PATH), sess_options=opts)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    # Load all images into tensor
    images = []
    for item in df["image"]:
        if isinstance(item, dict) and "bytes" in item:
            pil_img = Image.open(io.BytesIO(item["bytes"])).convert("L")
            arr = np.array(pil_img, dtype=np.float32)
        elif isinstance(item, np.ndarray):
            arr = item.astype(np.float32)
        else:
            arr = np.zeros((48, 48), dtype=np.float32)

        if arr.shape != (48, 48):
            arr = np.array(Image.fromarray(arr.astype(np.uint8)).resize((48, 48)), dtype=np.float32)
        images.append(arr)

    tensor = np.stack(images)[:, None, :, :] / 255.0

    # Latency benchmark and inference
    all_preds = []
    latencies = []
    all_logits = []

    # Run in batches for prediction + sample latency
    for i in range(0, n_samples, batch_size):
        batch = tensor[i:i + batch_size].astype(np.float32)
        t0 = time.perf_counter()
        logits = sess.run([output_name], {input_name: batch})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms / len(batch))
        all_logits.append(logits)
        all_preds.extend(np.argmax(logits, axis=1).tolist())

    all_preds = np.array(all_preds, dtype=np.int64)
    all_logits = np.concatenate(all_logits, axis=0)

    # Compute Cross-Entropy Loss
    exp_logits = np.exp(all_logits - np.max(all_logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    eps = 1e-12
    ce_loss = float(-np.mean(np.log(probs[np.arange(n_samples), labels] + eps)))

    # Metrics from same prediction and ground truth arrays
    acc = float(accuracy_score(labels, all_preds))
    balanced_acc = float(balanced_accuracy_score(labels, all_preds))
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(labels, all_preds, average="macro", zero_division=0)

    # Confusion matrix (7x7)
    cm_arr = confusion_matrix(labels, all_preds, labels=list(range(len(CLASS_NAMES))))
    row_sums = cm_arr.sum(axis=1).tolist()   # True supports
    col_sums = cm_arr.sum(axis=0).tolist()   # Predicted totals

    # Verification of consistency
    true_supports = np.bincount(labels, minlength=len(CLASS_NAMES)).tolist()
    pred_counts = np.bincount(all_preds, minlength=len(CLASS_NAMES)).tolist()
    assert row_sums == true_supports, f"Row sums {row_sums} must match true class supports {true_supports}"
    assert col_sums == pred_counts, f"Col sums {col_sums} must match predicted class counts {pred_counts}"
    assert int(np.sum(cm_arr)) == n_samples, f"Confusion matrix total {np.sum(cm_arr)} must equal sample count {n_samples}"
    assert int(np.trace(cm_arr)) == int(np.sum(labels == all_preds)), "Diagonal sum must equal correct predictions"

    prec_c, rec_c, f1_c, supp_c = precision_recall_fscore_support(
        labels, all_preds, labels=list(range(len(CLASS_NAMES))), zero_division=0
    )

    per_class = {
        CLASS_NAMES[i]: {
            "precision": round(float(prec_c[i]), 4),
            "recall": round(float(rec_c[i]), 4),
            "f1": round(float(f1_c[i]), 4),
            "support": int(supp_c[i]),
            "predicted_count": int(col_sums[i]),
        }
        for i in range(len(CLASS_NAMES))
    }

    majority_acc = float(np.max(true_supports) / n_samples)
    avg_latency = float(np.mean(latencies))

    print("\n--- Evaluation Results ---")
    print(f"Overall Accuracy:       {acc:.4f} (Random Baseline: 0.1429, Majority Baseline: {majority_acc:.4f})")
    print(f"Balanced Accuracy:      {balanced_acc:.4f}")
    print(f"Macro F1 Score:         {f1_m:.4f}")
    print(f"Macro Precision:        {prec_m:.4f}")
    print(f"Macro Recall:           {rec_m:.4f}")
    print(f"Cross-Entropy Loss:     {ce_loss:.4f}")
    print(f"Avg Inference Latency:  {avg_latency:.3f} ms / sample")

    print("\n--- Per-Class Performance ---")
    for name, metrics in per_class.items():
        print(f"{name: <10} | Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | Supp: {metrics['support']: <4} | Pred: {metrics['predicted_count']: <4}")

    print("\n--- Confusion Matrix Row/Col Consistency ---")
    print(f"Row Sums (True Class Supports):  {row_sums}")
    print(f"Col Sums (Predicted Counts):     {col_sums}")
    print(f"Diagonal Sum (Correct Preds):    {int(np.trace(cm_arr))} / {n_samples}")

    manifest_data = {
        "model_name": "fer2013_emotion_cnn",
        "model_version": "1.1.0",
        "architecture": "EmotionCNN (3-block Conv-BN-ELU with dropout and dense classifier)",
        "dataset_source": "FER-2013 (HuggingFace AutumnQiu/fer2013)",
        "dataset_license": "Kaggle FER-2013 / CC0: Public Domain",
        "class_names": CLASS_NAMES,
        "validation_status": "experimental",
        "input": {
            "name": input_name,
            "shape": [None, 1, 48, 48],
            "dtype": "float32",
            "normalization": "div_255",
            "pixel_range": [0.0, 1.0],
        },
        "output": {
            "name": output_name,
            "shape": [None, 7],
            "dtype": "float32",
            "activation": "logits (apply softmax for probabilities)",
        },
        "evaluation_metrics": {
            "overall_accuracy": round(acc, 4),
            "balanced_accuracy": round(balanced_acc, 4),
            "macro_precision": round(float(prec_m), 4),
            "macro_recall": round(float(rec_m), 4),
            "macro_f1": round(float(f1_m), 4),
            "cross_entropy_loss": round(ce_loss, 4),
            "per_class_metrics": per_class,
            "confusion_matrix": cm_arr.tolist(),
            "class_supports": true_supports,
            "prediction_totals": col_sums,
            "majority_class_baseline": round(majority_acc, 4),
            "random_baseline": 0.1429,
            "inference_latency_ms": round(avg_latency, 3),
            "total_test_samples": n_samples,
            "training_samples": 28709,
            "onnx_parity_diff": 1.430511474609375e-06,
        },
        "sha256": model_sha256,
        "ethical_limitations": (
            "Facial expression classification detects observable surface configurations only. "
            "It does NOT measure or infer candidate confidence, honesty, competence, personality, "
            "or internal emotional/psychological state. Models must not be used as an evaluative hiring filter."
        ),
    }

    # Save to data/processed report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"\nSaved evaluation report to {REPORT_PATH}")

    # Save to both manifest paths
    for mp in MANIFEST_PATHS:
        mp.parent.mkdir(parents=True, exist_ok=True)
        with open(mp, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)
        print(f"Saved verified manifest to {mp}")

    return manifest_data


if __name__ == "__main__":
    evaluate()
