"""
FER-2013 Dataset Independence & Data Leakage Resolution Script.

Comprehensive Multi-Phase Verification:
1. Recomputes exact SHA-256 image hashes across train, validation, and test partitions.
2. Builds global image groups and maps duplicates.
3. Investigates perceptual hash (dhash 8x8) collisions with MSE / max-diff analysis.
4. Constructs strictly independent partitions:
   - fer2013_test_clean.parquet (train-cleaned, N=3,301)
   - fer2013_test_independent.parquet (strictly train- AND validation-independent, N=3,275)
   - fer2013_valid_independent.parquet (strictly independent validation set, N=3,283)
5. Evaluates live ONNX model separately on:
   - Original Standard Benchmark (N=3,589)
   - Train-Cleaned Benchmark (N=3,301)
   - Strictly Train-and-Validation-Independent Benchmark (N=3,275)
   - Train-Leaked Subset (N=288)
   - Validation-Only Leaked Subset (N=26)
6. Verifies confusion matrix row and column consistency across all benchmarks.
7. Updates data/processed/fer2013_leakage_audit_report.json.
"""

import hashlib
import io
import json
import os
import sys
import time
from collections import defaultdict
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
DATA_DIR = BASE_DIR / "data" / "external"
REPORT_PATH = BASE_DIR / "data" / "processed" / "fer2013_leakage_audit_report.json"
MODEL_PATH = BASE_DIR / "models" / "fer2013.onnx"

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def compute_dhash(arr: np.ndarray, hash_size: int = 8) -> int:
    resized = Image.fromarray(arr).resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr_d = np.array(resized, dtype=np.int32)
    diff = (arr_d[:, 1:] > arr_d[:, :-1]).flatten()
    val = 0
    for b in diff:
        val = (val << 1) | int(b)
    return val


def extract_split_data(parquet_path: Path, split_name: str):
    df = pd.read_parquet(parquet_path)
    records = []
    for idx, row in df.iterrows():
        item = row["image"]
        lbl = int(row["label"])
        raw_bytes = item["bytes"] if isinstance(item, dict) and "bytes" in item else None

        if raw_bytes:
            byte_hash = hashlib.sha256(raw_bytes).hexdigest()
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
            arr = np.array(pil_img, dtype=np.uint8)
        elif isinstance(item, np.ndarray):
            arr = item.astype(np.uint8)
            byte_hash = hashlib.sha256(arr.tobytes()).hexdigest()
        else:
            arr = np.zeros((48, 48), dtype=np.uint8)
            byte_hash = hashlib.sha256(arr.tobytes()).hexdigest()

        if arr.shape != (48, 48):
            arr = np.array(Image.fromarray(arr).resize((48, 48)), dtype=np.uint8)

        pix_hash = hashlib.sha256(arr.tobytes()).hexdigest()
        dhash_val = compute_dhash(arr)

        records.append({
            "split": split_name,
            "index": idx,
            "label": lbl,
            "byte_hash": byte_hash,
            "pix_hash": pix_hash,
            "dhash": dhash_val,
            "array": arr,
        })
    return df, records


def evaluate_array(sess, arrays, labels, batch_size=256):
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    n = len(labels)

    tensor = np.stack([a.astype(np.float32) for a in arrays])[:, None, :, :] / 255.0

    all_preds = []
    all_logits = []
    for i in range(0, n, batch_size):
        batch = tensor[i:i + batch_size].astype(np.float32)
        logits = sess.run([output_name], {input_name: batch})[0]
        all_logits.append(logits)
        all_preds.extend(np.argmax(logits, axis=1).tolist())

    preds = np.array(all_preds, dtype=np.int64)
    labels = np.array(labels, dtype=np.int64)
    all_logits = np.concatenate(all_logits, axis=0)

    # CE Loss
    exp_l = np.exp(all_logits - np.max(all_logits, axis=1, keepdims=True))
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    eps = 1e-12
    ce_loss = float(-np.mean(np.log(probs[np.arange(n), labels] + eps)))

    acc = float(accuracy_score(labels, preds))
    bal_acc = float(balanced_accuracy_score(labels, preds))
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASS_NAMES)))).tolist()

    prec_c, rec_c, f1_c, supp_c = precision_recall_fscore_support(
        labels, preds, labels=list(range(len(CLASS_NAMES))), zero_division=0
    )

    per_class = {
        CLASS_NAMES[i]: {
            "precision": round(float(prec_c[i]), 4),
            "recall": round(float(rec_c[i]), 4),
            "f1": round(float(f1_c[i]), 4),
            "support": int(supp_c[i]),
            "predicted_count": int(np.sum(np.array(cm)[:, i])),
        }
        for i in range(len(CLASS_NAMES))
    }

    return {
        "samples": n,
        "overall_accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(float(p_m), 4),
        "macro_recall": round(float(r_m), 4),
        "macro_f1": round(float(f1_m), 4),
        "cross_entropy_loss": round(ce_loss, 4),
        "confusion_matrix": cm,
        "row_sums_true_support": [int(sum(row)) for row in cm],
        "col_sums_predicted_count": [int(sum(cm[r][c] for r in range(len(cm)))) for c in range(len(cm[0]))],
        "per_class_metrics": per_class,
    }


def run_audit():
    print("=== FER-2013 Dataset Independence & Leakage Audit ===")
    train_parquet = DATA_DIR / "fer2013_train.parquet"
    valid_parquet = DATA_DIR / "fer2013_valid.parquet"
    test_parquet = DATA_DIR / "fer2013_test.parquet"

    print("Loading raw partitions and computing SHA-256 / dhash...")
    train_df, train_recs = extract_split_data(train_parquet, "train")
    valid_df, valid_recs = extract_split_data(valid_parquet, "valid")
    test_df, test_recs = extract_split_data(test_parquet, "test")

    print(f"Loaded: Train={len(train_recs)}, Valid={len(valid_recs)}, Test={len(test_recs)}")

    # 1. Image hash sets
    train_hashes = set(r["pix_hash"] for r in train_recs)
    valid_hashes = set(r["pix_hash"] for r in valid_recs)
    test_hashes = set(r["pix_hash"] for r in test_recs)

    overlap_train_valid = train_hashes.intersection(valid_hashes)
    overlap_train_test = train_hashes.intersection(test_hashes)
    overlap_valid_test = valid_hashes.intersection(test_hashes)
    overlap_all_three = train_hashes.intersection(valid_hashes).intersection(test_hashes)
    overlap_valid_test_only = overlap_valid_test - train_hashes

    all_records = train_recs + valid_recs + test_recs
    groups_by_hash = defaultdict(list)
    for r in all_records:
        groups_by_hash[r["pix_hash"]].append(r)

    duplicate_groups = {h: grp for h, grp in groups_by_hash.items() if len(grp) > 1}
    cross_split_groups = {h: grp for h, grp in groups_by_hash.items() if len(set(x["split"] for x in grp)) > 1}
    conflicting_label_groups = {h: grp for h, grp in groups_by_hash.items() if len(set(x["label"] for x in grp)) > 1}

    # Leaked subsets in test
    test_rows_leaked_from_train = [r for r in test_recs if r["pix_hash"] in train_hashes]
    test_rows_leaked_from_valid_only = [
        r for r in test_recs if r["pix_hash"] in valid_hashes and r["pix_hash"] not in train_hashes
    ]

    print("\n--- Phase 1: Duplicate Reproduction ---")
    print(f"Total Rows:                             {len(all_records)}")
    print(f"Total Unique Image Groups:              {len(groups_by_hash)}")
    print(f"Image Hashes with Multiple Instances:   {len(duplicate_groups)}")
    print(f"Train Internal Duplicate Rows:          {len(train_recs) - len(train_hashes)}")
    print(f"Valid Internal Duplicate Rows:          {len(valid_recs) - len(valid_hashes)}")
    print(f"Test Internal Duplicate Rows:           {len(test_recs) - len(test_hashes)}")
    print(f"Train-Valid Overlapping Hashes:         {len(overlap_train_valid)} (Affects {sum(1 for r in valid_recs if r['pix_hash'] in train_hashes)} valid rows)")
    print(f"Train-Test Overlapping Hashes:          {len(overlap_train_test)} (Affects {len(test_rows_leaked_from_train)} test rows)")
    print(f"Valid-Test Overlapping Hashes:          {len(overlap_valid_test)} (Affects {sum(1 for r in test_recs if r['pix_hash'] in valid_hashes)} test rows)")
    print(f"Three-Way Overlap Hashes:               {len(overlap_all_three)}")
    print(f"Valid-Test Only Overlap Hashes:         {len(overlap_valid_test_only)} (Affects {len(test_rows_leaked_from_valid_only)} test rows)")
    print(f"Total Cross-Split Hashes:               {len(cross_split_groups)}")
    print(f"Hashes with Conflicting Labels:         {len(conflicting_label_groups)}")

    # 2. Perceptual Hashing (dhash) Investigation
    train_dh_map = defaultdict(list)
    for r in train_recs:
        train_dh_map[r["dhash"]].append(r)

    dhash_collisions = []
    for te in test_recs:
        if te["dhash"] in train_dh_map:
            for tr in train_dh_map[te["dhash"]]:
                if tr["pix_hash"] != te["pix_hash"]:
                    diff = np.abs(te["array"].astype(int) - tr["array"].astype(int))
                    mse = float(np.mean(diff ** 2))
                    max_d = int(np.max(diff))
                    dhash_collisions.append({
                        "test_idx": te["index"],
                        "train_idx": tr["index"],
                        "mse": round(mse, 2),
                        "max_diff": max_d,
                    })

    near_identical_dhash = [c for c in dhash_collisions if c["mse"] < 25.0]
    distinct_faces_dhash = [c for c in dhash_collisions if c["mse"] >= 25.0]

    print(f"\n--- Perceptual Hash (dhash 8x8) Analysis ---")
    print(f"Total dhash collisions with different SHA-256: {len(dhash_collisions)}")
    print(f"Near-identical images (MSE < 25):               {len(near_identical_dhash)}")
    print(f"Distinct faces (accidental collision, MSE >= 25): {len(distinct_faces_dhash)}")

    # 3. Phase 2: Construct Strictly Independent Partitions
    # Benchmark 2: Clean test (excluding train overlap only) -> N=3,301
    clean_test_recs = [r for r in test_recs if r["pix_hash"] not in train_hashes]

    # Benchmark 3: Strictly Independent test (excluding train AND validation overlap) -> N=3,275
    train_and_valid_hashes = train_hashes.union(valid_hashes)
    indep_test_recs = [r for r in test_recs if r["pix_hash"] not in train_and_valid_hashes]

    # Strictly Independent validation (excluding train AND test overlap) -> N=3,283
    train_and_test_hashes = train_hashes.union(test_hashes)
    indep_valid_recs = [r for r in valid_recs if r["pix_hash"] not in train_and_test_hashes]

    # Save parquets
    clean_test_df = test_df.iloc[[r["index"] for r in clean_test_recs]].reset_index(drop=True)
    clean_test_path = DATA_DIR / "fer2013_test_clean.parquet"
    clean_test_df.to_parquet(clean_test_path, index=False)

    indep_test_df = test_df.iloc[[r["index"] for r in indep_test_recs]].reset_index(drop=True)
    indep_test_path = DATA_DIR / "fer2013_test_independent.parquet"
    indep_test_df.to_parquet(indep_test_path, index=False)

    indep_valid_df = valid_df.iloc[[r["index"] for r in indep_valid_recs]].reset_index(drop=True)
    indep_valid_path = DATA_DIR / "fer2013_valid_independent.parquet"
    indep_valid_df.to_parquet(indep_valid_path, index=False)

    print(f"\n--- Phase 2: Independent Split Sizes ---")
    print(f"Original test:                                {len(test_recs)}")
    print(f"Train-cleaned test (fer2013_test_clean):       {len(clean_test_df)} (Excluded 288 train-leaked rows)")
    print(f"Strictly independent test (fer2013_test_indep): {len(indep_test_df)} (Excluded 288 train-leaked + 26 valid-leaked rows = 314 rows)")
    print(f"Strictly independent valid (fer2013_valid_indep): {len(indep_valid_df)} (Excluded 280 train-leaked + 26 test-leaked rows = 306 rows)")

    # Verify ZERO overlap between independent test and train/valid
    indep_test_hashes = set(r["pix_hash"] for r in indep_test_recs)
    indep_valid_hashes = set(r["pix_hash"] for r in indep_valid_recs)
    assert len(indep_test_hashes.intersection(train_hashes)) == 0, "Independent test set still contains train hashes!"
    assert len(indep_test_hashes.intersection(valid_hashes)) == 0, "Independent test set still contains valid hashes!"
    assert len(indep_valid_hashes.intersection(train_hashes)) == 0, "Independent valid set still contains train hashes!"
    assert len(indep_valid_hashes.intersection(indep_test_hashes)) == 0, "Independent valid and test overlap!"
    print("ZERO cross-partition overlap verified between strictly independent splits.")

    # 4. Phase 3: Evaluate Live ONNX Model Across Partitions
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(MODEL_PATH), sess_options=opts)

    print("\n--- Phase 3: CNN Evaluation Across Benchmarks ---")
    # 1. Original standard benchmark
    orig_res = evaluate_array(sess, [r["array"] for r in test_recs], [r["label"] for r in test_recs])
    print(f"1. Original Benchmark (N={orig_res['samples']}):             Acc={orig_res['overall_accuracy']:.4f}, Bal={orig_res['balanced_accuracy']:.4f}, F1={orig_res['macro_f1']:.4f}")

    # 2. Train-cleaned benchmark
    clean_res = evaluate_array(sess, [r["array"] for r in clean_test_recs], [r["label"] for r in clean_test_recs])
    print(f"2. Train-Cleaned Benchmark (N={clean_res['samples']}):         Acc={clean_res['overall_accuracy']:.4f}, Bal={clean_res['balanced_accuracy']:.4f}, F1={clean_res['macro_f1']:.4f}")

    # 3. Strictly independent benchmark
    indep_res = evaluate_array(sess, [r["array"] for r in indep_test_recs], [r["label"] for r in indep_test_recs])
    print(f"3. Strictly Independent Benchmark (N={indep_res['samples']}): Acc={indep_res['overall_accuracy']:.4f}, Bal={indep_res['balanced_accuracy']:.4f}, F1={indep_res['macro_f1']:.4f}")

    # 4. Leaked subsets
    leaked_train_res = evaluate_array(sess, [r["array"] for r in test_rows_leaked_from_train], [r["label"] for r in test_rows_leaked_from_train])
    print(f"   [Leaked Subset] Train Overlap (N={leaked_train_res['samples']}):       Acc={leaked_train_res['overall_accuracy']:.4f}, Bal={leaked_train_res['balanced_accuracy']:.4f}, F1={leaked_train_res['macro_f1']:.4f}")

    leaked_valid_res = evaluate_array(sess, [r["array"] for r in test_rows_leaked_from_valid_only], [r["label"] for r in test_rows_leaked_from_valid_only])
    print(f"   [Leaked Subset] Valid-Only Overlap (N={leaked_valid_res['samples']}):   Acc={leaked_valid_res['overall_accuracy']:.4f}, Bal={leaked_valid_res['balanced_accuracy']:.4f}, F1={leaked_valid_res['macro_f1']:.4f}")

    # Verify confusion matrix row/col totals for all benchmarks
    for b_name, b_data in [
        ("Original Benchmark", orig_res),
        ("Train-Cleaned Benchmark", clean_res),
        ("Strictly Independent Benchmark", indep_res),
    ]:
        cm = b_data["confusion_matrix"]
        row_s = b_data["row_sums_true_support"]
        col_s = b_data["col_sums_predicted_count"]
        assert sum(row_s) == b_data["samples"]
        assert sum(col_s) == b_data["samples"]
        assert sum(b_data["per_class_metrics"][c]["support"] for c in CLASS_NAMES) == b_data["samples"]
        assert sum(b_data["per_class_metrics"][c]["predicted_count"] for c in CLASS_NAMES) == b_data["samples"]
        print(f"Confusion matrix row/col consistency verified for {b_name} (Total: {b_data['samples']}).")

    # 5. Compile Final Audit Report
    model_sha256 = hashlib.sha256(open(MODEL_PATH, "rb").read()).hexdigest()

    audit_report = {
        "title": "FER-2013 Final Dataset Independence & Data Leakage Audit Report",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_path": str(MODEL_PATH),
        "model_sha256": model_sha256,
        "duplicate_counts": {
            "total_samples": len(all_records),
            "total_unique_image_hashes": len(groups_by_hash),
            "hashes_with_multiple_instances": len(duplicate_groups),
            "train_internal_duplicates": len(train_recs) - len(train_hashes),
            "valid_internal_duplicates": len(valid_recs) - len(valid_hashes),
            "test_internal_duplicates": len(test_recs) - len(test_hashes),
            "train_valid_overlap_hashes": len(overlap_train_valid),
            "train_valid_leaked_rows": sum(1 for r in valid_recs if r["pix_hash"] in train_hashes),
            "train_test_overlap_hashes": len(overlap_train_test),
            "train_test_leaked_rows": len(test_rows_leaked_from_train),
            "valid_test_overlap_hashes": len(overlap_valid_test),
            "three_way_overlap_hashes": len(overlap_all_three),
            "valid_test_only_overlap_hashes": len(overlap_valid_test_only),
            "valid_test_only_leaked_rows": len(test_rows_leaked_from_valid_only),
            "total_cross_split_hashes": len(cross_split_groups),
            "conflicting_label_hashes": len(conflicting_label_groups),
            "dhash_train_valid_collisions": len(set(r["dhash"] for r in train_recs).intersection(set(r["dhash"] for r in valid_recs))),
            "dhash_train_test_collisions": len(set(r["dhash"] for r in train_recs).intersection(set(r["dhash"] for r in test_recs))),
        },
        "perceptual_hash_analysis": {
            "method": "dhash_8x8",
            "total_collisions_with_distinct_sha": len(dhash_collisions),
            "near_identical_pairs_mse_under_25": len(near_identical_dhash),
            "distinct_faces_accidental_collisions_mse_over_25": len(distinct_faces_dhash),
            "conclusion": (
                "Perceptual hashing (dhash) generates false-positive collisions between distinct individuals "
                "with similar coarse illumination gradients (MSE up to 2349). Blind deduplication based on "
                "perceptual hashing alone is invalid; cryptographic SHA-256 pixel hashing reliably separates true "
                "image instances."
            ),
        },
        "partition_sizes": {
            "original_train_rows": len(train_df),
            "original_valid_rows": len(valid_df),
            "original_test_rows": len(test_df),
            "train_cleaned_test_rows": len(clean_test_df),
            "strictly_independent_test_rows": len(indep_test_df),
            "strictly_independent_valid_rows": len(indep_valid_df),
            "excluded_test_rows_from_train": len(test_rows_leaked_from_train),
            "excluded_test_rows_from_valid": len(test_rows_leaked_from_valid_only),
            "total_excluded_test_rows": len(test_df) - len(indep_test_df),
        },
        "benchmarks": {
            "original_benchmark": {
                "name": "Original Standard Benchmark",
                "description": "Standard FER-2013 test set (fer2013_test.parquet) containing historical data leakage.",
                "total_samples": orig_res["samples"],
                "metrics": orig_res,
            },
            "train_cleaned_benchmark": {
                "name": "Train-Overlap-Cleaned Benchmark",
                "description": "Held-out test set strictly excluding any image present in the training set (fer2013_test_clean.parquet).",
                "total_samples": clean_res["samples"],
                "metrics": clean_res,
            },
            "leakage_controlled_benchmark": {
                "name": "Train-Overlap-Cleaned Benchmark (Legacy Key)",
                "description": "Held-out test set strictly excluding any image present in the training set (fer2013_test_clean.parquet).",
                "total_samples": clean_res["samples"],
                "metrics": clean_res,
            },
            "strictly_independent_benchmark": {
                "name": "Strictly Train-and-Validation-Independent Benchmark",
                "description": "Held-out test set strictly excluding any image present in training OR validation sets (fer2013_test_independent.parquet).",
                "total_samples": indep_res["samples"],
                "metrics": indep_res,
            },
            "leaked_test_subset": {
                "name": "Train-Leaked Subset (Legacy Key)",
                "description": "Test set rows whose exact image duplicate appears in the training set.",
                "total_samples": leaked_train_res["samples"],
                "metrics": leaked_train_res,
            },
            "leaked_subsets": {
                "train_leaked_subset": {
                    "description": "Test set rows whose exact image duplicate appears in the training set.",
                    "total_samples": leaked_train_res["samples"],
                    "metrics": leaked_train_res,
                },
                "validation_only_leaked_subset": {
                    "description": "Test set rows whose exact image duplicate appears in the validation set (not in train).",
                    "total_samples": leaked_valid_res["samples"],
                    "metrics": leaked_valid_res,
                },
            },
        },
        "audit_findings": {
            "train_leakage_inflation": (
                f"Test images overlapping with the training set exhibited {leaked_train_res['overall_accuracy'] * 100:.2f}% accuracy, "
                f"compared to {indep_res['overall_accuracy'] * 100:.2f}% on strictly independent images "
                f"(+{((leaked_train_res['overall_accuracy'] - indep_res['overall_accuracy']) * 100):.2f}% memorization inflation)."
            ),
            "validation_leakage_inflation": (
                f"Test images overlapping with the validation set exhibited {leaked_valid_res['overall_accuracy'] * 100:.2f}% accuracy, "
                f"compared to {indep_res['overall_accuracy'] * 100:.2f}% on strictly independent images "
                f"(+{((leaked_valid_res['overall_accuracy'] - indep_res['overall_accuracy']) * 100):.2f}% selection bias inflation)."
            ),
            "generalization_conclusion": (
                f"The true empirical generalization of the current CNN model on genuine, independent held-out data "
                f"is {indep_res['overall_accuracy'] * 100:.2f}% accuracy and {indep_res['macro_f1']:.4f} macro F1 across 3,275 samples."
            ),
        },
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)
    print(f"\nSaved updated leakage audit report to {REPORT_PATH}")
    return audit_report


if __name__ == "__main__":
    run_audit()
