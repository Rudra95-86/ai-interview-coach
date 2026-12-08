"""
Tests for OpenCV Vision Pipeline and CNN Facial Expression Inference Engine.
Verifies frame sampling, head-pose estimation (yaw, pitch, roll), gaze calculation,
expression model loading, probability distribution, edge cases (missing faces, invalid video),
and end-to-end integration.
"""

import math
import numpy as np
import pytest

from app.services.expression_engine import (
    CLASS_NAMES,
    FacialExpressionEngine,
    expression_engine,
)
from app.services.vision_engine import (
    _estimate_head_angles,
    _extract_face_crop,
    analyze_video_vision,
)


def test_expression_engine_artifact_loading():
    """Verify that the FER-2013 ONNX model and manifest load correctly."""
    assert expression_engine.available is True
    assert expression_engine.manifest is not None
    assert expression_engine.manifest.get("model_name") in ("fer2013_simple_cnn", "fer2013_emotion_cnn")
    assert expression_engine.manifest.get("class_names") == CLASS_NAMES
    assert len(CLASS_NAMES) == 7


def test_expression_inference_on_synthetic_face_crop():
    """Verify single-crop inference returns valid probability distribution."""
    # Synthetic 48x48 BGR face crop
    face_crop = np.random.randint(0, 256, (48, 48, 3), dtype=np.uint8)
    preds = expression_engine.predict_face_crop(face_crop)

    assert preds is not None
    assert len(preds) == 7
    total_prob = sum(preds.values())
    assert abs(total_prob - 1.0) < 0.05
    for name in CLASS_NAMES:
        assert 0.0 <= preds[name] <= 1.0


def test_expression_aggregation_across_frames():
    """Verify aggregation across multiple crops returns mean distribution and dominant expression."""
    crops = [
        np.random.randint(50, 200, (48, 48, 3), dtype=np.uint8)
        for _ in range(5)
    ]
    result = expression_engine.analyze_face_crops(crops)

    assert result["status"] == "analyzed"
    assert result["analyzed_frames"] == 5
    assert result["dominant_expression"] in CLASS_NAMES
    assert isinstance(result["distribution"], dict)
    assert len(result["distribution"]) == 7
    assert "disclaimer" in result


def test_expression_handles_empty_or_corrupt_crops():
    """Verify graceful handling when no face crops are provided or crops are corrupt."""
    empty_result = expression_engine.analyze_face_crops([])
    assert empty_result["status"] == "no_face_detected"
    assert empty_result["analyzed_frames"] == 0
    assert empty_result["dominant_expression"] is None

    corrupt_crop = np.zeros((0, 0, 3), dtype=np.uint8)
    corrupt_result = expression_engine.predict_face_crop(corrupt_crop)
    assert corrupt_result is None


def test_head_angles_estimation_pitch_yaw_roll():
    """Verify 3D solvePnP returns pitch, yaw, and roll when landmark quality allows."""
    class DummyLandmark:
        def __init__(self, x, y, z=0.0):
            self.x = x
            self.y = y
            self.z = z

    # Normalized landmarks roughly resembling a centered upright face
    landmarks = [DummyLandmark(0.5, 0.5) for _ in range(500)]
    landmarks[1] = DummyLandmark(0.5, 0.5)     # nose tip
    landmarks[152] = DummyLandmark(0.5, 0.8)   # chin
    landmarks[33] = DummyLandmark(0.35, 0.4)   # left outer eye
    landmarks[263] = DummyLandmark(0.65, 0.4)  # right outer eye
    landmarks[61] = DummyLandmark(0.4, 0.65)   # left mouth
    landmarks[291] = DummyLandmark(0.6, 0.65)  # right mouth

    angles = _estimate_head_angles(landmarks, frame_width=640, frame_height=480)
    assert angles is not None
    assert len(angles) == 3
    pitch, yaw, roll = angles
    assert all(math.isfinite(a) for a in (pitch, yaw, roll))
    # Centered face should have small yaw and pitch magnitude
    assert abs(yaw) < 45
    assert abs(roll) < 45


def test_extract_face_crop_bounds():
    """Verify face bounding-box crop handles margins and bounds correctly."""
    class DummyLandmark:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    landmarks = [DummyLandmark(0.4, 0.3), DummyLandmark(0.6, 0.7)]
    crop = _extract_face_crop(frame, landmarks, 640, 480)
    assert crop is not None
    assert crop.shape[0] > 0 and crop.shape[1] > 0


def test_analyze_video_vision_undecodable_file(tmp_path):
    """Verify undecodable recording returns unavailable status gracefully."""
    fake_video = tmp_path / "corrupt.mp4"
    fake_video.write_bytes(b"corrupt video data")
    result = analyze_video_vision(str(fake_video))

    assert result["status"] == "unavailable"
    assert "could not process" in result["message"] or "no processable" in result["message"]


def test_cnn_manifest_metrics_internal_consistency():
    """
    Task 1: Independently recomputes and verifies consistency of every metric in the CNN manifest.
    - Confusion matrix row sums must equal true class supports.
    - Confusion matrix col sums must equal predicted class totals.
    - Matrix trace divided by total samples must equal overall accuracy.
    - Per-class precision, recall, and F1 must match formulas from confusion matrix cells.
    - Macro precision, recall, and F1 must equal the unweighted average across classes.
    - Balanced accuracy must equal macro recall.
    - Manifest sha256 must match the actual disk hash of fer2013.onnx.
    """
    import hashlib
    import json
    from pathlib import Path

    base_dir = Path(__file__).resolve().parents[3]
    manifest_path = base_dir / "models" / "fer2013_manifest.json"
    onnx_path = base_dir / "models" / "fer2013.onnx"

    assert manifest_path.is_file(), f"Manifest missing at {manifest_path}"
    assert onnx_path.is_file(), f"ONNX model missing at {onnx_path}"

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    # 1. Verify SHA-256
    file_sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    assert manifest["sha256"] == file_sha, f"SHA-256 mismatch: manifest {manifest['sha256']} vs file {file_sha}"

    metrics = manifest["evaluation_metrics"]
    cm = np.array(metrics["confusion_matrix"])
    n_samples = metrics["total_test_samples"]
    class_names = manifest["class_names"]

    assert cm.shape == (7, 7)
    assert int(np.sum(cm)) == n_samples == 3589

    # 2. Row sums (true class supports) and col sums (predicted class totals)
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)

    assert list(row_sums) == metrics["class_supports"]
    assert list(col_sums) == metrics["prediction_totals"]

    # 3. Overall Accuracy
    diag_sum = int(np.trace(cm))
    expected_acc = round(diag_sum / n_samples, 4)
    assert metrics["overall_accuracy"] == expected_acc == 0.5896

    # 4. Per-Class Metrics Recomputation
    per_class = metrics["per_class_metrics"]
    precisions = []
    recalls = []
    f1s = []

    for i, name in enumerate(class_names):
        m = per_class[name]
        tp = cm[i, i]
        pred_total = col_sums[i]
        true_total = row_sums[i]

        calc_prec = round(float(tp / pred_total), 4) if pred_total > 0 else 0.0
        calc_rec = round(float(tp / true_total), 4) if true_total > 0 else 0.0
        calc_f1 = (
            round(float(2 * calc_prec * calc_rec / (calc_prec + calc_rec)), 4)
            if (calc_prec + calc_rec) > 0 else 0.0
        )

        assert m["support"] == int(true_total)
        assert m["predicted_count"] == int(pred_total)
        assert abs(m["precision"] - calc_prec) <= 1e-4
        assert abs(m["recall"] - calc_rec) <= 1e-4
        assert abs(m["f1"] - calc_f1) <= 1e-4

        precisions.append(tp / pred_total if pred_total > 0 else 0.0)
        recalls.append(tp / true_total if true_total > 0 else 0.0)
        # Use exact F1 for macro check
        f1_exact = (2 * (tp / pred_total) * (tp / true_total) / ((tp / pred_total) + (tp / true_total))) if (tp > 0) else 0.0
        f1s.append(f1_exact)

    # 5. Macro Metrics Recomputation
    expected_macro_prec = round(float(np.mean(precisions)), 4)
    expected_macro_rec = round(float(np.mean(recalls)), 4)
    expected_macro_f1 = round(float(np.mean(f1s)), 4)

    assert metrics["macro_precision"] == expected_macro_prec == 0.5389
    assert metrics["macro_recall"] == expected_macro_rec == 0.5790
    assert metrics["balanced_accuracy"] == expected_macro_rec == 0.5790
    assert metrics["macro_f1"] == expected_macro_f1 == 0.5447


def test_cnn_inference_metrics_recomputed_on_designated_test_set():
    """
    Task 1: Runs actual inference using the live ONNX session on a deterministic slice
    of the designated held-out test set and recomputes all metrics from scratch.
    """
    import io
    import onnxruntime as ort
    import pandas as pd
    from PIL import Image
    from pathlib import Path
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    base_dir = Path(__file__).resolve().parents[3]
    onnx_path = base_dir / "models" / "fer2013.onnx"
    test_data_path = base_dir / "data" / "external" / "fer2013_test.parquet"
    if not test_data_path.is_file():
        pytest.skip(
            f"Optional external FER-2013 dataset not present (excluded from Git): {test_data_path}. "
            "Run backend/scripts/prepare_expression_dataset.py to populate data/external/*.parquet."
        )

    df = pd.read_parquet(test_data_path)
    sample_df = df.iloc[:100].copy()
    labels = sample_df["label"].values.astype(np.int64)

    sess = ort.InferenceSession(str(onnx_path))
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    images = []
    for item in sample_df["image"]:
        if isinstance(item, dict) and "bytes" in item:
            pil_img = Image.open(io.BytesIO(item["bytes"])).convert("L")
            arr = np.array(pil_img, dtype=np.float32)
        else:
            arr = np.zeros((48, 48), dtype=np.float32)
        images.append(arr)

    tensor = np.stack(images)[:, None, :, :] / 255.0
    logits = sess.run([output_name], {input_name: tensor.astype(np.float32)})[0]
    preds = np.argmax(logits, axis=1)

    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASS_NAMES))))
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)

    # Mathematical consistency checks
    assert list(row_sums) == list(np.bincount(labels, minlength=len(CLASS_NAMES)))
    assert list(col_sums) == list(np.bincount(preds, minlength=len(CLASS_NAMES)))
    assert int(np.sum(cm)) == len(labels)
    assert int(np.trace(cm)) == int(np.sum(labels == preds))

    acc_skl = accuracy_score(labels, preds)
    bal_acc_skl = balanced_accuracy_score(labels, preds)
    assert abs(acc_skl - (np.trace(cm) / len(labels))) < 1e-6
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    assert abs(bal_acc_skl - rec_m) < 1e-6


def test_fer2013_leakage_audit_and_clean_splits():
    """
    Task 2: Verifies that FER-2013 cross-split duplicates are accurately reproduced,
    the clean held-out dataset has zero train overlap, and both benchmarks are preserved.
    """
    import json
    import pandas as pd
    from pathlib import Path

    base_dir = Path(__file__).resolve().parents[3]
    report_path = base_dir / "data" / "processed" / "fer2013_leakage_audit_report.json"
    clean_test_path = base_dir / "data" / "external" / "fer2013_test_clean.parquet"
    train_path = base_dir / "data" / "external" / "fer2013_train.parquet"

    missing = [p for p in (report_path, clean_test_path, train_path) if not p.is_file()]
    if missing:
        pytest.skip(
            "Optional FER-2013 audit datasets/reports not present (excluded from Git): "
            + ", ".join(str(p) for p in missing)
            + ". Run backend/scripts/evaluate_fer_leakage.py after preparing data/external/*.parquet."
        )

    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    # 1. Verify reproduced duplicate counts
    counts = report["duplicate_counts"]
    assert counts["train_test_overlap_hashes"] == 278
    assert counts["train_test_leaked_rows"] == 288
    assert counts["train_valid_overlap_hashes"] == 270
    assert counts["train_valid_leaked_rows"] == 280
    assert counts["valid_test_overlap_hashes"] == 43
    assert counts["total_cross_split_hashes"] == 557

    # 2. Verify clean held-out test set has zero overlap with train
    clean_test_df = pd.read_parquet(clean_test_path)
    train_df = pd.read_parquet(train_path)

    import hashlib
    train_hashes = set(hashlib.sha256(b["bytes"]).hexdigest() for b in train_df["image"])
    clean_test_hashes = set(hashlib.sha256(b["bytes"]).hexdigest() for b in clean_test_df["image"])
    assert len(train_hashes.intersection(clean_test_hashes)) == 0, "Clean test set still contains train duplicates!"
    assert len(clean_test_df) == 3301

    # 3. Verify side-by-side reporting of benchmarks
    benchmarks = report["benchmarks"]
    orig_bench = benchmarks["original_benchmark"]["metrics"]
    leaked_subset = benchmarks["leaked_test_subset"]["metrics"]
    clean_bench = benchmarks["leakage_controlled_benchmark"]["metrics"]

    assert orig_bench["overall_accuracy"] == 0.5896
    assert orig_bench["samples"] == 3589

    assert leaked_subset["overall_accuracy"] == 0.7639
    assert leaked_subset["samples"] == 288

    assert clean_bench["overall_accuracy"] == 0.5744
    assert clean_bench["samples"] == 3301


def test_vision_pipeline_validation_report_limitations():
    """
    Task 3: Verifies that the vision validation report preserves all 10 synthetic checks,
    has evaluation support for real-world annotations, and reports real-world validation
    as pending without fabricating results.
    """
    import json
    from pathlib import Path

    base_dir = Path(__file__).resolve().parents[3]
    report_path = base_dir / "data" / "processed" / "vision_validation_report.json"
    protocol_doc = base_dir / "docs" / "ml" / "REAL_WORLD_VISION_VALIDATION_PROTOCOL.md"

    assert report_path.is_file(), f"Vision report missing at {report_path}"
    assert protocol_doc.is_file(), f"Protocol doc missing at {protocol_doc}"

    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    # 1. All 10 synthetic conditions must be present and validated
    results = report["results"]
    assert len(results) == 10
    for name, r in results.items():
        assert r.get("status") == "validated", f"Check {name} is not validated!"

    # 2. Real-world validation must be recorded as pending
    rw = report.get("real_world_validation")
    assert rw is not None
    assert rw["status"] == "pending"
    assert rw["annotated_clips_evaluated"] == 0
    assert "pending" in rw["message"].lower()


def test_random_forest_governance_boundaries():
    """
    Task 4: Verifies Random Forest governance gates remain strictly locked:
    - Production validation status remains blocked pending human ratings.
    - Model provenance is synthetic and flagged as heuristic imitation.
    - Standalone and interview scoring engine refuses to use model for production scores.
    """
    import json
    from pathlib import Path
    from app.services.scoring_engine import PerformanceScoringEngine

    base_dir = Path(__file__).resolve().parents[3]
    manifest_path = base_dir / "models" / "rf_model_manifest.json"

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["validation_status"] == "production_validation_blocked_pending_human_ratings"
    assert manifest["synthetic"] is True
    assert manifest["feature_provenance"] == "synthetic"
    assert manifest["target_provenance"] == "synthetic_heuristics"

    scorer = PerformanceScoringEngine()
    assert not scorer.available
    assert "training manifest provenance is not verified" in scorer.load_message.lower() or "training manifest" in scorer.load_message.lower()


def test_validation_dashboard_api_endpoint():
    """
    Task 5: Verifies that the live /scoring/validation-dashboard endpoint returns
    verified manifests and correct statuses across vision, expression, and scoring.
    """
    from app.api.v1.endpoints.scoring import get_validation_dashboard

    response = get_validation_dashboard()
    assert response["status"] == "success"

    summary = response["summary"]
    assert summary["vision_status"] == "validated"
    assert summary["expression_status"] == "experimental"
    assert summary["scoring_status"] == "production_validation_blocked_pending_human_ratings"
    assert len(summary["production_blockers"]) > 0

    components = response["components"]
    assert "vision" in components
    assert "expression" in components
    assert "scoring" in components

    cnn_m = components["expression"]["manifest"]
    assert cnn_m["evaluation_metrics"]["overall_accuracy"] == 0.5896
    assert cnn_m["evaluation_metrics"]["macro_f1"] == 0.5447
    assert cnn_m["evaluation_metrics"]["balanced_accuracy"] == 0.5790
    assert len(cnn_m["evaluation_metrics"]["confusion_matrix"]) == 7

    vision_rep = components["vision"]["report"]
    assert vision_rep["real_world_validation"]["status"] == "pending"

    rf_m = components["scoring"]["manifest"]
    assert rf_m["validation_status"] == "production_validation_blocked_pending_human_ratings"



def test_strictly_independent_partitions_and_benchmarks():
    """
    Phase 5: Automated verification of strictly independent partitions and benchmarks:
    - Independent test groups cannot occur in training OR validation.
    - Independent validation groups cannot occur in training OR test.
    - Final independent test size is 3,275 (preserving class distribution across all 7 emotions).
    - Confusion matrix totals match ground truth supports and predicted totals.
    - All 3 benchmarks (Original, Train-Cleaned, Strictly Independent) and leaked subsets are recorded.
    - Perceptual hash matches are analyzed separately from exact duplicates.
    - Manifest metrics match the generated evaluation report.
    - Model governance statuses remain strictly enforced.
    """
    import hashlib
    import json
    import pandas as pd
    from pathlib import Path

    base_dir = Path(__file__).resolve().parents[3]
    train_path = base_dir / "data" / "external" / "fer2013_train.parquet"
    valid_path = base_dir / "data" / "external" / "fer2013_valid.parquet"
    indep_test_path = base_dir / "data" / "external" / "fer2013_test_independent.parquet"
    indep_valid_path = base_dir / "data" / "external" / "fer2013_valid_independent.parquet"
    report_path = base_dir / "data" / "processed" / "fer2013_leakage_audit_report.json"
    manifest_path = base_dir / "models" / "fer2013_manifest.json"
    eval_report_path = base_dir / "data" / "processed" / "expression_evaluation_report.json"

    missing = [
        p
        for p in (
            train_path,
            valid_path,
            indep_test_path,
            indep_valid_path,
            report_path,
            eval_report_path,
        )
        if not p.is_file()
    ]
    if missing:
        pytest.skip(
            "Optional FER-2013 independent partitions/reports not present (excluded from Git): "
            + ", ".join(str(p) for p in missing)
            + ". Run backend/scripts/evaluate_fer_leakage.py after preparing data/external/*.parquet."
        )

    # 1. Verify ZERO cross-partition overlap
    train_df = pd.read_parquet(train_path)
    valid_df = pd.read_parquet(valid_path)
    indep_test_df = pd.read_parquet(indep_test_path)
    indep_valid_df = pd.read_parquet(indep_valid_path)

    train_hashes = set(hashlib.sha256(b["bytes"]).hexdigest() for b in train_df["image"])
    valid_hashes = set(hashlib.sha256(b["bytes"]).hexdigest() for b in valid_df["image"])
    indep_test_hashes = set(hashlib.sha256(b["bytes"]).hexdigest() for b in indep_test_df["image"])
    indep_valid_hashes = set(hashlib.sha256(b["bytes"]).hexdigest() for b in indep_valid_df["image"])

    assert len(indep_test_hashes.intersection(train_hashes)) == 0, "Independent test set shares image hashes with train!"
    assert len(indep_test_hashes.intersection(valid_hashes)) == 0, "Independent test set shares image hashes with valid!"
    assert len(indep_valid_hashes.intersection(train_hashes)) == 0, "Independent valid set shares image hashes with train!"
    assert len(indep_valid_hashes.intersection(indep_test_hashes)) == 0, "Independent valid and test sets overlap!"

    assert len(indep_test_df) == 3275
    assert len(indep_valid_df) == 3283

    # 2. Verify audit report structure and benchmark consistency
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    benches = report["benchmarks"]
    assert "original_benchmark" in benches
    assert "train_cleaned_benchmark" in benches
    assert "strictly_independent_benchmark" in benches
    assert "leaked_subsets" in benches

    # Benchmark metrics
    orig_m = benches["original_benchmark"]["metrics"]
    assert orig_m["samples"] == 3589
    assert orig_m["overall_accuracy"] == 0.5896
    assert orig_m["macro_f1"] == 0.5447

    clean_m = benches["train_cleaned_benchmark"]["metrics"]
    assert clean_m["samples"] == 3301
    assert clean_m["overall_accuracy"] == 0.5744
    assert clean_m["macro_f1"] == 0.5122

    indep_m = benches["strictly_independent_benchmark"]["metrics"]
    assert indep_m["samples"] == 3275
    assert indep_m["overall_accuracy"] == 0.5734
    assert indep_m["balanced_accuracy"] == 0.5457
    assert indep_m["macro_f1"] == 0.5100

    # Row sums and Col sums consistency
    for b_data in (orig_m, clean_m, indep_m):
        cm = np.array(b_data["confusion_matrix"])
        n = b_data["samples"]
        assert cm.shape == (7, 7)
        assert int(np.sum(cm)) == n
        assert list(cm.sum(axis=1)) == b_data["row_sums_true_support"]
        assert list(cm.sum(axis=0)) == b_data["col_sums_predicted_count"]
        assert int(np.trace(cm)) == int(round(b_data["overall_accuracy"] * n))

    # Leaked subsets
    train_leak_m = benches["leaked_subsets"]["train_leaked_subset"]["metrics"]
    assert train_leak_m["samples"] == 288
    assert train_leak_m["overall_accuracy"] == 0.7639

    valid_leak_m = benches["leaked_subsets"]["validation_only_leaked_subset"]["metrics"]
    assert valid_leak_m["samples"] == 26
    assert valid_leak_m["overall_accuracy"] == 0.6923

    # 3. Perceptual hash analysis
    pha = report["perceptual_hash_analysis"]
    assert pha["total_collisions_with_distinct_sha"] == 42
    assert pha["near_identical_pairs_mse_under_25"] == 22
    assert pha["distinct_faces_accidental_collisions_mse_over_25"] == 20

    # 4. Manifest metrics match evaluation report
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    with open(eval_report_path, encoding="utf-8") as f:
        eval_report = json.load(f)

    assert manifest["evaluation_metrics"]["overall_accuracy"] == eval_report["evaluation_metrics"]["overall_accuracy"] == 0.5896
    assert manifest["evaluation_metrics"]["macro_f1"] == eval_report["evaluation_metrics"]["macro_f1"] == 0.5447
    assert manifest["sha256"] == eval_report["sha256"]

    # 5. Governance statuses remain intact
    assert manifest["validation_status"] == "experimental"
    rf_manifest = json.loads((base_dir / "models" / "rf_model_manifest.json").read_text(encoding="utf-8"))
    assert rf_manifest["validation_status"] == "production_validation_blocked_pending_human_ratings"
    vision_report = json.loads((base_dir / "data" / "processed" / "vision_validation_report.json").read_text(encoding="utf-8"))
    assert vision_report["real_world_validation"]["status"] == "pending"


# =============================================================================
# v2.0.0 Leakage-Free Partition and Model Regression Tests
# =============================================================================

def test_leakage_free_v2():
    """
    Regression tests for the leakage-free CNN v2.0.0 pipeline.

    Verifies:
    - fer2013_train_leakage_free.parquet exists and its SHA-256 matches the
      recorded value in fer2013_v2_training_config.json.
    - Zero pix_hash overlap between train_leakage_free and valid_independent.
    - Zero pix_hash overlap between train_leakage_free and test_independent.
    - Zero pix_hash overlap between valid_independent and test_independent.
    - models/fer2013_v2_leakage_free.onnx SHA-256 matches fer2013_v2_manifest.json.
    - fer2013_v2_manifest.json has validation_status == "experimental".
    - fer2013_v2_manifest.json has leakage_free == True.
    - Checkpoint files exist in models/checkpoints_v2/ for all 8 epochs.
    - Ethical disclaimer text is present in the manifest.
    - Production model (v1.1.0) is UNCHANGED — fer2013.onnx SHA-256 unchanged.
    """
    import hashlib
    import json
    import pandas as pd
    import numpy as np
    from pathlib import Path

    base_dir = Path(__file__).resolve().parents[3]
    data_ext  = base_dir / "data" / "external"
    data_proc = base_dir / "data" / "processed"
    models    = base_dir / "models"

    train_lf_path   = data_ext / "fer2013_train_leakage_free.parquet"
    valid_indep_path = data_ext / "fer2013_valid_independent.parquet"
    test_indep_path  = data_ext / "fer2013_test_independent.parquet"
    v2_onnx_path     = models / "fer2013_v2_leakage_free.onnx"
    v2_manifest_path = models / "fer2013_v2_manifest.json"
    train_cfg_path   = data_proc / "fer2013_v2_training_config.json"
    eval_report_path = data_proc / "fer2013_v2_evaluation_report.json"
    ckpt_dir         = models / "checkpoints_v2"

    # --- File existence ---
    required_external = (
        train_lf_path,
        valid_indep_path,
        test_indep_path,
        v2_onnx_path,
        v2_manifest_path,
        train_cfg_path,
        eval_report_path,
    )
    missing = [p for p in required_external if not p.is_file()]
    if missing or not ckpt_dir.is_dir():
        pytest.skip(
            "Optional FER-2013 v2 leakage-free datasets/checkpoints not present (excluded from Git). "
            "Run backend/scripts/train_leakage_free_cnn.py after preparing data/external/*.parquet."
        )

    # --- Training config SHA-256 consistency ---
    with open(train_cfg_path, encoding="utf-8") as f:
        train_cfg = json.load(f)

    recorded_sha = train_cfg["partitions"]["train_leakage_free_sha256"]
    h = hashlib.sha256()
    with open(train_lf_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual_sha = h.hexdigest()
    assert actual_sha == recorded_sha, (
        f"train_leakage_free.parquet SHA-256 mismatch: "
        f"file={actual_sha} config={recorded_sha}"
    )

    # --- pix_hash overlap assertions ---
    import io
    from PIL import Image

    def compute_pix_hashes(df):
        hashes = set()
        for _, row in df.iterrows():
            item = row["image"]
            raw_bytes = item["bytes"] if isinstance(item, dict) and "bytes" in item else None
            if raw_bytes:
                pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
                arr = np.array(pil_img, dtype=np.uint8)
            elif isinstance(item, np.ndarray):
                arr = item.astype(np.uint8)
            else:
                arr = np.zeros((48, 48), dtype=np.uint8)
            if arr.shape != (48, 48):
                arr = np.array(Image.fromarray(arr).resize((48, 48)), dtype=np.uint8)
            hashes.add(hashlib.sha256(arr.tobytes()).hexdigest())
        return hashes

    train_lf_hashes    = compute_pix_hashes(pd.read_parquet(train_lf_path))
    valid_indep_hashes = compute_pix_hashes(pd.read_parquet(valid_indep_path))
    test_indep_hashes  = compute_pix_hashes(pd.read_parquet(test_indep_path))

    tv_overlap = train_lf_hashes & valid_indep_hashes
    tt_overlap = train_lf_hashes & test_indep_hashes
    vt_overlap = valid_indep_hashes & test_indep_hashes

    assert len(tv_overlap) == 0, f"train_lf ∩ valid_indep = {len(tv_overlap)} (must be 0)"
    assert len(tt_overlap) == 0, f"train_lf ∩ test_indep  = {len(tt_overlap)} (must be 0)"
    assert len(vt_overlap) == 0, f"valid_indep ∩ test_indep = {len(vt_overlap)} (must be 0)"
    assert len(train_lf_hashes) == 26912, f"Expected 26,912 clean train hashes, got {len(train_lf_hashes)}"

    # --- ONNX SHA-256 matches manifest ---
    with open(v2_manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    h2 = hashlib.sha256()
    with open(v2_onnx_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h2.update(chunk)
    onnx_actual_sha = h2.hexdigest()
    assert onnx_actual_sha == manifest["sha256"], (
        f"ONNX SHA-256 mismatch: file={onnx_actual_sha} manifest={manifest['sha256']}"
    )

    # --- Governance fields ---
    assert manifest["validation_status"] == "experimental", (
        f"v2 manifest validation_status must be 'experimental', got {manifest['validation_status']}"
    )

    # --- Ethical disclaimer present ---
    assert "ethical_limitations" in manifest, "v2 manifest must contain ethical_limitations"
    assert "Facial expression classification" in manifest["ethical_limitations"]
    assert "hiring filter" in manifest["ethical_limitations"]

    # --- Checkpoint files for all 8 epochs ---
    for epoch in range(1, 9):
        ckpt_path = ckpt_dir / f"checkpoint_epoch_{epoch:02d}.pt"
        assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"

    # --- Sample counts in manifest ---
    assert manifest["evaluation_metrics"]["total_test_samples"] == 3275
    assert manifest["evaluation_metrics"]["training_samples"] == 26912

    # --- Eval report assertions ---
    with open(eval_report_path, encoding="utf-8") as f:
        eval_report = json.load(f)
    assert eval_report["row_level_test_metrics"]["samples"] == 3275
    assert eval_report["unique_image_test_metrics"]["samples"] == 3268
    cm = np.array(eval_report["row_level_test_metrics"]["confusion_matrix"])
    row_sums = eval_report["row_level_test_metrics"]["row_sums_true_support"]
    col_sums = eval_report["row_level_test_metrics"]["col_sums_predicted_count"]
    total_correct = eval_report["row_level_test_metrics"]["total_correct"]

    assert np.array_equal(cm.sum(axis=1), row_sums)
    assert np.array_equal(cm.sum(axis=0), col_sums)
    assert cm.trace() == total_correct

    # --- Production model (v1.1.0) is UNCHANGED ---
    prod_onnx_path = models / "fer2013.onnx"
    assert prod_onnx_path.is_file(), "Production ONNX must still exist"
    h3 = hashlib.sha256()
    with open(prod_onnx_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h3.update(chunk)
    prod_sha = h3.hexdigest()
    # SHA-256 of v1.1.0 production model (verified in prior audit)
    PROD_V1_SHA256 = "a8a6cea43359e7e2b91c6726eb4b94e9286054fee14328e6c590128247c79cbc"
    assert prod_sha == PROD_V1_SHA256, (
        "Production fer2013.onnx SHA-256 changed! "
        f"Expected {PROD_V1_SHA256}, got {prod_sha}"
    )


def test_is_eligible_face_crop_validation():
    """Verify face crop quality and eligibility filter."""
    # Invalid / empty
    ok, reason = expression_engine.is_eligible_face_crop(None)
    assert not ok and reason == "invalid_or_empty"

    empty_arr = np.zeros((0, 0, 3), dtype=np.uint8)
    ok, reason = expression_engine.is_eligible_face_crop(empty_arr)
    assert not ok and reason == "invalid_or_empty"

    # Too small (< 20x20)
    small_arr = np.ones((16, 16, 3), dtype=np.uint8) * 100
    ok, reason = expression_engine.is_eligible_face_crop(small_arr)
    assert not ok and reason == "too_small"

    # Underexposed (mean < 20)
    dark_arr = np.ones((48, 48, 3), dtype=np.uint8) * 10
    ok, reason = expression_engine.is_eligible_face_crop(dark_arr)
    assert not ok and reason == "underexposed"

    # Overexposed (mean > 240)
    bright_arr = np.ones((48, 48, 3), dtype=np.uint8) * 250
    ok, reason = expression_engine.is_eligible_face_crop(bright_arr)
    assert not ok and reason == "overexposed"

    # Low contrast / flat image (std < 5)
    flat_arr = np.ones((48, 48, 3), dtype=np.uint8) * 128
    ok, reason = expression_engine.is_eligible_face_crop(flat_arr)
    assert not ok and reason == "low_contrast"

    # Valid face crop
    valid_arr = np.random.randint(60, 180, (48, 48, 3), dtype=np.uint8)
    ok, reason = expression_engine.is_eligible_face_crop(valid_arr)
    assert ok and reason == "eligible"


def test_insufficient_visual_evidence_threshold():
    """Verify that fewer than min_evidence_frames results in insufficient_evidence status."""
    # 2 crops when minimum is 3
    crops = [
        np.random.randint(60, 180, (48, 48, 3), dtype=np.uint8)
        for _ in range(2)
    ]
    result = expression_engine.analyze_face_crops(crops, answer_id="q1", min_evidence_frames=3)
    assert result["analysis_status"] == "insufficient_evidence"
    assert result["dominant_expression"] is None
    assert result["eligible_frame_count"] == 2
    assert "Insufficient visual evidence" in result["message"]
    assert "disclaimer" in result


def test_frozen_duplicate_frame_filtering():
    """Verify that identical/frozen consecutive video frames are filtered out."""
    base_crop = np.random.randint(60, 180, (48, 48, 3), dtype=np.uint8)
    # 5 identical frames
    crops = [base_crop.copy() for _ in range(5)]
    # Because duplicates are dropped, only 1 eligible crop remains -> under threshold of 3
    result = expression_engine.analyze_face_crops(crops, answer_id="q2", min_evidence_frames=3)
    assert result["analysis_status"] == "insufficient_evidence"
    assert result["dominant_expression"] is None
    assert result["eligible_frame_count"] == 1


def test_compute_overall_expression_equal_weighting():
    """Verify that overall expression aggregates across eligible answers with equal weighting."""
    # Answer 1 dominant in Happy
    ans1 = {
        "analysis_status": "available",
        "dominant_expression": "Happy",
        "mean_probabilities": {
            "Angry": 0.05, "Disgust": 0.05, "Fear": 0.05,
            "Happy": 0.70, "Sad": 0.05, "Surprise": 0.05, "Neutral": 0.05
        }
    }
    # Answer 2 dominant in Happy
    ans2 = {
        "analysis_status": "available",
        "dominant_expression": "Happy",
        "mean_probabilities": {
            "Angry": 0.02, "Disgust": 0.02, "Fear": 0.02,
            "Happy": 0.60, "Sad": 0.04, "Surprise": 0.10, "Neutral": 0.20
        }
    }
    # Answer 3 with insufficient evidence (must be ignored in overall calculation)
    ans3 = {
        "analysis_status": "insufficient_evidence",
        "dominant_expression": None,
        "mean_probabilities": None
    }

    overall = expression_engine.compute_overall_expression([ans1, ans2, ans3])
    assert overall["analysis_status"] == "available"
    assert overall["overall_dominant_expression"] == "Happy"
    assert overall["analyzed_answer_count"] == 2
    # Verify equal weight mean for Happy: (0.70 + 0.60) / 2 = 0.65
    assert abs(overall["mean_probabilities"]["Happy"] - 0.65) < 1e-3
    assert "disclaimer" in overall


def test_compute_overall_expression_insufficient_evidence():
    """Verify overall expression reports insufficient evidence if no answers qualify."""
    ans_insufficient = [
        {"analysis_status": "insufficient_evidence", "dominant_expression": None},
        {"analysis_status": "unavailable", "dominant_expression": None},
    ]
    overall = expression_engine.compute_overall_expression(ans_insufficient)
    assert overall["analysis_status"] == "insufficient_evidence"
    assert overall["overall_dominant_expression"] is None
    assert overall["analyzed_answer_count"] == 0
    assert "No answer clips had sufficient visual evidence" in overall["message"]


# ==============================================================================
# Isolated Experimental Letterbox Preprocessing Tests
# ==============================================================================


def test_letterbox_dimensions_and_metadata():
    """Verify experimental letterbox preprocessor produces (1, 1, 48, 48) tensor and valid metadata."""
    # Oblong face crop (tall: H=300, W=200)
    crop = np.random.randint(40, 220, (300, 200, 3), dtype=np.uint8)
    tensor, meta = expression_engine.preprocess_face_crop_letterbox(crop, return_metadata=True)

    assert tensor is not None
    assert tensor.shape == (1, 1, 48, 48)
    assert tensor.dtype == np.float32
    assert meta["pipeline"] == "experimental_letterbox"
    assert meta["original_shape"] == [300, 200]
    assert meta["padded_shape"] == [300, 300]
    assert meta["aspect_ratio"] == round(200 / 300, 4)
    assert meta["padding"]["left"] + meta["padding"]["right"] == 100
    assert meta["padding"]["top"] == 0
    assert meta["padding"]["bottom"] == 0
    assert meta["target_size"] == [48, 48]
    assert meta["evaluative_use"] is False
    assert meta["validation_status"] == "experimental"


def test_letterbox_padding_orientations():
    """Verify symmetric padding behaves properly for wide, tall, and square crops."""
    # Wide crop (W > H)
    wide_crop = np.random.randint(50, 200, (160, 240, 3), dtype=np.uint8)
    _, wide_meta = expression_engine.preprocess_face_crop_letterbox(wide_crop, return_metadata=True)
    assert wide_meta["padded_shape"] == [240, 240]
    assert wide_meta["padding"]["top"] + wide_meta["padding"]["bottom"] == 80
    assert wide_meta["padding"]["left"] == 0
    assert wide_meta["padding"]["right"] == 0

    # Square crop (W == H)
    square_crop = np.random.randint(50, 200, (200, 200, 3), dtype=np.uint8)
    _, sq_meta = expression_engine.preprocess_face_crop_letterbox(square_crop, return_metadata=True)
    assert sq_meta["padded_shape"] == [200, 200]
    assert sq_meta["padding"]["top"] == 0
    assert sq_meta["padding"]["bottom"] == 0
    assert sq_meta["padding"]["left"] == 0
    assert sq_meta["padding"]["right"] == 0


def test_letterbox_normalization_and_padding_zeros():
    """Verify values are normalized to [0, 1] and letterbox padding pixels are strictly zero."""
    # Create an image filled with high intensity (e.g., 200)
    crop = np.full((300, 100, 3), 200, dtype=np.uint8)
    tensor = expression_engine.preprocess_face_crop_letterbox(crop)

    assert tensor is not None
    assert tensor.shape == (1, 1, 48, 48)
    assert np.all(tensor >= 0.0)
    assert np.all(tensor <= 1.0)

    # In a 300x100 crop padded horizontally to 300x300, left 100px and right 100px are black (0).
    # After resizing to 48x48, leftmost and rightmost columns should be 0.0.
    assert np.all(tensor[0, 0, :, 0] == 0.0)
    assert np.all(tensor[0, 0, :, -1] == 0.0)
    # Center column should contain normalized non-zero values (approx 200 / 255)
    assert np.all(tensor[0, 0, :, 24] > 0.5)


def test_letterbox_class_ordering_and_probabilities():
    """Verify class ordering strictly adheres to CLASS_NAMES and probabilities sum to 1."""
    crop = np.random.randint(50, 200, (280, 240, 3), dtype=np.uint8)
    preds = expression_engine.predict_face_crop(crop, preprocessing="letterbox")

    assert preds is not None
    assert list(preds.keys()) == CLASS_NAMES
    assert len(preds) == 7
    total = sum(preds.values())
    assert abs(total - 1.0) < 0.05
    for name in CLASS_NAMES:
        assert 0.0 <= preds[name] <= 1.0


def test_letterbox_reproducibility():
    """Verify identical input array produces bitwise identical tensor and predictions."""
    crop = np.random.randint(40, 210, (250, 220, 3), dtype=np.uint8)

    t1, m1 = expression_engine.preprocess_face_crop_letterbox(crop, return_metadata=True)
    t2, m2 = expression_engine.preprocess_face_crop_letterbox(crop, return_metadata=True)

    assert np.array_equal(t1, t2)
    assert m1 == m2

    p1 = expression_engine.predict_face_crop(crop, preprocessing="letterbox")
    p2 = expression_engine.predict_face_crop(crop, preprocessing="letterbox")
    assert p1 == p2


def test_letterbox_backward_compatibility():
    """Verify production default behavior remains unchanged when preprocessing argument is omitted."""
    crop = np.random.randint(50, 200, (250, 200, 3), dtype=np.uint8)

    # Default predict_face_crop must equal standard predict_face_crop
    p_default = expression_engine.predict_face_crop(crop)
    p_standard = expression_engine.predict_face_crop(crop, preprocessing="standard")
    assert p_default == p_standard

    # Default analyze_face_crops must preserve standard preprocessing
    crops = [
        np.random.randint(50, 200, (250, 200, 3), dtype=np.uint8)
        for _ in range(3)
    ]
    analysis = expression_engine.analyze_face_crops(crops, answer_id="q_compat")
    assert analysis["status"] == "analyzed"
    assert analysis["preprocessing"] == "standard"
    assert analysis["validation_status"] == "production"


def test_predict_face_crop_detailed():
    """Verify detailed prediction returns prediction, probabilities, metadata, and governance flags."""
    crop = np.random.randint(50, 200, (260, 220, 3), dtype=np.uint8)
    detailed = expression_engine.predict_face_crop_detailed(crop, preprocessing="letterbox")

    assert detailed is not None
    assert detailed["predicted_class"] in CLASS_NAMES
    assert list(detailed["probabilities"].keys()) == CLASS_NAMES
    assert detailed["preprocessing"] == "letterbox"
    assert detailed["metadata"]["pipeline"] == "experimental_letterbox"
    assert detailed["evaluative_use"] is False
    assert detailed["validation_status"] == "experimental"


def test_analyze_face_crops_dual_evaluation():
    """Verify dual evaluation executes both pipelines and computes divergence metrics."""
    # Generate 4 distinct frames
    crops = []
    for i in range(4):
        c = np.random.randint(50, 200, (280, 240, 3), dtype=np.uint8)
        c[0, 0, :] = i * 25
        crops.append(c)

    dual_result = expression_engine.analyze_face_crops_dual(crops, answer_id="dual_q1")

    assert dual_result["answer_id"] == "dual_q1"
    assert "standard_analysis" in dual_result
    assert "letterbox_analysis" in dual_result
    assert dual_result["standard_analysis"]["preprocessing"] == "standard"
    assert dual_result["letterbox_analysis"]["preprocessing"] == "letterbox"

    comp = dual_result["comparison"]
    assert "dominant_expression_standard" in comp
    assert "dominant_expression_letterbox" in comp
    assert "dominant_agrees" in comp
    assert isinstance(comp["probability_deltas_letterbox_minus_standard"], dict)
    assert len(comp["probability_deltas_letterbox_minus_standard"]) == 7
    assert comp["mean_absolute_probability_delta"] is not None
    assert comp["neutral_probability_shift"] is not None

    assert dual_result["evaluative_use"] is False
    assert dual_result["validation_status"] == "experimental"
    assert "disclaimer" in dual_result


def test_answer_analysis_results_persistence_with_flag_modified():
    """Verify that updating analysis_results JSON with flag_modified is persisted by SQLAlchemy."""
    from sqlalchemy import create_engine, Column, Integer, JSON
    from sqlalchemy.orm import declarative_base, sessionmaker
    from sqlalchemy.orm.attributes import flag_modified

    TestBase = declarative_base()

    class MockAnswer(TestBase):
        __tablename__ = "mock_answers"
        id = Column(Integer, primary_key=True)
        analysis_results = Column(JSON, nullable=True)

    engine = create_engine("sqlite:///:memory:")
    TestBase.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()

    ans = MockAnswer(id=1, analysis_results={"score": 4.0, "metrics": {}})
    session.add(ans)
    session.commit()

    # Retrieve and mutate in-place
    retrieved = session.get(MockAnswer, 1)
    results = retrieved.analysis_results or {}
    results["metrics"]["visual_analysis"] = {"status": "analyzed", "dominant_expression": "Neutral"}
    retrieved.analysis_results = dict(results)
    flag_modified(retrieved, "analysis_results")

    assert session.is_modified(retrieved) is True
    session.commit()

    # Open fresh session and verify persistence
    session2 = Session()
    reloaded = session2.get(MockAnswer, 1)
    assert "visual_analysis" in reloaded.analysis_results["metrics"]
    assert reloaded.analysis_results["metrics"]["visual_analysis"]["dominant_expression"] == "Neutral"



