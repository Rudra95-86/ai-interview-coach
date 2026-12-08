# Model Evaluation, Baselines & ML Reliability Audit

This document details the rigorous evaluation methodology, empirical benchmark reproduction, dataset leakage audits, vision pipeline limitations, and governance gates across all machine learning components in the AI Interview Coach.

---

## 1. Facial Expression Recognition (EmotionCNN ONNX)

### Model Specification
- **Model Name**: `fer2013_emotion_cnn`
- **Architecture**: EmotionCNN (3-stage Conv-BN-ELU feature extractor with spatial dropout and dense classifier)
- **Input**: `[batch_size, 1, 48, 48]`, float32 normalized to `[0.0, 1.0]`
- **Output**: `[batch_size, 7]`, float32 logits
- **Model SHA-256**: `a8a6cea43359e7e2b91c6726eb4b94e9286054fee14328e6c590128247c79cbc`
- **Validation Status**: `experimental` (Ethical limitation: facial expression configuration measures surface morphology only and does NOT infer candidate competence, honesty, or psychological state).

### Verified Metrics on Designated Benchmark Test Set (N=3,589)
Evaluated directly using the exported ONNX model (`models/fer2013.onnx`) on `data/external/fer2013_test.parquet`:

- **Overall Accuracy**: **58.96%** (`0.5896`, 2,116 / 3,589 correct)
- **Balanced Accuracy**: **57.90%** (`0.5790`)
- **Macro Precision**: **0.5389**
- **Macro Recall**: **0.5790**
- **Macro F1 Score**: **0.5447**
- **Cross-Entropy Loss**: **1.0865**
- **Average Inference Latency**: ~3.1 ms / sample (CPU)
- **Baselines**: Majority class baseline: 24.49% (`0.2449`), Random baseline: 14.29% (`0.1429`)

### Confusion Matrix & Per-Class Breakdown

```
Predicted Class ->
True Class       Angry  Disgust   Fear   Happy    Sad  Surprise  Neutral | True Support (Row Sum)
-------------------------------------------------------------------------------------------------
Angry              245       19     33      23     85        19       67 | 491
Disgust              6       35      1       3      5         3        2 | 55
Fear                67       17    102      36    135       100       71 | 528
Happy               31        3     15     718     54        23       35 | 879
Sad                 67       13     33      42    309        12      118 | 594
Surprise            10        4     28      22     10       320       22 | 416
Neutral             43        7     17      42    118        12      387 | 626
-------------------------------------------------------------------------------------------------
Predicted Totals   469       98    229     886    716       489      702 | Total: 3589
```

#### Detailed Per-Class Metrics Table
| Emotion Class | Precision | Recall | F1 Score | True Support (Row Sum) | Predicted Count (Col Sum) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Angry** | 0.5224 | 0.4990 | 0.5104 | 491 | 469 |
| **Disgust** | 0.3571 | 0.6364 | 0.4575 | 55 | 98 |
| **Fear** | 0.4454 | 0.1932 | 0.2695 | 528 | 229 |
| **Happy** | 0.8104 | 0.8168 | 0.8136 | 879 | 886 |
| **Sad** | 0.4316 | 0.5202 | 0.4718 | 594 | 716 |
| **Surprise** | 0.6544 | 0.7692 | 0.7072 | 416 | 489 |
| **Neutral** | 0.5513 | 0.6182 | 0.5828 | 626 | 702 |

*Consistency Verification*:
- Row sums equal true class supports: `[491, 55, 528, 879, 594, 416, 626]`
- Column sums equal predicted totals: `[469, 98, 229, 886, 716, 489, 702]`
- Matrix trace equals correct predictions: `245 + 35 + 102 + 718 + 309 + 320 + 387 = 2,116`

---

## 2. FER-2013 Dataset Overlap & Final Independence Audit

### 2.1 Cryptographic Duplicate Reproduction (SHA-256)
A systematic cryptographic hash analysis of all 35,887 images across the training, validation, and test splits revealed widespread historical data leakage in the standard FER-2013 partition:

- **Total Rows**: 35,887 (28,709 train, 3,589 validation, 3,589 test)
- **Total Unique Image Groups**: 34,034
- **Hashes with Internal/External Duplicates**: 1,516
- **Internal Duplicate Rows**:
  - Train: 1,236 duplicate rows
  - Validation: 26 duplicate rows
  - Test: 17 duplicate rows
- **Cross-Split Duplication**:
  - **Train-Validation Overlap**: 270 unique image hashes (affecting 280 validation rows and 317 train rows)
  - **Train-Test Overlap**: 278 unique image hashes (affecting 288 test rows and 322 train rows)
  - **Validation-Test Overlap**: 43 unique image hashes (affecting 44 test rows and 43 valid rows)
  - **Three-Way Overlap (Train + Valid + Test)**: 17 unique image hashes
  - **Validation-Test Only Overlap (Valid + Test, Not in Train)**: 26 unique image hashes (affecting 26 test rows)
  - **Total Cross-Split Hashes**: 557
  - **Conflicting Label Hashes**: 57 image hashes assigned different emotion labels across duplicate rows

### 2.2 Perceptual Hash (dhash 8x8) Investigation
Analysis of perceptual difference hashing revealed 42 match pairs between test and train that possess different cryptographic SHA-256 hashes:
- **Near-Identical Images (MSE < 25.0)**: 22 pairs (e.g. min MSE = 0.13, max pixel diff = 1, reflecting slight lossy compression artifacts or rounding of identical sources).
- **Distinct Faces (MSE $\ge$ 25.0)**: 20 pairs (MSE up to 2,349.75, max pixel diff up to 179, reflecting accidental hash collisions between distinct individuals who share coarse illumination patterns).
- **Audit Conclusion**: Blindly deduplicating on perceptual hash collisions alone would discard distinct individuals. Exact SHA-256 pixel hashing accurately isolates genuine cross-split duplicate instances.

### 2.3 Construction of Strictly Independent Partitions
To ensure the final test set shares no data with training OR validation (which was used for checkpoint selection), three benchmarks are formally established and maintained separately:

1. **Original Standard Benchmark** (`fer2013_test.parquet`, $N=3,589$): The historical baseline.
2. **Train-Overlap-Cleaned Benchmark** (`fer2013_test_clean.parquet`, $N=3,301$): Excludes all 288 rows identical to training images.
3. **Strictly Train-and-Validation-Independent Benchmark** (`fer2013_test_independent.parquet`, $N=3,275$): Excludes all 288 train-leaked rows AND all 26 validation-leaked rows ($3,589 - 314 = 3,275$).

### 2.4 Three Separate Benchmark Disclosures

| Evaluation Metric | 1. Original Benchmark (N=3,589) | 2. Train-Cleaned Benchmark (N=3,301) | 3. Strictly Independent Benchmark (N=3,275) | Leaked Subset: Train (N=288) | Leaked Subset: Valid-Only (N=26) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Partition Exclusions** | None (Historical FER-2013) | Train duplicates excluded | Train & Valid duplicates excluded | Only train duplicates | Only valid duplicates |
| **Overall Accuracy** | **58.96%** | **57.44%** | **57.34%** | **76.39%** | **69.23%** |
| **Balanced Accuracy** | **57.90%** | **54.76%** | **54.57%** | **75.38%** | **61.43%** |
| **Macro F1 Score** | **0.5447** | **0.5122** | **0.5100** | **0.7205** | **0.6175** |
| **Macro Precision** | 0.5389 | 0.5074 | 0.5053 | 0.7105 | 0.6558 |
| **Macro Recall** | 0.5790 | 0.5476 | 0.5457 | 0.7538 | 0.6143 |
| **Cross-Entropy Loss** | 1.0865 | 1.1227 | 1.1243 | 0.6721 | 1.1017 |

#### Strictly Independent Benchmark (N=3,275) Per-Class Metrics Table
| Emotion Class | Precision | Recall | F1 Score | True Support (Row Sum) | Predicted Count (Col Sum) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Angry** | 0.5023 | 0.4867 | 0.4944 | 452 | 438 |
| **Disgust** | 0.2436 | 0.5000 | 0.3276 | 38 | 78 |
| **Fear** | 0.4250 | 0.1771 | 0.2500 | 480 | 200 |
| **Happy** | 0.8132 | 0.8132 | 0.8132 | 846 | 846 |
| **Sad** | 0.4296 | 0.5148 | 0.4684 | 575 | 689 |
| **Surprise** | 0.5782 | 0.7188 | 0.6409 | 288 | 358 |
| **Neutral** | 0.5450 | 0.6091 | 0.5753 | 596 | 666 |

*Independence Verification*:
- Row sums equal true class supports: `[452, 38, 480, 846, 575, 288, 596]` (Sum = 3,275)
- Column sums equal predicted totals: `[438, 78, 200, 846, 689, 358, 666]` (Sum = 3,275)
- Diagonal trace equals correct predictions: `220 + 19 + 85 + 688 + 296 + 207 + 363 = 1,878`
- Overall Accuracy: `1,878 / 3,275 = 0.573435...` $\rightarrow$ `57.34%`
- Class representation is preserved across all 7 emotions.

> [!IMPORTANT]
> **Data Leakage & Selection Bias Finding**:
> - Train-leaked test samples achieved **76.39% accuracy** (+19.05% above independent generalization).
> - Validation-leaked test samples achieved **69.23% accuracy** (+11.89% above independent generalization due to checkpoint selection bias).
> - True independent generalization on strictly unseen images is **57.34% accuracy** (0.5100 macro F1).

---

## 3. OpenCV & MediaPipe Vision Pipeline Validation

The vision pipeline estimates face visibility, bounding-box crops, 3D head-pose Euler angles (pitch, yaw, roll via solvePnP RQDecomp3x3), iris gaze alignment proxy, and frame illumination quality.

### Controlled Synthetic & Edge-Case Validation (10 Conditions)
All 10 controlled tests pass with deterministic boundaries:

1. **Centered Frontal Presentation**: Yaw, pitch, and roll all within ±1.0° of 0.0°.
2. **Yaw Rotation (+20° Right)**: Detected yaw matches ground truth (19.98° detected, error < 1.0°).
3. **Pitch Rotation (+15° Down)**: Detected pitch matches ground truth (14.99° detected, error < 1.0°).
4. **Roll Tilt (+15° Down)**: Detected pitch matches ground truth (14.99° detected, error < 1.0°).
4. **Roll Tilt (+15° Shoulder Tilt)**: Detected roll matches ground truth (15.01° detected, error < 1.0°).
5. **Iris Gaze Proxy**: Iris horizontal ratio within [0.3, 0.7] for centered gaze. Explicitly labeled as a physical camera gaze proxy, not cognitive eye contact.
6. **Face Crop Extraction**: Extracts bounding box with 15% safety margin.
7. **Underexposed Lighting Check**: Correctly detects mean luminance < 25.0 and flags underexposure.
8. **Overexposed Lighting Check**: Correctly detects mean luminance > 235.0 and flags blowout.
9. **Multiple Faces Handling**: Correctly detects secondary background faces and marks `quality_status=degraded`.
10. **Corrupt Container Handling**: Gracefully returns `status=unavailable` on undecodable containers without crashing.

### Real-World Vision Validation: Protocol & Status
- **Validation Protocol**: Documented in [`docs/ml/REAL_WORLD_VISION_VALIDATION_PROTOCOL.md`](REAL_WORLD_VISION_VALIDATION_PROTOCOL.md).
- **Current Status**: **`PENDING`**
- **Limitation**: Controlled 3D projection checks verify geometric mathematics and error boundaries, but empirical in-the-wild video recordings with ground-truth 3D head trackers and calibrated gaze targets are not yet collected. Real-world validation remains pending empirical data collection; results are never fabricated.

---

## 4. Random Forest Scoring Model Governance

### Governance Status
- **Validation Status**: **`production_validation_blocked_pending_human_ratings`**
- **Feature Provenance**: `synthetic`
- **Target Provenance**: `synthetic_heuristics`
- **Synthetic Flag**: `true`
- **Is Heuristic Imitation**: `true`

### Strict Runtime Enforcement
1. **Model Gating**: The scoring service (`PerformanceScoringEngine`) loads the manifest and validates provenance. Because targets originate from synthetic heuristics rather than human interview ratings, `scorer.available` is strictly `False`.
2. **Fallback Mechanism**: Candidate scoring uses transparent transcript-derived rubric heuristics (Substance & Reasoning 35%, Relevance 25%, Supporting Detail 25%, Clarity 15%). The Random Forest model is never reported as used unless its prediction determines the score.
3. **Ensemble Spread vs. Candidate Confidence**: The Random Forest estimator produces an ensemble tree spread (`method: ensemble_tree_spread`). This interval reflects variance across individual decision trees in the ensemble; it is NOT an empirically calibrated prediction interval and must NEVER be presented to candidates as an assessment of human confidence.
4. **Manifest Inviolability**: Manifest metadata must never be modified simply to circumvent the governance gate.

---

## 5. Summary of Automated Verification Commands

| Command | Purpose | Expected Outcome |
| :--- | :--- | :--- |
| `python backend/scripts/evaluate_expression_model.py` | Full ONNX evaluation on standard FER-2013 test set | Recomputes 58.96% acc, 0.5447 F1, updates manifest & report |
| `python backend/scripts/evaluate_fer_leakage.py` | Full duplicate reproduction & 3 separate benchmarks | Produces 58.96%, 57.44%, and 57.34% benchmarks |
| `python backend/scripts/evaluate_vision_pipeline.py` | Vision pipeline validation & real-world check | 10 passed synthetic tests, reports real-world pending |
| `pytest backend/tests/backend` | Comprehensive test suite | All passed, 0 failed |
| `npm run build` (in `frontend/`) | Frontend production build | Zero TypeScript errors, bundle emitted |
