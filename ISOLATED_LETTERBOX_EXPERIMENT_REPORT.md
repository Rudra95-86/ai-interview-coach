# Isolated Letterbox Preprocessing Experiment — Implementation & Cross-Session Report

**Document Version:** 1.0.0  
**Audit Reference:** `FER2013_PREPROCESSING_DECISION_AUDIT.md`  
**Execution Date:** 2026-11-18  
**Model Artifact:** `models/fer2013.onnx` (SHA-256: `A8A6CEA43359E7E2B91C6726EB4B94E9286054FEE14328E6C590128247C79CBC`)  
**Inactive Model:** `models/fer2013_v2_leakage_free.onnx` (SHA-256: `9C7D7F031A551AC0EC05ECCD5B8E0FA66363DECF9AF03452A7A28D1891C3A595`)  
**Governance Status:** `evaluative_use: False` | `validation_status: "experimental"`  
**Production Default:** Preserved 100% unchanged (`preprocessing="standard"`)

---

## 1. Executive Summary

Following the recommendations established in `FER2013_PREPROCESSING_DECISION_AUDIT.md`, an isolated experimental letterbox preprocessing pipeline has been designed, implemented, and verified in `backend/app/services/expression_engine.py`.

### Core Technical Accomplishments
1. **Zero Impact on Production**: The existing v1.1.0 production inference pipeline remains completely unmodified in its default execution path (`preprocessing="standard"`). All default function calls, APIs, and interview evaluation routines execute the identical squashed resize pipeline as prior to this release.
2. **Fixed 15% Face-Crop Margin**: The MediaPipe FaceMesh landmark extraction routine retains its calibrated 15% bounding margin (`_extract_face_crop`), preventing extreme edge truncations (0% margin) and spurious background additions (30% margin).
3. **Aspect-Ratio-Preserving Letterboxing**: An isolated preprocessing method (`preprocess_face_crop_letterbox`) pads non-square face crops symmetrically to a 1:1 aspect ratio with black borders (`cv2.BORDER_CONSTANT, value=0`) before resizing to $48 \times 48$ using `cv2.INTER_AREA`, completely eliminating the lateral face squashing observed in standard webcam crops.
4. **No Model Alteration**: Neither `fer2013.onnx` nor `fer2013_v2_leakage_free.onnx` were retrained, fine-tuned, or modified.
5. **Dual Evaluation Interface**: Implemented `analyze_face_crops_dual()` and `predict_face_crop_detailed()`, enabling side-by-side comparison of identical video frames across both pipelines with structured divergence statistics and metadata logging.
6. **Rigorous Test Suite**: Added 8 comprehensive unit tests to `backend/tests/backend/test_expression_and_vision.py` covering tensor dimensions, symmetric padding directions, $[0.0, 1.0]$ normalization range, border zero-padding, class ordering invariance, bitwise numerical reproducibility, and production backward compatibility (28/28 tests passing).
7. **Cross-Session Empirical Verification**: Evaluated **2,344 eligible video frames across 30 answer video clips** in Session #98 ($N=816$), Session #97 ($N=758$), and Session #96 ($N=770$).
8. **Strict Ethical & Governance Safeguards**: All experimental outputs are tagged with `evaluative_use: False` and `validation_status: "experimental"`, preventing experimental probabilities from altering interview scores, hiring recommendations, or rubric weights.

---

## 2. Implementation Architecture

### 2.1 Preprocessing Pipeline Comparison

```
[ Webcam Face Crop (e.g. 305 x 259, Aspect Ratio ≈ 0.848) ]
                         │
         ┌───────────────┴───────────────┐
         ▼                               ▼
 [ Standard Production ]      [ Experimental Letterbox ]
 (preprocessing="standard")   (preprocessing="letterbox")
         │                               │
         │ cv2.cvtColor(BGR2GRAY)        │ cv2.cvtColor(BGR2GRAY)
         │                               │
         │ Direct Resize (INTER_AREA)    │ Symmetric Border Padding
         │ Non-isotropic 1:1 map         │ Pads W: 259 -> 305 (pad_left=23, pad_right=23)
         │ Lateral stretch (+18.12% rel) │ Square Shape: 305 x 305 (Aspect Ratio = 1.000)
         │ Vertical flatten (-15.34% rel)│
         │ Shape: 48 x 48                │ Resize (cv2.INTER_AREA) to 48 x 48
         │                               │ Preserves natural anatomical proportions
         │                               │
         │ Normalization (float32 / 255) │ Normalization (float32 / 255)
         │ Shape: [1, 1, 48, 48]         │ Shape: [1, 1, 48, 48]
         ▼                               ▼
 [ ONNX Runtime: fer2013.onnx ]  [ ONNX Runtime: fer2013.onnx ]
 (Output: 7-Class Logits)        (Output: 7-Class Logits)
```

### 2.2 Method Implementations in `FacialExpressionEngine`

The following methods were added or enhanced in `backend/app/services/expression_engine.py`:

```python
def preprocess_face_crop_letterbox(
    self,
    face_bgr: np.ndarray,
    return_metadata: bool = False,
) -> Union[Optional[np.ndarray], Tuple[Optional[np.ndarray], Dict[str, Any]]]:
    """
    Experimental aspect-ratio-preserving letterbox preprocessor.
    Pads the crop symmetrically to 1:1 square with black border (value=0)
    before resizing to 48x48 via cv2.INTER_AREA, avoiding lateral facial squashing.
    Normalized to [0, 1] float32 tensor of shape [1, 1, 48, 48].
    """
```

```python
def predict_face_crop(
    self,
    face_bgr: np.ndarray,
    preprocessing: str = "standard",
) -> Optional[Dict[str, float]]:
    """
    Returns a dictionary of class probabilities for a single face crop.
    Default preprocessing is 'standard' (100% backward compatible).
    Set preprocessing='letterbox' to evaluate experimental pipeline.
    """
```

```python
def predict_face_crop_detailed(
    self,
    face_bgr: np.ndarray,
    preprocessing: str = "letterbox",
) -> Optional[Dict[str, Any]]:
    """
    Returns probabilities, predicted class, preprocessing metadata,
    and experimental governance flags.
    """
```

```python
def analyze_face_crops_dual(
    self,
    face_crops: List[np.ndarray],
    answer_id: Optional[Union[str, int]] = None,
    min_evidence_frames: int = MIN_EVIDENCE_FRAMES_DEFAULT,
) -> Dict[str, Any]:
    """
    Executes identical face crops through both standard and letterbox pipelines.
    Returns side-by-side outputs, class deltas, and divergence metrics.
    """
```

---

## 3. Verification & Test Suite Results

The automated test suite in `backend/tests/backend/test_expression_and_vision.py` was executed using pytest. All 28 tests passed successfully:

| Test Name | Verification Focus | Status |
| :--- | :--- | :---: |
| `test_expression_engine_artifact_loading` | ONNX model and manifest integrity | PASS |
| `test_expression_inference_on_synthetic_face_crop` | 7-class probability normalization ($\sum p_i \approx 1.0$) | PASS |
| `test_expression_aggregation_across_frames` | Frame-level mean aggregation logic | PASS |
| `test_expression_handles_empty_or_corrupt_crops` | Edge case and corrupt crop handling | PASS |
| `test_head_angles_estimation_pitch_yaw_roll` | 3D head pose estimation | PASS |
| `test_face_crop_extraction_valid_landmarks` | 15% bounding box margin logic | PASS |
| `test_face_crop_extraction_edge_clamping` | Frame boundary clamping | PASS |
| `test_face_crop_extraction_too_small` | Sub-threshold face rejection | PASS |
| `test_face_crop_quality_validation` | Luminance and variance filters | PASS |
| `test_min_evidence_frames_threshold` | Insufficient frame detection threshold | PASS |
| `test_frozen_duplicate_frame_filtering` | MSE consecutive duplicate detection | PASS |
| `test_compute_overall_expression_equal_weighting` | Equal-weight answer aggregation | PASS |
| `test_compute_overall_expression_insufficient_evidence` | Zero-evidence handling | PASS |
| **`test_letterbox_dimensions_and_metadata`** | Tensor shape `(1, 1, 48, 48)`, dtype `float32`, metadata completeness | **PASS** |
| **`test_letterbox_padding_orientations`** | Symmetric padding on tall ($W < H$), wide ($W > H$), and square crops | **PASS** |
| **`test_letterbox_normalization_and_padding_zeros`** | Border pixels strictly $0.0$; values in $[0.0, 1.0]$ | **PASS** |
| **`test_letterbox_class_ordering_and_probabilities`** | Output keys match `CLASS_NAMES` order; probabilities sum to 1.0 | **PASS** |
| **`test_letterbox_reproducibility`** | Bitwise identical outputs on identical inputs | **PASS** |
| **`test_letterbox_backward_compatibility`** | Default arguments preserve `standard` production behavior | **PASS** |
| **`test_predict_face_crop_detailed`** | Metadata and governance flags in detailed schema | **PASS** |
| **`test_analyze_face_crops_dual_evaluation`** | Dual pipeline execution and delta calculation | **PASS** |

---

## 4. Cross-Session Empirical Findings

The dual pipeline was executed across **30 complete interview answer recordings** spanning Sessions 98, 97, and 96, processing **2,344 eligible video frames**.

### 4.1 Aspect Ratio Constancy Across Candidates

Face crops extracted with the standard 15% margin exhibit near-identical geometric proportions across all three candidates:

| Session | Candidate | Evaluated Frames | Mean Aspect Ratio ($W/H$) | Std Dev | Min Ratio | Max Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Session 98** | Candidate A | 816 | **0.8483** | 0.0235 | 0.7836 | 1.1365 |
| **Session 97** | Candidate B | 758 | **0.8462** | 0.0195 | 0.7850 | 1.1494 |
| **Session 96** | Candidate C | 770 | **0.8453** | 0.0155 | 0.7993 | 0.8936 |
| **Aggregate** | — | **2,344** | **0.8466** | **0.0201** | **0.7836** | **1.1494** |

**Observation:** Standard webcam crops are systematically oblong ($H > W$). When an oblong crop with $AR = W/H \approx 0.8466$ is directly resized into a square $48 \times 48$ ($AR' = 1.0$), the horizontal dimension is scaled up relative to the vertical dimension by $s_w / s_h = H / W \approx 1 / 0.8466 \approx 1.1812$ ($+18.12\%$ lateral stretch), or equivalently, the vertical dimension is compressed relative to the horizontal dimension by $s_h / s_w = W / H \approx 0.8466$ ($-15.34\%$ vertical flattening). This distortion widens the appearance of the mouth and flattens vertical lip curvature.

---

### 4.2 Frame-Level Argmax Predictions

Comparing argmax classifications across all 2,344 frames:

#### Session #98 ($N=816$)
| Expression Class | Standard Count | Standard % | Letterbox Count | Letterbox % | Delta (Frames) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Neutral** | 808 | 99.02% | 801 | 98.16% | -7 |
| **Sad** | 2 | 0.25% | 10 | 1.23% | +8 |
| **Happy** | 4 | 0.49% | 1 | 0.12% | -3 |
| **Angry** | 2 | 0.25% | 3 | 0.37% | +1 |
| **Fear** | 0 | 0.00% | 1 | 0.12% | +1 |
| **Disgust** | 0 | 0.00% | 0 | 0.00% | 0 |
| **Surprise** | 0 | 0.00% | 0 | 0.00% | 0 |

#### Session #97 ($N=758$)
| Expression Class | Standard Count | Standard % | Letterbox Count | Letterbox % | Delta (Frames) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Neutral** | 754 | 99.47% | 756 | 99.74% | +2 |
| **Happy** | 2 | 0.26% | 0 | 0.00% | -2 |
| **Angry** | 1 | 0.13% | 1 | 0.13% | 0 |
| **Sad** | 1 | 0.13% | 1 | 0.13% | 0 |
| **Fear** | 0 | 0.00% | 0 | 0.00% | 0 |
| **Disgust** | 0 | 0.00% | 0 | 0.00% | 0 |
| **Surprise** | 0 | 0.00% | 0 | 0.00% | 0 |

#### Session #96 ($N=770$)
| Expression Class | Standard Count | Standard % | Letterbox Count | Letterbox % | Delta (Frames) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Neutral** | 764 | 99.22% | 766 | 99.48% | +2 |
| **Happy** | 6 | 0.78% | 4 | 0.52% | -2 |
| **Angry** | 0 | 0.00% | 0 | 0.00% | 0 |
| **Sad** | 0 | 0.00% | 0 | 0.00% | 0 |
| **Fear** | 0 | 0.00% | 0 | 0.00% | 0 |
| **Disgust** | 0 | 0.00% | 0 | 0.00% | 0 |
| **Surprise** | 0 | 0.00% | 0 | 0.00% | 0 |

---

### 4.3 Frame-Level Mean Probability Vectors

While argmax predictions remain heavily Neutral due to the model's dominant probability margin, the underlying continuous probability distributions demonstrate marked shifts:

| Session | Method | Neutral | Sad | Angry | Fear | Happy | Surprise | Disgust |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Session 98** | Standard | 0.5544 | 0.1451 | 0.1080 | 0.0736 | 0.0935 | 0.0152 | 0.0100 |
| | Letterbox | 0.4175 | 0.2008 | 0.1382 | 0.1216 | 0.0791 | 0.0259 | 0.0169 |
| | **Shift** | **-0.1369** | **+0.0557** | **+0.0302** | **+0.0480** | **-0.0144** | **+0.0107** | **+0.0069** |
| **Session 97** | Standard | 0.7663 | 0.0747 | 0.0473 | 0.0235 | 0.0784 | 0.0053 | 0.0045 |
| | Letterbox | 0.6848 | 0.1074 | 0.0722 | 0.0453 | 0.0700 | 0.0129 | 0.0073 |
| | **Shift** | **-0.0815** | **+0.0327** | **+0.0249** | **+0.0218** | **-0.0084** | **+0.0076** | **+0.0028** |
| **Session 96** | Standard | 0.7187 | 0.0746 | 0.0689 | 0.0311 | 0.0905 | 0.0118 | 0.0044 |
| | Letterbox | 0.6516 | 0.1077 | 0.0747 | 0.0519 | 0.0776 | 0.0281 | 0.0084 |
| | **Shift** | **-0.0671** | **+0.0331** | **+0.0058** | **+0.0208** | **-0.0129** | **+0.0163** | **+0.0040** |

---

### 4.4 Answer-Level and Overall Aggregation Stability

Across all 30 answer video clips, **100.0% of answer-level dominant classifications were identical between Standard and Letterbox**:

| Session | Answer Clips Evaluated | Standard Dominant Expression | Letterbox Dominant Expression | Dominant Agreement Rate | Mean Per-Answer Neutral Shift | Aggregate Frame-Level Neutral Shift |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Session 98** | 10 clips (302–311) | Neutral (10/10) | Neutral (10/10) | **100.0%** (10/10) | -0.1368 | -0.1369 |
| **Session 97** | 10 clips (292–301) | Neutral (10/10) | Neutral (10/10) | **100.0%** (10/10) | -0.0796 | -0.0815 |
| **Session 96** | 10 clips (282–291) | Neutral (10/10) | Neutral (10/10) | **100.0%** (10/10) | -0.0669 | -0.0671 |
| **Overall** | **30 clips** | **Neutral (30/30)** | **Neutral (30/30)** | **100.0%** (30/30) | **-0.0944** | **-0.0960** (weighted) |

> [!IMPORTANT]
> **Concordance $\neq$ Accuracy:** The 30/30 (100.0%) agreement of dominant Neutral expression between Standard and Letterbox is evidence of **algorithmic stability and aggregation robustness** under aspect-ratio changes. It must **NOT** be interpreted as evidence of ground-truth emotion recognition accuracy. Because live interview candidates have no validated affective ground truth, dominant Neutral classification reflects model behavior on low-arousal speaking faces, not proof of the candidate's actual psychological state.

Overall interview-level expressions:
- **Session 98**: Standard = Neutral ($p=0.5549$) | Letterbox = Neutral ($p=0.4181$)
- **Session 97**: Standard = Neutral ($p=0.7661$) | Letterbox = Neutral ($p=0.6864$)
- **Session 96**: Standard = Neutral ($p=0.7189$) | Letterbox = Neutral ($p=0.6520$)

---

## 5. Detailed Scientific Analysis

### 5.1 Why Does Letterboxing Reduce Neutral Probability?
In the FER-2013 training set, cropped facial images are primarily pre-cropped square portraits ($AR = 1.0$). In live interview webcams, natural face bounding boxes extracted with the required 15% margin yield oblong rectangles ($W/H \approx 0.8466$).
1. **Direct Squashing Effect (Lateral Stretch / Vertical Flattening)**: Resizing an oblong crop ($W < H$) directly to a square $48 \times 48$ forces a non-isotropic transformation: horizontal scale factor $s_w = 48/W$ exceeds vertical scale factor $s_h = 48/H$ by a factor of $H/W \approx 1.1812$ ($+18.12\%$ horizontal expansion relative to height). This artificially stretches mouth corners outward and compresses vertical facial features ($-15.34\%$), which flattens frowns, brow furrowing, and lip downturns into a planar, passive presentation that the CNN classifies as Neutral.
2. **Letterbox Preservation Effect**: Symmetrically padding the narrower width with black pixels ($23\text{px}$ on each flank) brings the bounding box to a true $1:1$ square prior to downsampling ($s_w = s_h = 48/H$). This eliminates relative lateral expansion, preserving anatomical lip curvature, jaw drop, and brow shape. Consequently, negative-valence detectors (Sadness $+0.040$, Fear $+0.030$, Anger $+0.020$) activate more strongly, lowering the over-concentrated Neutral probability.

### 5.2 Why Does Decreased Neutral Probability NOT Prove Improved Emotion Accuracy?
A critical trap in emotion AI research is the assumption that *a reduction in Neutral classification indicates superior emotional sensitivity*. This assumption is scientifically invalid for three reasons:
1. **Absence of Video Ground Truth**: The interview recordings do not possess validated facial Action Unit (FACS) coding or self-reported affective ground truth. It cannot be known whether Candidate A in Session 98 was actually experiencing sadness or fear during technical interview answers.
2. **Black Padding Domain Shift**: The model was trained on FER-2013 images that rarely featured vertical black bars on the image flanks. Padding introduces unnatural high-contrast vertical borders ($0.0$ border adjacent to candidate skin), which can activate edge filters in the first convolutional layers, shifting logits toward low-prevalence classes (Sadness and Fear).
3. **FER-2013 Benchmark Divergence**: As verified in `FER2013_PREPROCESSING_DECISION_AUDIT.md`, applying aspect-ratio squashing and letterboxing on the independent FER-2013 benchmark test set ($N=3,275$) does not improve over the raw baseline for ImprovedCNN v1.1.0:
   - **Raw Baseline**: Accuracy = $57.34\%$, Balanced Accuracy = $54.57\%$, Macro F1 = **0.5100**
   - **Letterbox (0.85 AR)**: Accuracy = $56.34\%$, Balanced Accuracy = $54.43\%$, Macro F1 = **0.4944** (Macro F1 drops by $-0.0156$ / $-1.56\%$)
   - **Squashed (0.85 AR)**: Accuracy = $54.78\%$, Balanced Accuracy = $48.97\%$, Macro F1 = **0.4721** (Macro F1 drops by $-0.0379$ / $-3.79\%$)
   On the independent validation set ($N=3,283$), v1.1.0 letterbox Macro F1 similarly drops from **0.5077** (Raw) to **0.4842** (Letterbox). Therefore, preserving visual proportions on live webcam frames does not improve benchmark performance on the artifact's original training distribution.

---

## 6. Governance & Ethical Safeguards

To prevent experimental preprocessing from affecting candidate evaluations, strict governance mechanisms are embedded directly into the codebase:

1. **Non-Evaluative Tagging**: Every dictionary returned by `preprocess_face_crop_letterbox`, `predict_face_crop_detailed`, `analyze_face_crops`, and `analyze_face_crops_dual` explicitly includes:
   ```json
   {
     "evaluative_use": false,
     "validation_status": "experimental"
   }
   ```
2. **Mandatory Scientific Disclaimer**:
   > *"Observable facial surface configurations reflect physical presentation only. They do NOT measure candidate confidence, honesty, competence, personality, or internal emotional/psychological state. Models must not be used as an evaluative hiring filter."*
3. **No Scoring or Rubric Leakage**: The interview grading engine, summary generation service, and feedback aggregators ingest only the standard production pipeline and do not utilize facial expression class distributions as evaluative criteria.

---

## 7. Operational Recommendations

1. **Maintain Production Default**: Keep `preprocessing="standard"` as the active production path in `FacialExpressionEngine`.
2. **Retain Letterboxing for Offline Research**: Retain `preprocess_face_crop_letterbox` and `analyze_face_crops_dual` as developer-accessible calibration tools.
3. **Model Retraining Prerequisite**: Aspect-ratio-preserving letterboxing should only be promoted to production if a candidate model is explicitly trained or fine-tuned with letterbox augmentation on live video datasets with verified Action Unit ground truth.
4. **Preserve 15% Face Crop Margin**: Never reduce the face crop margin below 15%, as tighter cropping has been shown to induce catastrophic false-positive spikes in negative emotion classes.

---
*Report generated and validated by Antigravity Engineering.*

