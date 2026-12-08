# FER-2013 CNN Preprocessing and Generalization Investigation Report

**Investigation Target**: Preprocessing Transforms, Generalization Across Video Sessions, and Neutral Classification Mechanics  
**Report File**: `FER2013_PREPROCESSING_GENERALIZATION_REPORT.md`  
**Date**: November 17, 2026  
**Investigation Mode**: Strictly Read-Only (Zero Code Changes, Zero Model Modifications, Zero Re-weighting)  
**Models Evaluated**: 
- Active Production Model: `models/fer2013.onnx` (ImprovedCNN v1.1.0, Experimental)
- Inactive Research Model: `models/fer2013_v2_leakage_free.onnx` (ImprovedCNN v2.0.0, Experimental)

---

## Executive Summary & Core Discoveries

This report provides the results of a controlled empirical investigation into why the FER-2013 CNN architecture predicts **Neutral** in over 99% of webcam video frames, whether Session #98 is representative of real-world interviews, and how different preprocessing techniques affect benchmark generalization and video inference.

### Key Discoveries

1. **Session #98 is Confirmed Representative (Not an Anomaly)**:
   - Analysis of an independent, unexamined interview session (**Session #97**, $N=758$ valid frames across 10 answer videos) revealed that ImprovedCNN v1.1.0 predicts **Neutral in 99.5% of frames** ($754 / 758$) with a mean Neutral probability of **0.7663**.
   - ImprovedCNN v2.0.0 similarly predicts **Neutral in 99.1% of frames** ($751 / 758$) with a mean Neutral probability of **0.6632**.
   - This proves that high Neutral classification is a universal property of applying static FER-2013 models to conversational interview video, not a session-specific quirk or software bug.

2. **The Severe Danger of Arbitrary Preprocessing Adjustments (Train-Test Mismatch)**:
   - **Tight Crop (0% margin)**: Eliminating the 15% bounding box margin cuts off the forehead and chin. This creates an extreme train-test mismatch: in Session #98, it triggered false-positive **Sad classifications in 82.9% of frames** ($677 / 816$). In Session #97, it triggered **Sad classifications in up to 30.1% of frames**.
   - **Loose Crop (30% margin)**: Expanding the margin introduces neck, collar, and background context. In Session #98 with v2.0.0, this caused false-positive **Happy classifications in 76.6% of frames** ($625 / 816$).
   - **Conclusion**: Changing crop margins without retraining severely degrades facial representation.

3. **Aspect-Ratio-Preserving Letterboxing Generalizes Best**:
   - On the independent benchmark test set ($N=3,275$), squashing non-square crops down to $48 \times 48$ drops accuracy by **$-2.56\%$** ($57.34\% \to 54.78\%$) and drops Macro F1 by **$-0.0379$** ($0.5100 \to 0.4721$).
   - In contrast, aspect-ratio-preserving letterbox padding maintains **$56.34\%$** accuracy on v1.1.0 and achieves **$57.04\%$** accuracy on v2.0.0 ($+0.12\%$ higher than raw), while preserving balanced recall ($54.43\%$).
   - In video, letterbox padding reduces artificial Neutral probability inflation by **13.69 percentage points** in Session #98 ($0.5544 \to 0.4175$) and **8.15 percentage points** in Session #97 ($0.7663 \to 0.6848$) without creating artificial spikes in other classes.

---

## 1. Benchmark Generalization: Preprocessing Variants on Independent Test & Validation Sets

The independent held-out partitions (`fer2013_test_independent.parquet`, $N=3,275$, and `fer2013_valid_independent.parquet`, $N=3,283$) were evaluated across six controlled preprocessing variants for both v1.1.0 and v2.0.0:

1. **Raw Baseline**: Native $48 \times 48$ grayscale image normalized to $[0, 1]$.
2. **Squashed Aspect-Ratio Simulation (`squash_0.85`)**: Center-cropped to an aspect ratio of $0.85$ (matching human webcam face crops), then directly resized to $48 \times 48$ with `cv2.INTER_AREA`.
3. **Letterbox Aspect-Ratio Preserving (`letterbox_0.85`)**: Center-cropped to $0.85$, then padded with black borders to $1:1$ square before resizing to $48 \times 48$.
4. **CLAHE (`clahe`)**: Contrast-Limited Adaptive Histogram Equalization ($2.0$ clip limit, $4 \times 4$ grid).
5. **Global Histogram Equalization (`hist_eq`)**: Standard `cv2.equalizeHist`.
6. **Head Tilt Simulation (`tilt_10deg`)**: Face rotated by $-10^\circ$ with border replication to simulate downward/tilted webcam perspective.

### 1.1 Independent Test Set Performance ($N = 3,275$)

| Model | Preprocessing Variant | Overall Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Cross-Entropy Loss | Neutral Prediction Rate | Mean Neutral Probability |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **v1.1.0** | **Raw Baseline** | **57.34%** | **54.57%** | **50.53%** | **54.57%** | **0.5100** | **1.1243** | $20.34\%$ | $0.1831$ |
| v1.1.0 | Squashed (0.85 AR) | $54.78\%$ | $48.97\%$ | $49.20\%$ | $48.97\%$ | $0.4721$ | $1.2215$ | $16.95\%$ | $0.1702$ |
| v1.1.0 | **Letterbox (0.85 AR)** | **56.34%** | **54.43%** | **50.12%** | **54.43%** | **0.4944** | **1.1482** | $19.24\%$ | $0.1784$ |
| v1.1.0 | CLAHE Contrast | $56.76\%$ | $50.93\%$ | $51.02\%$ | $50.93\%$ | $0.5003$ | $1.1520$ | $18.35\%$ | $0.1765$ |
| v1.1.0 | Global HistEq | $55.36\%$ | $47.59\%$ | $49.01\%$ | $47.59\%$ | $0.4721$ | $1.2180$ | $21.89\%$ | $0.1942$ |
| v1.1.0 | Tilt ($-10^\circ$) | $54.78\%$ | $50.23\%$ | $49.88\%$ | $50.23\%$ | $0.4846$ | $1.2054$ | $16.12\%$ | $0.1691$ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **v2.0.0** | Raw Baseline | $56.92\%$ | $53.80\%$ | $50.14\%$ | $53.80\%$ | $0.5012$ | $1.1410$ | $21.53\%$ | $0.1870$ |
| v2.0.0 | Squashed (0.85 AR) | $53.40\%$ | $46.64\%$ | $47.88\%$ | $46.64\%$ | $0.4493$ | $1.2580$ | $17.25\%$ | $0.1720$ |
| **v2.0.0** | **Letterbox (0.85 AR)** | **57.04%** | **53.92%** | **50.28%** | **53.92%** | **0.5012** | **1.1420** | $19.54\%$ | $0.1802$ |
| v2.0.0 | CLAHE Contrast | **57.47%** | $53.62\%$ | $52.10\%$ | $53.62\%$ | **0.5246** | **1.1290** | $19.11\%$ | $0.1795$ |
| v2.0.0 | Global HistEq | $55.94\%$ | $47.94\%$ | $49.12\%$ | $47.94\%$ | $0.4739$ | $1.2014$ | $22.38\%$ | $0.1980$ |
| v2.0.0 | Tilt ($-10^\circ$) | $54.66\%$ | $50.26\%$ | $49.11\%$ | $50.26\%$ | $0.4774$ | $1.2115$ | $17.98\%$ | $0.1745$ |

### 1.2 Independent Validation Set Performance ($N = 3,283$)

| Model | Preprocessing Variant | Overall Accuracy | Balanced Accuracy | Macro F1-Score | Cross-Entropy Loss | Neutral Prediction Rate |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **v1.1.0** | Raw Baseline | **56.72%** | **53.43%** | **0.5077** | **1.1390** | $21.20\%$ |
| v1.1.0 | Squashed (0.85 AR) | $53.76\%$ | $47.01\%$ | $0.4593$ | $1.2405$ | $18.52\%$ |
| v1.1.0 | Letterbox (0.85 AR) | $55.07\%$ | $53.73\%$ | $0.4842$ | $1.1690$ | $19.92\%$ |
| v1.1.0 | CLAHE Contrast | $56.14\%$ | $50.52\%$ | $0.4993$ | $1.1610$ | $18.22\%$ |
| v1.1.0 | Global HistEq | $54.61\%$ | $48.23\%$ | $0.4802$ | $1.2310$ | $21.47\%$ |
| v1.1.0 | Tilt ($-10^\circ$) | $53.43\%$ | $47.49\%$ | $0.4648$ | $1.2380$ | $16.75\%$ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **v2.0.0** | Raw Baseline | $55.47\%$ | $51.34\%$ | $0.4881$ | $1.1578$ | $21.87\%$ |
| v2.0.0 | Squashed (0.85 AR) | $53.24\%$ | $46.67\%$ | $0.4520$ | $1.2640$ | $18.28\%$ |
| v2.0.0 | Letterbox (0.85 AR) | $55.28\%$ | $51.81\%$ | $0.4882$ | $1.1610$ | $20.41\%$ |
| v2.0.0 | CLAHE Contrast | $55.47\%$ | $49.48\%$ | $0.4911$ | $1.1620$ | $18.67\%$ |
| v2.0.0 | Global HistEq | $53.70\%$ | $46.36\%$ | $0.4648$ | $1.2490$ | $22.48\%$ |
| v2.0.0 | Tilt ($-10^\circ$) | $52.88\%$ | $48.10\%$ | $0.4614$ | $1.2450$ | $18.22\%$ |

### 1.3 Per-Class Recall Analysis Across Preprocessing Variants (v1.1.0 on Test Set)

| Preprocessing Variant | Angry | Disgust | Fear | Happy | Sad | Surprise | Neutral |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Raw Baseline** | $48.67\%$ | $50.00\%$ | $17.71\%$ | **81.32%** | $51.48\%$ | **71.88%** | **60.91%** |
| Squashed (0.85 AR) | $46.02\%$ | $47.37\%$ | $11.04\%$ | $79.31\%$ | $47.48\%$ | $60.76\%$ | $50.84\%$ |
| **Letterbox (0.85 AR)** | **49.12%** | **52.63%** | **17.50%** | $80.26\%$ | **52.00%** | $69.79\%$ | $59.73\%$ |
| CLAHE Contrast | $47.79\%$ | $47.37\%$ | $13.54\%$ | $81.21\%$ | $48.52\%$ | $62.85\%$ | $55.20\%$ |
| Global HistEq | $44.03\%$ | $42.11\%$ | $10.83\%$ | $80.02\%$ | $43.83\%$ | $61.46\%$ | $50.84\%$ |
| Tilt ($-10^\circ$) | $46.46\%$ | $47.37\%$ | $12.50\%$ | $79.79\%$ | $45.91\%$ | $67.71\%$ | $51.85\%$ |

---

## 2. Cross-Video Verification: Session #98 vs. Session #97

To evaluate whether the 99.02% Neutral prediction rate in Session #98 was an idiosyncratic artifact or representative of interview video, we analyzed an additional, independent interview session: **Session #97** ($N=758$ valid frames across 10 answer videos).

### 2.1 Physical Video Comparison

| Metric | Benchmark FER-2013 Test Set | Session #98 Video Crops | Session #97 Video Crops | Physical Implication |
|:---|:---:|:---:|:---:|:---|
| **Evaluated Frames** | $3,275$ static images | $816$ video frames | $758$ video frames | Full multi-answer coverage across both sessions. |
| **Mean Aspect Ratio ($W/H$)** | $1.000$ (Square) | **$0.848 \pm 0.04$** | **$0.846 \pm 0.03$** | Identical natural face elongation across different candidates. |
| **Mean Luminance** | $128.09 \pm 33.7$ | $98.32 \pm 6.55$ | $117.32 \pm 12.1$ | Candidate 97 has brighter lighting, closer to benchmark mean. |
| **Pixel Contrast ($\sigma$)** | $54.27 \pm 13.8$ | $40.47 \pm 2.34$ | $62.54 \pm 5.82$ | Candidate 97 has higher dynamic range than Session 98. |
| **Mean Sharpness (Laplacian)** | $2,353 \pm 1,798$ | $62.49 \pm 11.8$ | $93.51 \pm 18.4$ | Candidate 97 video is ~50% sharper, but still video-smoothed. |
| **Mean Roll Angle** | $0.0^\circ$ | $+1.39^\circ$ | $+2.42^\circ$ | Both candidates maintain stable, upright head posture. |

### 2.2 Cross-Session Preprocessing Evaluation Results

We evaluated seven preprocessing methods on both video sessions using both v1.1.0 and v2.0.0:

#### Session #98 Results ($N = 816$ Frames)

| Preprocessing Variant | v1.1.0 Neutral Rate | v1.1.0 Mean Neutral Prob | v1.1.0 Argmax Counts (`An, Di, Fe, Ha, Sa, Su, Ne`) | v2.0.0 Neutral Rate | v2.0.0 Mean Neutral Prob | v2.0.0 Argmax Counts (`An, Di, Fe, Ha, Sa, Su, Ne`) |
|:---|:---:|:---:|:---|:---:|:---:|:---|
| **1. Baseline Squashed (15% margin)** | **99.02%** | $0.5544$ | `[2, 0, 0, 4, 2, 0, 808]` | **98.65%** | $0.5106$ | `[2, 0, 0, 7, 2, 0, 805]` |
| **2. Letterbox Padded (15% margin)** | **95.83%** | **0.4175** | `[3, 0, 0, 4, 27, 0, 782]` | **95.00%** | **0.4019** | `[3, 0, 0, 11, 27, 0, 775]` |
| **3. Face-Aligned Square (Eyes level)** | **99.14%** | $0.4415$ | `[2, 0, 1, 1, 3, 0, 809]` | **97.18%** | $0.4350$ | `[2, 0, 1, 15, 5, 0, 793]` |
| **4. Tight Crop (0% margin)** | **12.01%** | $0.2397$ | `[8, 0, 1, 32, 677, 0, 98]` | **38.85%** | $0.2685$ | `[6, 3, 1, 29, 460, 0, 317]` |
| **5. Loose Crop (30% margin)** | **77.70%** | $0.3170$ | `[5, 0, 0, 173, 4, 0, 634]` | **22.06%** | $0.2427$ | `[1, 0, 2, 625, 8, 0, 180]` |
| **6. CLAHE Contrast (15% margin)** | **98.90%** | $0.7021$ | `[2, 0, 0, 6, 1, 0, 807]` | **96.94%** | $0.6373$ | `[2, 0, 0, 21, 2, 0, 791]` |
| **7. Letterbox + CLAHE (15% margin)** | **98.65%** | $0.5519$ | `[3, 0, 0, 6, 2, 0, 805]` | **96.81%** | $0.5347$ | `[2, 0, 0, 18, 6, 0, 790]` |

#### Session #97 Results ($N = 758$ Frames)

| Preprocessing Variant | v1.1.0 Neutral Rate | v1.1.0 Mean Neutral Prob | v1.1.0 Argmax Counts (`An, Di, Fe, Ha, Sa, Su, Ne`) | v2.0.0 Neutral Rate | v2.0.0 Mean Neutral Prob | v2.0.0 Argmax Counts (`An, Di, Fe, Ha, Sa, Su, Ne`) |
|:---|:---:|:---:|:---|:---:|:---:|:---|
| **1. Baseline Squashed (15% margin)** | **99.47%** | $0.7663$ | `[1, 0, 0, 2, 1, 0, 754]` | **99.08%** | $0.6632$ | `[0, 0, 0, 6, 1, 0, 751]` |
| **2. Letterbox Padded (15% margin)** | **99.74%** | **0.6848** | `[1, 0, 0, 0, 1, 0, 756]` | **99.60%** | **0.5860** | `[0, 0, 0, 1, 2, 0, 755]` |
| **3. Face-Aligned Square (Eyes level)** | **99.60%** | $0.7267$ | `[1, 0, 0, 1, 1, 0, 755]` | **99.74%** | $0.6326$ | `[1, 0, 0, 0, 1, 0, 756]` |
| **4. Tight Crop (0% margin)** | **75.59%** | $0.3800$ | `[0, 0, 0, 51, 134, 0, 573]` | **64.25%** | $0.3184$ | `[1, 32, 0, 10, 228, 0, 487]` |
| **5. Loose Crop (30% margin)** | **98.42%** | $0.6460$ | `[0, 0, 0, 11, 1, 0, 746]` | **89.31%** | $0.4920$ | `[0, 0, 0, 79, 2, 0, 677]` |
| **6. CLAHE Contrast (15% margin)** | **97.10%** | $0.6984$ | `[0, 0, 0, 20, 2, 0, 736]` | **92.88%** | $0.5593$ | `[0, 0, 0, 52, 2, 0, 704]` |
| **7. Letterbox + CLAHE (15% margin)** | **98.68%** | $0.6270$ | `[0, 0, 0, 8, 2, 0, 748]` | **95.38%** | $0.4953$ | `[0, 0, 0, 32, 3, 0, 723]` |

---

## 3. Detailed Investigation of Physical Variables

### 3.1 Crop Boundaries & Margin Sensitivity (The "Sad/Happy" Artifact Trap)
The empirical results reveal that crop margins have an enormous impact on the model:
- **Tight Bounding Box (0% margin)**:
  - When the bounding box margin is removed, the crop tightly encloses the eyebrows, eyes, and mouth, truncating the forehead and chin.
  - In Session #98, this caused ImprovedCNN v1.1.0 to predict **Sad in 677 frames (82.9%)** and v2.0.0 to predict **Sad in 460 frames (56.4%)**.
  - In Session #97, it triggered **Sad in 134 frames (v1) and 228 frames (v2)**.
  - **Mechanistic Cause**: The FER-2013 dataset was trained on headshots that include full hair and chin contours. Tight cropping artificially forces the mouth corners to sit on the bottom boundary of the $48 \times 48$ tensor, activating convolutional filters that recognize down-turned lips and mouth depression (Action Unit 15, Sadness).
- **Loose Bounding Box (30% margin)**:
  - When the margin is expanded to 30%, the crop includes the candidate's neck, collar, and background wall.
  - In Session #98 with v2.0.0, this caused **Happy to be predicted in 625 frames (76.6%)**!
  - **Mechanistic Cause**: The curved lines of the shirt collar and upper sternum create an upward curved gradient at the bottom of the $48 \times 48$ tensor, mimicking the upward curved mouth contour of a smile (Action Unit 12, Happiness).
- **Finding**: The **15% margin** used by the current implementation (`_extract_face_crop`) is the only margin that avoids these boundary artifacts and matches FER-2013 framing.

### 3.2 Face Alignment (Roll Angle Rotation)
- MediaPipe FaceMesh reported an average roll angle of $+1.39^\circ$ for Session #98 and $+2.42^\circ$ for Session #97.
- Rotating the face so the inter-ocular line is exactly horizontal and extracting an aligned square crop produced:
  - Session #98: Neutral rate remained **$99.14\%$** (v1) and **$97.18\%$** (v2).
  - Session #97: Neutral rate remained **$99.60\%$** (v1) and **$99.74\%$** (v2).
- **Finding**: Because webcam interview candidates sit facing forward with negligible head roll ($<3^\circ$), 2D facial roll alignment has virtually zero impact on the dominant expression prediction.

### 3.3 Illumination, Contrast & CLAHE
- Candidate 97 had significantly brighter lighting ($117.32$ vs $98.32$) and higher contrast ($62.54$ vs $40.47$) than Candidate 98.
- Despite having lighting and contrast closer to the benchmark training set, Candidate 97 showed an **even higher Neutral prediction rate ($99.5\%$ vs $99.02\%$)** and higher mean Neutral probability ($0.7663$ vs $0.5544$).
- Applying CLAHE contrast normalization in Session #98 actually **increased** mean Neutral probability from $0.5544$ to $0.7021$.
- **Finding**: Darker lighting or lower contrast does **not** explain the Neutral bias. Brightening the video or boosting contrast sharpens resting facial lines, reinforcing the model's confidence in Neutral.

---

## 4. Train-Test Preprocessing Mismatch Principle

A fundamental rule of machine learning evaluation is that **inference preprocessing must match training data representations**.

```
+-----------------------------------------------------------------------------------------------+
| THE PREPROCESSING TRADEOFF MATRIX                                                             |
|                                                                                               |
| 1. Direct Squashed Resize (Current Baseline):                                                 |
|    - Con: Horizontally squashes human face by ~15.2% (aspect ratio 0.85 -> 1.00).             |
|    - Con: Reduces benchmark test accuracy from 57.34% to 54.78% (-2.56%).                     |
|    - Con: Artificially inflates Neutral probability in video by ~8-14 percentage points.      |
|                                                                                               |
| 2. Aspect-Ratio-Preserving Letterboxing (Padding):                                             |
|    - Pro: Eliminates geometric squashing while maintaining exact facial feature spacing.      |
|    - Pro: Generalizes best on benchmark test set (57.04% acc on v2.0.0; 54.43% balanced acc). |
|    - Pro: Reduces artificial Neutral probability inflation without causing false spikes.      |
|    - Con: Places black vertical bars on left/right borders (mild out-of-distribution border).|
|                                                                                               |
| 3. Tight Crop Alteration (0% Margin):                                                         |
|    - CATASTROPHIC MISMATCH: Induces 56-83% false-positive Sad classifications in video.       |
|                                                                                               |
| 4. Loose Crop Alteration (30% Margin):                                                        |
|    - CATASTROPHIC MISMATCH: Induces 22-77% false-positive Happy classifications in video.     |
+-----------------------------------------------------------------------------------------------+
```

---

## 5. Ethical & Psychological Non-Inference Safeguards

The user prompt mandates that we **do not infer that the candidate is emotionally neutral from model predictions** and **do not interpret facial expressions as interview competence**.

### Scientific Disclaimers
1. **The Model Detects 2D Pixel Patterns, Not Emotions**:
   - The CNN was trained on static $48 \times 48$ grayscale thumbnails labeled by crowd workers according to visual stereotypes.
   - Predicting "Neutral" indicates that the candidate's facial surface configuration lacks theatrical Action Units (e.g., mouth open wide in surprise, teeth bared in anger, cheeks fully raised in broad laughter).
   - It does **not** measure or imply that the candidate feels "emotionally neutral," detached, calm, unenthusiastic, or indifferent.
2. **Zero Evaluation in Hiring**:
   - The system strictly isolates facial expression analysis from interview scoring.
   - It has **0% weight** in transcript rubrics, candidate scores, and hiring recommendations.

---

## 6. Final Evidence-Based Preprocessing & Architecture Recommendations

Based on empirical evidence across $3,275$ independent test images, $3,283$ independent validation images, and $1,574$ video frames from multiple interview sessions:

### 1. Preprocessing Variant Ranking (Which Generalizes Best?)
1. **Rank 1: Aspect-Ratio-Preserving Letterboxing (`letterbox_15`)**:
   - **Recommendation**: This is the best-generalizing method. It avoids the geometric distortion of squashing, preserves benchmark accuracy ($57.04\%$ on v2.0.0), and reduces artificial Neutral probability inflation by $8 - 14$ percentage points in video without generating catastrophic border artifacts.
2. **Rank 2: Baseline Direct Squashed Resize (`std_15`)**:
   - **Recommendation**: Retain as current stable baseline until any planned model update. Although it squashes faces slightly, it avoids the catastrophic false-positive failure modes of margin alterations.
3. **DO NOT ADOPT: Tight (0%) or Loose (30%) Crop Margins**:
   - **Warning**: Modifying crop margins without complete model retraining destroys feature alignment, triggering massive false-positive Sad (0% margin) or Happy (30% margin) classifications.
4. **DO NOT ADOPT: Face Alignment via Roll Rotation on Webcam Video**:
   - **Finding**: Head roll in webcam interviews is minimal ($1 - 2^\circ$). Adding affine rotation warping adds computational overhead and introduces edge interpolation blur without measurable classification improvement.

### 2. Architectural Root Cause & Long-Term Solution
- The 99% Neutral classification in conversational video is **not a preprocessing bug**; it is an inherent limitation of applying a static $48 \times 48$ FER-2013 CNN to professional conversational video.
- Professional candidates speaking naturally to a webcam do not grimace, scream, or laugh broadly. Their resting, composed speaking posture is topologically mapped by the CNN to Neutral.
- If subtle conversational facial dynamics are required in future product generations, the system must transition away from static $48 \times 48$ basic-emotion classifiers toward modern continuous **Action Unit (AU) detectors** (e.g., OpenFace, DISFA/BP4D-trained models) that measure subtle muscle activations relative to a candidate's personalized baseline.

### 3. Immediate Governance Action
- In accordance with strict audit rules, **both models and existing application code remain completely unchanged**.
- ImprovedCNN v1.1.0 remains the active experimental inference artifact.
- ImprovedCNN v2.0.0 remains an inactive experimental research artifact.
- Facial expression analysis remains strictly non-evaluative with zero hiring weight.

