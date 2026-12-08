# Real-World Vision Validation Protocol: Consented Webcam Benchmark

This protocol establishes a standardized, reproducible procedure for collecting and annotating real-world webcam video clips to empirically validate the OpenCV/MediaPipe facial landmark, 3D head-pose estimation, iris-gaze proxy, and measurement coverage pipeline.

---

## 1. Ethical Governance & Participant Consent

1. **Informed Written Consent**: All video recordings must be collected under explicit, opt-in participant consent. Participants must be informed that recordings will be used solely to benchmark physical camera framing, head orientation angles, and iris gaze proxies.
2. **No Psychological or Evaluative Profiling**: Recordings must never be used to train or evaluate models inferring emotional states, psychological traits, candidate confidence, honesty, or hiring suitability.
3. **Data Privacy & Retention**:
   - Video clips must be stored securely with restricted access.
   - Facial crops must not be shared publicly without explicit de-identification or dual consent.
   - Participants retain the right to withdraw their recordings at any time.

---

## 2. Participant & Environmental Diversity Requirements

To test robustness against real-world hardware and demographic variance, the evaluation cohort must satisfy minimum diversity quotas:

| Category | Diversity Criterion | Target Representation |
| :--- | :--- | :--- |
| **Skin Tone Diversity** | Fitzpatrick Skin Types I through VI | At least 15% representation across each subgroup (Types I–II, III–IV, V–VI) |
| **Facial Hair & Occlusions** | Beards, mustaches, glasses, hijabs, turbans, bangs | At least 30% of clips with eyewear; at least 20% with facial hair |
| **Camera Hardware** | Budget 720p laptop webcams, 1080p USB webcams, high-end 4K cameras | Equal partition across 3 hardware classes |
| **Lighting Environments** | Office overhead LED, low light (<25 lux), natural window backlight (>235 lux equivalent), side desk lamp | At least 4 distinct illumination settings |
| **Distance & Framing** | Tight framing (<0.5m), standard desk distance (0.6–0.9m), far distance (>1.2m) | Documented physical camera distance for each recording |

---

## 3. Data Collection Protocol & Standardized Tasks

Each participant performs a scripted 90-second recording sequence covering structured physical orientations:

1. **Frontal Baseline (15s)**: Participant looks directly at the camera lens, upright posture, neutral head tilt.
2. **Yaw Sweep (20s)**: Controlled rotation left to -30°, center, and right to +30° at a steady rate (~5 deg/sec).
3. **Pitch Sweep (20s)**: Controlled nod down to +25° (looking at keyboard/desk), center, and up to -20°.
4. **Roll Tilt (15s)**: Controlled head tilt toward left shoulder (-15°) and right shoulder (+15°).
5. **Screen vs. Camera Gaze Shift (20s)**:
   - Focus on camera lens (aligned gaze proxy).
   - Read prompt at screen bottom (downward gaze, eye contact proxy averted).
   - Look at dual monitor left/right (lateral gaze averted).

---

## 4. Ground-Truth Annotation Schema

Each recording must be paired with an annotation file adhering to the following schema:

```json
{
  "clip_id": "clip_participant_001_lighting_office",
  "participant_id": "P001",
  "camera_model": "Logitech C920 (1080p 30fps)",
  "illumination_lux": 180.0,
  "frames": [
    {
      "frame_idx": 0,
      "timestamp_ms": 0.0,
      "ground_truth_face_bbox": [140, 85, 380, 420],
      "ground_truth_head_pose": {
        "pitch_deg": 1.2,
        "yaw_deg": -0.8,
        "roll_deg": 0.4,
        "measurement_method": "AprilTag rigid head-mount / calibrated stereoscopic tracker"
      },
      "ground_truth_gaze_target": "camera_lens",
      "face_visible": true,
      "lighting_label": "acceptable"
    }
  ]
}
```

---

## 5. Quantitative Validation Metrics & Acceptance Criteria

When annotated real-world clips are evaluated, the pipeline must meet the following benchmark thresholds:

1. **Face Detection Reliability**:
   - IoU with ground-truth face box >= 0.70 across >= 95% of frames.
   - Zero false-positive face detections in blank/occluded intervals.
2. **Head-Pose Estimation Accuracy**:
   - Yaw Mean Absolute Error (MAE) <= 3.5° across [-30°, +30°].
   - Pitch Mean Absolute Error (MAE) <= 4.0° across [-20°, +25°].
   - Roll Mean Absolute Error (MAE) <= 3.0° across [-20°, +20°].
3. **Iris-Gaze Proxy Alignment**:
   - Camera-directed vs. off-screen gaze binary classification Macro F1 >= 0.85.
4. **Measurement Coverage**:
   - Analyzed frame ratio >= 70% on uncorrupted video streams with adequate illumination.
   - Correct classification of underexposed (<25 lux) and overexposed (>235 lux) frames as degraded.

---

## 6. Current Validation Status

> [!WARNING]
> **Real-World Validation Status**: **PENDING**
> 
> As of this audit, validation of the vision pipeline is established strictly on **10 controlled 3D synthetic projection and edge-case unit tests**.
> Genuine in-the-wild video recordings with ground-truth 3D head-pose angle annotations and calibrated gaze tracking targets have not yet been collected.
> 
> The system must NOT claim real-world production robustness until this empirical protocol has been executed and evaluated.

