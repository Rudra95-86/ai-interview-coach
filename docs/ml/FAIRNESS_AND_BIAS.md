# AI Interview Coach: Fairness, Bias, and Limitations

## Ethical AI Guardrails
This system is designed strictly to measure **observable communication and textual signals**. 
* **WE DO NOT** claim that facial expressions objectively measure true emotional states.
* **WE DO NOT** claim that eye contact equates to absolute human confidence.
* Visual and speech metrics are treated exclusively as behavioral data points that commonly influence human perception in interview settings, not as psychological diagnoses.

## Known Limitations and Robustness Checks

### 1. Hardware Disparities (Camera & Lighting)
**Observation:** Lighting, camera placement, and device quality can change face visibility and iris-position estimates.
**Mitigation:** Visual analysis is optional, is shown as an observable proxy with limitations, and is not used as a psychological assessment. Missing visual or speech features are not fabricated to enable a model score.

### 2. Linguistic Diversity & Accents
**Observation:** Non-native English speakers may exhibit a lower `speech_speaking_rate_wpm` and higher `speech_pause_ratio` while translating thoughts.
**Mitigation:** The report exposes transcript-derived coaching and marks unavailable acoustic features. Do not claim that the Random Forest offsets accent or pacing differences without validated, representative evaluation evidence.

### 3. Neurodivergence
**Observation:** Candidates with ADHD or Autism Spectrum conditions may naturally exhibit lower `cv_eye_contact_ratio` or higher `cv_head_pose_variance`.
**Mitigation:** Candidates can opt out of visual analysis. Visual proxies are not confidence scores, and unavailable signals are not used to manufacture a complete model input.