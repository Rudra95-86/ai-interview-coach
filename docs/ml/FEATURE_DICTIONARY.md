# Multimodal Feature Dictionary

## NLP Features (Extracted via Transcript)
* `nlp_relevance_score` (Float 0-1): Semantic similarity between the candidate's answer and the expected technical/behavioral concepts.
* `nlp_clarity_score` (Float 0-1): Readability and structural coherence of the transcript.
* `nlp_technical_depth` (Float 0-1): Density of role-specific keywords and accurate technical context.
* `nlp_answer_length_words` (Integer): Total word count of the answer.
* `nlp_star_presence` (Integer 0-1): Binary flag indicating if Situation, Task, Action, and Result were all detected.

## Speech Features (Extracted from decoded audio)
* `speech_speaking_rate_wpm` (Float): Words per minute.
* `speech_pause_ratio` (Float 0-1): Fraction of 10 ms analysis frames in silence runs at least 0.5 s long. Silence is estimated relative to the recording peak.
* `speech_pitch_variance` (Float, Hz): Population standard deviation of estimated fundamental frequency (70-400 Hz) on voiced 25 ms frames. It is missing when fewer than two voiced frames can be measured.
* `speech_energy_variance` (Float): Population variance of 25 ms frame RMS amplitude after mono resampling to 16 kHz.

## Computer Vision Features (Extracted via Video/MediaPipe)
* `cv_eye_contact_ratio` (Float 0-1): Fraction of face-visible frames with measurable eye landmarks where both iris positions are within the central 30%-70% of their eye widths. This is only an approximate gaze-position proxy, not objective eye contact.
* `cv_face_visibility_ratio` (Float 0-1): Fraction of sampled frames where a face was detected. This is not a lighting-quality score.
* `cv_head_pose_variance` (Float, degrees squared): Mean of population yaw/pitch variances across sampled, face-visible frames using an approximate generic face model and uncalibrated camera intrinsics. It is not a calibrated pose or confidence measure and is missing unless at least two frames are estimable.

## Runtime availability
The interview scorer uses the Random Forest only when the loaded fitted pipeline has the
exact ordered feature schema used by training and every required input is finite and in
range. The browser recording's audio track is decoded with PyAV for speech features.
Video features are only computed when visual analysis is explicitly enabled; the report
uses the measured visibility, gaze-position proxy, and approximate head-pose variance.
Undecodable audio, insufficient voiced frames, unrequested visual analysis, or too few
usable face frames leave the relevant feature missing. The API does not invent values or
allow the preprocessing imputer to conceal missing runtime inputs. It reports the missing
features and needed recording/analysis step, then uses transcript-based scoring.

The feature-preparation script historically generated mock or hard-coded modality values.
It now refuses to emit training rows because the dataset-answer schema does not yet store
the complete measured feature vector. The trainer requires a
`data/processed/training_data_manifest.json` declaring measured features, human-rated
targets, the schema version, and row count; the inference engine requires the matching
manifest emitted alongside model artifacts. The checked-in model artifacts predate that
provenance check and are therefore not used. Such generated data is not evidence of model
quality. Retrain and evaluate on actual measured features and human ratings before using
Random Forest scores.

The data manifest fields are `feature_schema_version: 1`, `feature_names` (the ordered
model feature list), `feature_provenance: "measured"`, `target_provenance: "human_ratings"`,
`synthetic: false`, and `row_count` (the total rows in the train and test CSVs). The
dataset database currently lacks persisted values for the full feature vector, so its
preparation script intentionally stops instead of creating this manifest from placeholders.

Deepgram transcription is optional and is enabled with `DEEPGRAM_API_KEY`. Without it, the
browser transcript is retained and its source/limitations are reported.

## Metadata Features
* `meta_question_difficulty` (Integer 1-5): The assigned difficulty rating of the question asked.

## Target Variable
* `target_overall_score` (Integer 1-5): The aggregated human evaluator score from the `dataset_ratings` table.