# Dataset Quality Report & Integrity Audit

## 1. Quality Assurance Framework

The AI Interview Coach platform implements automated quality filters to validate candidate answers before they can be considered for model training:

1. **Exact Deduplication**: Normalized SHA-256 hash comparison across all answer transcripts.
2. **Near-Duplicate Detection**: Shingled token set Jaccard similarity ($\ge 0.85$) to detect minor prompt variations or plagiarized answers.
3. **Completeness & Bound Checks**: Verifying all required metadata (`target_role`, `experience_level`, `transcript`, duration) and score bounds ($0.0 \le s \le 5.0$).
4. **Rubric Consistency Validation**: Ensuring `overall_score` matches the weighted formula $\pm 0.05$.
5. **Leakage-Free Partitioning**: Candidate-grouped and question-isolated train/val/test splitting.

---

## 2. Duplicate Detection Methodology

### 2.1 Exact Hash Matching
Transcripts are normalized:
- Lowercased and stripped of punctuation.
- Tokenized and whitespace-collapsed.
- Encoded to UTF-8 and hashed via SHA-256.

Any collision represents an identical response and is flagged in duplicate audits.

### 2.2 Near-Duplicate Jaccard Analysis
For two token sets $A$ and $B$:
$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

Pairs with $J(A, B) \ge 0.85$ are flagged as near-duplicates for reviewer inspection. This catches minor wording alterations of the same canned response.

---

## 3. Inter-Annotator Agreement Metrics

To ensure scoring reliability, the system calculates multi-evaluator agreement:

1. **Mean Absolute Error (MAE)**:
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |\text{Score}_{1, i} - \text{Score}_{2, i}|$$
   Calculated across overall score and each individual dimension (Substance, Relevance, Supporting Detail, Clarity).
2. **Pearson Correlation ($r$)**:
   Linear correlation between independent rater scores across identical responses.
3. **Disagreement Distribution**:
   - Strong ($\Delta \le 0.5$)
   - Moderate ($0.5 < \Delta \le 1.0$)
   - High ($\Delta > 1.0$, requiring senior adjudication)

---

## 4. Leakage-Free Dataset Splitting

To prevent data leakage during future training:

1. **Participant Group Isolation**: All responses from a single candidate are assigned strictly to ONE split (Train, Validation, or Test). Candidate overlap between Train and Test is mathematically zero:
   $$P_{\text{train}} \cap P_{\text{test}} = \emptyset, \quad P_{\text{val}} \cap P_{\text{test}} = \emptyset$$
2. **Question Isolation**: Question identifiers are tracked across splits to audit prompt overlap.
3. **Stratification**: Balanced distribution of experience levels (`entry`, `mid`, `senior`) and quality tiers across splits.

---

## 5. Active Pipeline Integrity Status

All quality checks are integrated directly into:
- The FastAPI endpoints (`/api/v1/dataset/coverage`, `/api/v1/dataset/inter-annotator-agreement`, `/api/v1/dataset/training-readiness`, `/api/v1/dataset/duplicates`).
- The standalone CLI tool (`backend/scripts/dataset_annotation_pipeline.py`).
- Automated unit and regression test suite (`backend/tests/backend/test_candidate_dataset_pipeline.py`).

---

## 6. Milestone 4: Candidate Dataset Quality Audit (Answer IDs 1, 2, and 4)

### 6.1 Duplicate Investigation (Answer IDs 1, 2, 4)
During quality inspection of the initial 4 candidate answers in the database, an exact duplicate group was identified sharing normalized transcript hash `f145452d37c9fb1c5fdf68f02931215b706c6e7f7b2e95e9262cf2992d9f481c`:

| Internal ID | Answer UID | Participant ID | Role | Experience | Status | Annotation Count | Created At | Classification |
|---|---|---|---|---|---|---|---|---|
| **4** | `ans_cc0fa81fc713` | `e8dafb59-0e39...` | Software Engineer | entry | `fully_annotated` | 2 (Dual-rated) | 2026-11-20 12:26:30 | **Canonical Retained** |
| **1** | `ans_84dc3d8e3cfd` | `e8dafb59-0e39...` | Software Engineer | entry | `pending_annotation` | 0 | 2026-11-20 12:05:29 | **Excluded Duplicate** |
| **2** | `ans_795c34a045d2` | `e8dafb59-0e39...` | Software Engineer | entry | `pending_annotation` | 0 | 2026-11-20 12:11:01 | **Excluded Duplicate** |

All three records contained verbatim identical transcripts:
> *"I am an aspiring software engineer with a background in Python, SQL, and machine learning. I have worked on academic projects involving data processing and application development. I enjoy solving problems and learning new technologies."*

### 6.2 Canonical Selection Hierarchy & Preservation Rule
To resolve exact duplicate groups without deleting historical records, the canonical selection engine applies the following deterministic hierarchy:
1. **Annotation Status Priority**: `adjudicated` (4) > `fully_annotated` (3) > `partially_annotated` (2) > `pending_annotation` (1) > `flagged_unsuitable` (0).
2. **Annotation Count**: Preference for records with the highest number of submitted/adjudicated ratings.
3. **Presence of Calculated Overall Score**: Preference for scored records.
4. **Tie-Breaker**: Earliest database internal ID.

**Resolution for IDs 1, 2, 4**:
- Record **4** is ranked #1 because it has status `fully_annotated` with 2 valid human annotations.
- Records **1** and **2** have 0 annotations and status `pending_annotation`.
- **Action**: Record **4** is retained as the sole canonical representative. Records **1** and **2** are excluded from training readiness counts, role coverage audits, and JSONL training bundle exports.
- **Audit Preservation**: Zero records were deleted. The raw database tables (`candidate_answers`, `answer_annotations`, `annotation_audit_logs`) preserve all original records and timestamps for provenance.

### 6.3 Inter-Annotator Independence Verification (Answer ID 4)
Dual annotations on canonical Answer ID 4 were audited for genuine independence:
- **Rater 1 (`human_rater_01`)**: Relevance = 4.0, Substance = 3.0, Supporting Detail = 2.0, Clarity = 4.0. Overall = **3.15**.
  - Justification: *"Good introductory response covering background and tools, but lacks a concrete example of an academic project."*
  - Timestamp: `2026-11-20 12:42:42`
- **Rater 2 (`human_rater_02`)**: Relevance = 4.0, Substance = 3.0, Supporting Detail = 3.0, Clarity = 4.0. Overall = **3.40**.
  - Justification: *"Solid clear self-introduction for entry-level. Directly addresses question with appropriate clarity."*
  - Timestamp: `2026-11-20 12:44:29`
- **Delta & Agreement**:
  - Score Difference: $|3.15 - 3.40| = 0.25 \le 0.50$ (Strong agreement tier).
  - Dimension MAE: Relevance MAE = 0.0, Substance MAE = 0.0, Supporting Detail MAE = 1.0, Clarity MAE = 0.0.
  - Overall MAE = **0.25**.
  - Disagreements requiring adjudication: **0**.

### 6.4 Training Target Score Aggregation Rule
When an answer has two independent annotations and $\Delta \le 1.0$ (no senior adjudication required), the target score for downstream model training is computed via the **approved dimension-average aggregation rule**:
$$\bar{s}_{\text{substance}} = \frac{3.0 + 3.0}{2} = 3.00$$
$$\bar{s}_{\text{relevance}} = \frac{4.0 + 4.0}{2} = 4.00$$
$$\bar{s}_{\text{supporting}} = \frac{2.0 + 3.0}{2} = 2.50$$
$$\bar{s}_{\text{clarity}} = \frac{4.0 + 4.0}{2} = 4.00$$

Target score:
$$\text{Target} = 0.35(3.00) + 0.25(4.00) + 0.25(2.50) + 0.15(4.00) = 1.05 + 1.00 + 0.625 + 0.60 = 3.275 \approx 3.28$$
If a senior adjudicator resolves an answer ($\Delta > 1.0$), the adjudicator's authoritative score overrides any rater averages.

---

## 7. Milestone 4.1: Safe Duplicate Grouping & Multi-Candidate Integrity

### 7.1 Safe Duplicate Grouping Specification
To prevent accidental cross-candidate or cross-question false positives, duplicate detection uses a strict 6-tuple composite grouping key:
$$\text{Key} = \text{participant\_id} \parallel \text{question\_identity} \parallel \text{target\_role} \parallel \text{experience\_level} \parallel \text{interview\_category} \parallel \text{SHA256}(\text{normalized\_transcript})$$

Under this rule:
1. **Identical transcripts by different participants** are recognized as legitimate independent candidate answers (never grouped as duplicates).
2. **Identical transcripts for different questions** by the same candidate are recognized as separate answers.
3. **Different roles or experience levels** prevent cross-group exclusion.
4. **Repeated attempts by the same participant to the same question** with identical transcripts are correctly identified as duplicate submissions, with the canonical record chosen via the deterministic status priority hierarchy.

### 7.2 Missing Participant ID Duplicate Safety Invariant (Verification 4.1-A)
To guarantee that records lacking confirmed candidate provenance are never falsely consolidated:
1. Missing (`None`), omitted, or whitespace/empty `participant_id` values **never collapse into a shared empty-string identity**.
2. Each unassigned/anonymous candidate answer record is assigned an isolated non-colliding key:
   $$\text{participant\_key} = \text{"\_\_unassigned\_participant\_"}\parallel \text{record\_id} \parallel \text{"\_\_"}$$
3. Two records with `participant_id = null`, empty strings, or omitted IDs remain strictly independent canonical records, even if question, role, level, category, and transcript match.
4. Regression coverage added in `test_missing_participant_id_duplicate_safety()`.

### 7.3 Question Identity Precedence Rule & Consistency (Verification 4.1-B)
To guarantee consistent question identification when `question_id` and `question_text` vary:
1. **Authoritative Question ID**: When a valid, non-empty `question_id` is present on a record:
   $$\text{question\_identity} = \text{"qid:"} \parallel \text{question\_id.strip().lower()}$$
   - When question IDs match, the records represent the same question entity even if `question_text` has editorial rephrasings (authoritative ID precedence).
   - When question IDs differ, the records represent different questions and remain separate.
2. **Semantic Question Text Fallback**: When `question_id` is missing, `None`, or empty:
   $$\text{question\_identity} = \text{"qtext:"} \parallel \text{normalize\_text\_tokens(question\_text)}$$
   - Punctuation, capitalization, and whitespace variations are normalized consistently.
   - Differing normalized text produces separate records.
3. **Unassigned Question Safety**: When BOTH `question_id` and `question_text` are missing:
   $$\text{question\_identity} = \text{"\_\_unassigned\_question\_"} \parallel \text{record\_id} \parallel \text{"\_\_"}$$
   - Unassigned questions never collapse into a shared empty-string identity.
4. Regression coverage added in `test_question_identity_consistency_rules()`.

### 7.4 Candidate-Level Split Isolation & Near-Duplicate Leakage Audit (Verification 4.1-C)
To guarantee rigorous data isolation and zero leakage across Train, Validation, and Test sets:
1. **Participant-Level Atomic Splitting**:
   - All candidate answers submitted by the same participant are strictly quarantined into exactly **one** split partition.
   - No participant ID can ever span multiple splits ($\text{Candidate Leakage} = 0$).
2. **Missing Participant ID Safety**:
   - Missing, `null`, or empty `participant_id` values are assigned isolated identifiers (`__unassigned_participant_<rec_id>__`).
   - They are never artificially grouped into shared synthetic buckets (eliminating former `synthetic_cand_{idx % 10}` artifacts).
3. **Cluster-Based Cross-Participant Text Leakage Prevention**:
   - **Key Distinction**: Preserving two candidates' identical answers as separate collection records does not mean allowing textual duplicates to leak across train and test.
   - Identical and near-duplicate ($\text{Jaccard} \ge 0.85$) transcripts from different participants remain separate collection records in the database.
   - During split generation, a Disjoint-Set Union (DSU) graph groups participants linked by identical or near-duplicate transcripts into atomic **Connected Component Clusters**.
   - Entire clusters are assigned atomically to either Train, Validation, or Test.
   - **Guarantees**:
     - $\text{Exact Text Leakage} = 0$ across all split boundaries.
     - $\text{Near-Duplicate Text Leakage} = 0$ across all split boundaries.
     - $\text{Total Text Leakage} = 0$.
4. **Authoritative Export Bundle Safeguards**:
   - `export_annotated_dataset_bundle()` strictly filters out:
     - Unadjudicated annotator disagreements ($\Delta > 1.0$ pending adjudication).
     - Records flagged as unsuitable (`flagged_unsuitable` due to unintelligible audio, blank response, off-topic, etc.).
     - Duplicate submissions (only canonical records enter exported training files).
5. Comprehensive test coverage added in `test_candidate_level_split_isolation_and_leakage()`.

### 7.5 Training Export Integrity & Split Feasibility Audit (Verification 4.1-D)
To ensure absolute integrity between raw database records, split analysis, and exported training bundles:
1. **Raw Records vs. Canonical Records vs. Exported Bundle**:
   - **Raw Ingested Records (4 records)**: All historical attempts stored in `candidate_answers` (IDs 1, 2, 3, 4).
   - **Canonical Records (2 records)**: Canonical records identified after duplicate detection (Record 3 and Record 4). Records 1 and 2 are excluded duplicates of Record 4.
   - **Exported Training Records (1 record)**: Records exported into the training JSONL bundle. Only canonical records with **authoritative human scores** (`overall_score is not None` and status $\in$ `{"fully_annotated", "adjudicated"}`) are exported. Records 1, 2, and 3 are unannotated (`pending_annotation`) and are excluded from training data.
2. **CLI Splitting Audit Hardening (`--action split`)**:
   - Upgraded to evaluate canonical records, explicitly displaying raw ingested count (4), canonical count (2), and duplicate exclusion count (2).
   - Reports cluster sizes and split feasibility status.
3. **DSU Transitive Connected-Component Clustering**:
   - Verified transitive closure: when Candidate A is similar to Candidate B ($\text{Jaccard} \ge 0.85$) and Candidate B is similar to Candidate C ($\text{Jaccard} \ge 0.85$), but Candidate A and C directly fall below the threshold ($\text{Jaccard} = 0.789 < 0.85$), the DSU graph unions them into a single connected component cluster.
   - All three candidates stay strictly in the same split partition, guaranteeing zero transitive text leakage.
4. **Split Feasibility & "NOT EVALUABLE" Benchmark State**:
   - When the candidate dataset yields fewer than 3 independent clusters or an empty test split partition, the system explicitly reports:
     $$\text{Evaluation Status} = \text{"NOT\_EVALUABLE"}$$
   - Prevents small datasets with empty test sets from ever being misrepresented as evaluable benchmarks or successful model validations.
5. **Small Dataset Retraining Block**:
   - Minimum threshold of 200 unique usable human-annotated answers is strictly enforced.
   - Small datasets remain locked under `TRAINING_BLOCKED_PENDING_DATA_COLLECTION`.
6. Focused regression coverage verified in `test_dsu_transitive_clustering_and_split_isolation()`, `test_split_feasibility_not_evaluable_on_small_or_empty_test()`, and `test_training_export_integrity_and_exclusions()`.

---

## 8. Milestone 4.2: Existing Database-Based Experimental Random Forest Training

### 8.1 Experimental Training Architecture & Feature Schema
An experimental Random Forest training pipeline (`app.services.experimental_training_service`) was constructed to train and audit experimental models strictly on data currently stored in the database, without requiring additional collection or modifying production models:
1. **Feature Engineering Contract**: Maps candidate transcripts and metadata to the canonical 13 `MODEL_FEATURES`:
   - NLP: `nlp_relevance_score`, `nlp_clarity_score`, `nlp_technical_depth`, `nlp_answer_length_words`, `nlp_star_presence`.
   - Speech: `speech_speaking_rate_wpm`, `speech_pause_ratio`, `speech_pitch_variance`, `speech_energy_variance`.
   - Computer Vision: `cv_eye_contact_ratio`, `cv_face_visibility_ratio`, `cv_head_pose_variance`.
   - Metadata: `meta_question_difficulty`.
2. **Prohibited Features**: CNN facial-expression outputs are strictly barred from scoring features to prevent affect-recognition bias.
3. **Preprocessing Pipeline**: Scikit-Learn `ColumnTransformer` applying `SimpleImputer` and `RobustScaler` on numeric features, `OneHotEncoder` on question difficulty, and `passthrough` on STAR presence.

### 8.2 Label Provenance & Provisional Segregation
1. **Ground Truth Labels**: Derived strictly from genuine human annotations evaluated by independent raters using the standardized 4-dimension rubric.
2. **Provisional Rubric Labels**: For unannotated records, provisional scores can be computed for exploratory inspection, but are stored in segregated columns (`target_score_provisional`) and tagged with `label_source: "provisional_rubric_heuristic"`. They are never mixed into the primary human-ground-truth dataset.
3. **Audit of Database Records**:
   - Total DB Ingested Rows: **4**
   - Excluded Duplicates: **2** (IDs 1 & 2)
   - Canonical Records: **2** (IDs 3 & 4)
   - Genuine Human Annotated Records: **1** (ID 4: `ans_cc0fa81fc713`, score 3.27)
   - Active Experimental Training Rows: **1**

### 8.3 Training & Evaluation Status
1. **Training Execution**: Fitted `RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)` on the transformed feature matrix.
2. **Evaluation Feasibility**:
   $$\text{Evaluation Status} = \text{"NOT\_EVALUABLE"}$$
   - Because the human-annotated dataset contains $N=1$ usable candidate answer, a held-out test split with candidate isolation cannot be populated.
   - In accordance with ethical AI standards, evaluation metrics are **not fabricated**.
3. **Readiness Status**: Production validation remains strictly blocked (`is_production_ready: False`).

### 8.4 Isolated Experimental Artifacts & Production Preservation
1. **Artifact Paths**:
   - Experimental Model: `backend/models/experimental/rf_experimental_model.pkl`
   - Experimental Pipeline: `backend/models/experimental/experimental_feature_pipeline.pkl`
   - Experimental Manifest: `backend/models/experimental/rf_experimental_manifest.json`
2. **Production Artifact Preservation**:
   - Production model `backend/models/rf_model.pkl` and `feature_pipeline.pkl` were NOT modified.
   - Bit-for-bit SHA-256 hash preservation verified:
     - `rf_model.pkl`: `782354b2f9458eedcd5423cac5600b50cdc14b8cf9c629c96281d51e5370fa0e` (Intact)
     - `feature_pipeline.pkl`: `0ee71c9eed0312ee8c69ca71aaef85600dd1ca597a02d79ecbde969b119432b5` (Intact)
3. Verified via regression tests in `test_experimental_feature_extraction_contract()` and `test_experimental_rf_training_pipeline_and_safety_locks()`.

### 8.5 Milestone 4.2-A: Existing Data Experimental Training Enhancement (Mixed-Label Segregation)
1. **Audit of Answer ID 3 Exclusion in Human-Only Run**:
   - Answer ID 3 (`ans_49c9590db4ae`, Backend Developer, mid) has status `pending_annotation` with 0 rater ratings.
   - In Milestone 4.2's default mode (`include_provisional=False`), records lacking certified human ratings are strictly excluded to preserve ground-truth purity.
2. **Mixed-Label Training Run (`--include-provisional`)**:
   - Encompasses both canonical database records:
     - Answer ID 4: Genuine human rating (score 3.27, `label_source: "genuine_human_annotations"`).
     - Answer ID 3: Provisional rubric rating (score computed via standardized feature rubric, `label_source: "provisional_rubric_heuristic"`).
   - Training counts clearly reported: **1 Genuine Human-Labelled** + **1 Provisional-Labelled** = **2 Total Active Training Rows**.
3. **Separate Mixed-Label Model Artifacts**:
   - Mixed Model: `backend/models/experimental/rf_experimental_mixed_model.pkl`
   - Mixed Pipeline: `backend/models/experimental/experimental_mixed_feature_pipeline.pkl`
   - Mixed Manifest: `backend/models/experimental/rf_experimental_mixed_manifest.json`
   - Status: **`MIXED_LABELS_EXPERIMENTAL`** (`is_production_ready: False`).
4. **Human-Only Model Preservation**:
   - The human-only experimental model `backend/models/experimental/rf_experimental_model.pkl` and its manifest were **NOT overwritten** and remain intact.
5. **Evaluation Truthfulness**:
   $$\text{Evaluation Status} = \text{"NOT\_EVALUABLE"}$$
   - With 2 candidate records and 0 held-out test records, evaluation metrics are not fabricated.
6. **Production Model Immutability**:
   - All production models (`rf_model.pkl`, `feature_pipeline.pkl`, ONNX vision models) remain verified bit-for-bit against baseline SHA-256 hashes.
7. Verified via regression test `test_milestone_4_2_a_mixed_label_experimental_training()`.







