# Dataset Schema Design Specification

## 1. Executive Overview

This document specifies the database architecture, schema definitions, mathematical rubric calculations, and data isolation policies for the **Human-Labelled Candidate Answer Dataset Pipeline** in the AI Interview Coach platform.

The system is designed to provide high-fidelity, role-aware, human-annotated interview answer transcripts to support future Random Forest scoring model retraining. It strictly enforces:
- Complete isolation of Personally Identifiable Information (PII).
- A standardized 4-dimension scoring rubric mathematically aligned with downstream scoring features.
- Full provenance, revision tracking, and auditability for every score change.
- Multi-annotator disagreement detection and senior adjudication workflows.
- Absolute separation between question banks and candidate evaluation labels.

---

## 2. Entity-Relationship Architecture

The data architecture separates sensitive participant records from pseudonymous interview responses, annotations, and audit logs:

```
[Participant] (PII Registry)
     │ 1
     │
     │ 1..N
     ▼
[CandidateAnswer] (Anonymized Answer Data)
     │ 1
     │
     │ 1..N
     ▼
[AnswerAnnotation] (Rubric Dimension Scores)
     │ 1
     │
     │ 1..N
     ▼
[AnnotationAuditLog] (Append-only Revision Trail)
```

### Table Definitions

#### 2.1 `dataset_participants` (PII Registry)
Strictly isolated from ML feature extraction pipelines and training data exports.
| Column | Type | Constraints | Description |
|---|---|---|---|
| `participant_id` | `VARCHAR(36)` / `UUID` | Primary Key | Pseudonymous UUID generated upon registration. |
| `name` | `VARCHAR(255)` | Not Null | Real candidate full name (PII). |
| `email` | `VARCHAR(255)` | Unique, Indexed | Candidate contact email (PII). |
| `consent_form_version` | `VARCHAR(50)` | Default `'v1.0'` | Version of informed consent agreed to. |
| `consent_date` | `TIMESTAMP` | Default UTC now | Timestamp of consent verification. |

#### 2.2 `candidate_answers` (Interview Data)
Stores anonymized candidate responses linked only by the pseudonymous `participant_id`.
| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | `INTEGER` | Primary Key, Auto-increment | Internal surrogate identifier. |
| `answer_uid` | `VARCHAR(64)` | Unique, Indexed | Public alphanumeric identifier (e.g., `ans_a1b2c3d4e5f6`). |
| `participant_id` | `VARCHAR(36)` / `UUID` | Foreign Key (`dataset_participants`) | Anonymous candidate linkage. |
| `question_id` | `VARCHAR(64)` | Indexed, Nullable | Canonical question bank identifier. |
| `question_text` | `TEXT` | Not Null | Verbatim prompt presented to the candidate. |
| `target_role` | `VARCHAR(120)` | Not Null, Indexed | Canonical job role (1 of 107 supported roles). |
| `experience_level` | `VARCHAR(30)` | Not Null, Indexed | Expected level: `entry`, `mid`, or `senior`. |
| `interview_category` | `VARCHAR(50)` | Not Null, Indexed | `Technical`, `Behavioral`, or `Scenario-based`. |
| `difficulty` | `VARCHAR(30)` | Default `'medium'` | Question complexity rating (`easy`, `medium`, `hard`). |
| `transcript` | `TEXT` | Not Null | Full candidate spoken answer transcript. |
| `duration_seconds` | `FLOAT` | Default `0.0` | Spoken answer duration. |
| `audio_path` | `VARCHAR(500)` | Nullable | Local file path to raw recording (if retained). |
| `video_path` | `VARCHAR(500)` | Nullable | Local file path to raw visual session. |
| `source` | `VARCHAR(100)` | Default `'pilot_interview_session'` | Provenance source (e.g. pilot study, mock interview). |
| `consent_version` | `VARCHAR(50)` | Default `'v1.0'` | Verifiable consent release tag. |
| `status` | `VARCHAR(30)` | Default `'pending_annotation'` | Lifecycle state (see Section 4). |
| `created_at` | `TIMESTAMP` | Default UTC now | Record ingestion timestamp. |

#### 2.3 `answer_annotations` (Human Evaluations)
Stores independent 4-dimension rubric evaluations submitted by verified reviewers.
| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | `INTEGER` | Primary Key, Auto-increment | Annotation surrogate identifier. |
| `annotation_uid` | `VARCHAR(64)` | Unique, Indexed | Public annotation ID (`ann_f1e2d3c4b5a6`). |
| `answer_id` | `INTEGER` | Foreign Key (`candidate_answers.id`) | Target candidate response. |
| `annotator_id` | `VARCHAR(100)` | Not Null, Indexed | Reviewer ID or pseudonymous code. |
| `rubric_version` | `VARCHAR(50)` | Default `'interview-rubrics-v2'` | Rubric definition version. |
| `substance_score` | `FLOAT` | Check `[0.0, 5.0]` | Depth of technical/behavioral concepts (35%). |
| `relevance_score` | `FLOAT` | Check `[0.0, 5.0]` | Directness addressing the prompt (25%). |
| `supporting_detail_score` | `FLOAT` | Check `[0.0, 5.0]` | Concrete examples, metrics, architecture (25%). |
| `clarity_score` | `FLOAT` | Check `[0.0, 5.0]` | Structural organization and conciseness (15%). |
| `overall_score` | `FLOAT` | Check `[0.0, 5.0]` | Weighted overall rubric composite score. |
| `justification` | `TEXT` | Nullable | Detailed textual evaluation feedback. |
| `status` | `VARCHAR(30)` | Default `'submitted'` | State: `draft`, `submitted`, `flagged_unsuitable`, `adjudicated`. |
| `unsuitable_reason` | `VARCHAR(100)` | Nullable | Reason if flagged unsuitable (e.g. `unintelligible`, `off_topic`). |
| `is_adjudicated` | `BOOLEAN` | Default `False` | True if established via senior adjudication. |
| `adjudicator_id` | `VARCHAR(100)` | Nullable | ID of senior reviewer resolving disagreement. |
| `adjudication_notes` | `TEXT` | Nullable | Justification for resolved score. |
| `created_at` | `TIMESTAMP` | Default UTC now | Initial submission timestamp. |
| `updated_at` | `TIMESTAMP` | Default UTC now | Timestamp of latest revision. |

#### 2.4 `annotation_audit_logs` (Revision Trail)
Immutable ledger tracking all additions, score updates, flags, and adjudications.
| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | `INTEGER` | Primary Key, Auto-increment | Log identifier. |
| `annotation_id` | `INTEGER` | Foreign Key (`answer_annotations.id`) | Target annotation. |
| `annotator_id` | `VARCHAR(100)` | Not Null | Actor performing the modification. |
| `action` | `VARCHAR(50)` | Not Null | `create`, `update`, `flag`, or `adjudicate`. |
| `previous_scores` | `TEXT` | JSON Nullable | Snapshot of scores before update. |
| `new_scores` | `TEXT` | JSON Nullable | Snapshot of new scores. |
| `revision_reason` | `TEXT` | Not Null (min 5 chars) | Audited mandatory explanation for change. |
| `timestamp` | `TIMESTAMP` | Default UTC now | Modification timestamp. |

---

## 3. Four-Dimension Rubric Specification

All candidate evaluation scores are bounded strictly between **0.0 and 5.0** and combined via weighted linear interpolation:

$$\text{Overall Score} = \text{round}\Big(0.35 \times \text{Substance} + 0.25 \times \text{Relevance} + 0.25 \times \text{Supporting Detail} + 0.15 \times \text{Clarity},\; 2\Big)$$

### Mathematical Properties:
1. **Bounded Range**: $\forall s \in [0.0, 5.0]$, $\text{Overall Score} \in [0.0, 5.0]$.
2. **Convexity**: Weights sum to exactly $1.00$ ($0.35 + 0.25 + 0.25 + 0.15 = 1.00$).
3. **Monotonicity**: An increase in any dimension strictly increases the overall score.
4. **Target Variable Alignment**: In `backend/scripts/train_model.py`, the target regression variable `target_overall_score` has `mean: 3.28, min: 1.0, max: 5.0`. The rubric's 0.0-5.0 composite score aligns directly with this downstream model target.

---

## 4. Lifecycle States

Candidate answers progress through defined lifecycle states:

```mermaid
stateDiagram-v2
    [*] --> pending_annotation: Ingestion
    pending_annotation --> partially_annotated: 1st Annotation Submitted
    pending_annotation --> flagged_unsuitable: Corrupted Audio / Off-Topic Flagged
    partially_annotated --> fully_annotated: 2nd Annotation Submitted (Delta <= 1.0)
    partially_annotated --> disagreement_pending_adjudication: 2nd Annotation Submitted (Delta > 1.0)
    disagreement_pending_adjudication --> adjudicated: Senior Reviewer Adjudication
    fully_annotated --> [*]
    adjudicated --> [*]
```

1. `pending_annotation`: Ingested response awaiting review.
2. `partially_annotated`: Evaluated by exactly one reviewer.
3. `fully_annotated`: Evaluated by two independent reviewers with score delta $\le 1.0$.
4. `disagreement_pending_adjudication`: Evaluated by two reviewers with overall score delta $> 1.0$.
5. `adjudicated`: Resolved by a designated senior reviewer with audited notes.
6. `flagged_unsuitable`: Marked as invalid, blank, or unintelligible. Zeroed scores, excluded from training splits.

---

## 5. PII Isolation & Privacy Guarantees

1. **No External PII Propagation**: API endpoints (`/candidate-answers/`, `/coverage`, `/training-readiness`, `/export`) never serialize names or email addresses.
2. **Anonymous Foreign Keys**: The only bridge between the PII registry and candidate responses is the UUID (`participant_id`).
3. **Data Export Sanitization**: Export bundles output to `data/annotations/candidate_answers_<version>.jsonl` contain only pseudonymous candidate tokens, canonical question IDs, text, and numerical scores.
4. **Separation of Question Datasets**: Raw interview question datasets (`Lumixis/job-aptitude`, `asifdotpy/vetta`, etc.) serve purely as interview prompts and benchmark baselines; reference answers are never confused with candidate evaluation labels.

