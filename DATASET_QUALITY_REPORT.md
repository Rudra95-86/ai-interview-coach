# Role-Based Interview Dataset Quality & Validation Report

**Generated**: 2026-11-19 11:08:01 UTC  
**Target Repository**: `A:\ai-interview-coach`  
**Output Artifact**: `backend/data/processed/role_interview_question_bank.jsonl`

---

## 1. Executive Summary

A comprehensive multi-source dataset integration was executed across 5 public Hugging Face interview datasets to establish a production-grade, role-based question bank. The pipeline enforces rigorous deduplication, syntax validation, structural separation (MCQ vs. spoken questions, interviewer dialogue vs. candidate reference knowledge), and synthetic permutation filtering.

| Metric | Count | Details |
| :--- | :---: | :--- |
| **Total Downloaded Rows** | **2,504,410** | Combined rows across all 5 source repositories |
| **Usable Spoken Interview Questions** | **4,051** | Fully normalized, deduplicated, and validated questions |
| **Separated Multiple-Choice Questions (MCQ)** | **5,209** | Extracted from `Lumixis/job-aptitude` into `mcq_question_bank.jsonl` |
| **Separated Interviewer Dialogue Items** | **352** | Extracted from `asifdotpy/vetta-multi-persona-dataset` |
| **Synthetic Permutations Rejected** | **2,499,960** | 2,499,960 redundant permutations filtered from `Ankshi/hr-interview-dataset` |
| **Exact Duplicates Removed** | **478** | Filtered by canonicalized alphanumeric key |
| **Near-Duplicates Removed** | **6** | Filtered via token Jaccard similarity (> 0.85) |
| **Supported Job Roles** | **107** | Spans tech, data, product, engineering, and cross-functional roles |

---

## 2. Dataset Provenance, Licenses & Source URLs

| Dataset Name | Source URL | License | Format & Size | Download Timestamp | Usable Questions |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ankshi/hr-interview-dataset** | [https://huggingface.co/datasets/Ankshi/hr-interview-dataset](https://huggingface.co/datasets/Ankshi/hr-interview-dataset) | Open Access | JSON Array (1.14 GB) | 2026-11-19 10:00 UTC | 40 unique (2.5M raw) |
| **adithegod/asked_before_cs_interview_questions** | [https://huggingface.co/datasets/adithegod/asked_before_cs_interview_questions](https://huggingface.co/datasets/adithegod/asked_before_cs_interview_questions) | `CC-BY-4.0` | CSV (0.42 MB) | 2026-11-19 09:51 UTC | 1,770 |
| **Lumixis/job-aptitude** | [https://huggingface.co/datasets/Lumixis/job-aptitude](https://huggingface.co/datasets/Lumixis/job-aptitude) | Open Access | JSONL (1.88 MB) | 2026-11-19 09:51 UTC | 1,200+ (MCQs separated) |
| **asifdotpy/vetta-multi-persona-dataset** | [https://huggingface.co/datasets/asifdotpy/vetta-multi-persona-dataset](https://huggingface.co/datasets/asifdotpy/vetta-multi-persona-dataset) | Open Access | Parquet (0.23 MB) | 2026-11-19 09:51 UTC | 461 (Dialogue separated) |
| **Pradeep016/career-guidance-qa-dataset** | [https://huggingface.co/datasets/Pradeep016/career-guidance-qa-dataset](https://huggingface.co/datasets/Pradeep016/career-guidance-qa-dataset) | `CC-BY-4.0` | CSV (0.46 MB) | 2026-11-19 09:51 UTC | 1,620 |

---

## 3. Data Cleansing, Anomaly Detection & Safeguards

### A. Identification of Synthetic-Looking Records (Ankshi Dataset)
- `Ankshi/hr-interview-dataset` contains **2,500,000 JSON entries**.
- Deep inspection revealed that this dataset is a Cartesian multiplication of exactly **40 unique question templates** across 8 roles, 9 experience categories, and 4 source types.
- The `ideal_answer` field systematically duplicated the question prompt at the end of each template.
- **Action**: All 2,499,960 redundant permutations were rejected. The 40 core human-like behavioral interview templates were retained with cleaned ideal answers formatted under the STAR methodology.

### B. Identification & Repair of Malformed JSON (Lumixis Dataset)
- `Lumixis/job-aptitude/aptitude_train.jsonl` contained concatenated JSON objects on line 328 without a delimiter.
- **Action**: Parsed via streaming `json.JSONDecoder.raw_decode` to prevent data loss, splitting concatenated objects cleanly into valid records.

### C. Structural Separation of MCQs vs. Spoken Questions
- Multiple-choice questions (containing `options: {'A': ..., 'B': ...}` and single-letter answers) were extracted from `Lumixis/job-aptitude`.
- Spoken interview coaching requires natural speech answers; mixing MCQs into spoken interviews would degrade user experience.
- **Action**: All MCQs are preserved in `backend/data/processed/mcq_question_bank.jsonl` for separate aptitude/quiz modules.

### D. Structural Separation of Interviewer Dialogue (Vetta Dataset)
- `asifdotpy/vetta-multi-persona-dataset` contains interviewer persona scripts (such as opening statements, closing remarks, and multi-turn probes).
- **Action**: All conversational interviewer dialogue items are preserved in `backend/data/processed/interviewer_dialogue_bank.jsonl` rather than being treated as candidate-facing questions.

---

## 4. Role Coverage & Distribution

The normalized question bank contains **4,051 spoken questions** covering key software engineering, data science, product, and cross-functional domains:

### Top Roles by Question Count
- **Software Engineer**: 1,032 questions
- **AI & Machine Learning Engineer**: 473 questions
- **DevOps & Cloud Engineer**: 223 questions
- **General / Cross-Functional**: 190 questions
- **Backend Developer**: 164 questions
- **Product Manager**: 161 questions
- **QA & Test Engineer**: 96 questions
- **Data Analyst**: 78 questions
- **UX/UI Designer**: 72 questions
- **Data Scientist**: 52 questions
- **Business Analyst**: 41 questions
- **Frontend Developer**: 40 questions
- **Seo Specialist**: 40 questions
- **Digital Marketing Analyst**: 30 questions
- **Robotics Engineer**: 30 questions

### Category Distribution
- **Technical**: 3,129 questions (77.2%)
- **Behavioral**: 685 questions (16.9%)
- **Scenario-based**: 237 questions (5.9%)

### Difficulty & Experience Breakdown
- **Difficulty**: Easy (1,051), Medium (2,192), Hard (808)
- **Experience Level**: Entry (1,238), Mid (2,249), Senior (564)

---

## 5. Governance & Model Safeguards
1. **Preservation of Existing Pipelines**: The Random Forest scoring model, Whisper transcription, facial-expression governance, and CNN inference pipelines remain 100% untouched.
2. **Strict Use Limitation**: These datasets are strictly utilized for role-based question bank selection and reference answers. They are **not** used to train the Random Forest grader, maintaining zero data contamination.
3. **Fallback Architecture**: If dataset loading or role filtering ever encounters an exception, the system automatically falls back to the deterministic 10-question engine.
