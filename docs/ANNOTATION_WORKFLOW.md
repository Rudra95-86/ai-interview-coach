# Human Annotation Workflow & Reviewer Guidelines

## 1. Scope & Objective

This document defines the operational procedures, scoring rubrics, quality gates, and disagreement adjudication workflows for human annotators rating candidate interview responses.

The labels collected through this workflow serve as empirical ground truth for future Random Forest model retraining. Reviewers must maintain objective standards, avoid personal stylistic biases, and evaluate answers strictly according to the 4-dimension rubric.

---

## 2. Four-Dimension Scoring Rubric

Each candidate answer must be independently evaluated on four orthogonal dimensions using continuous or tenth-point ratings on a scale from **0.0 to 5.0**.

### 2.1 Substance (Weight: 35%)
Evaluates core technical depth, behavioral thoroughness, conceptual correctness, and mechanical understanding.
- **5.0 (Exemplary)**: Explains the underlying principles, mechanics, trade-offs, failure modes, and architectural implications with precision.
- **4.0 (Proficient)**: Covers the core concepts and trade-offs accurately; minor omissions in edge cases or secondary failure modes.
- **3.0 (Adequate)**: Provides a functionally correct answer covering high-level ideas, but superficial in architectural depth, performance implications, or trade-offs.
- **2.0 (Developing)**: Contains inaccuracies, conflates terms, or shows weak grasp of essential mechanics.
- **1.0 (Unsatisfactory)**: Factually incorrect claims, severe misunderstandings, or fails to address technical substance.

### 2.2 Relevance (Weight: 25%)
Evaluates directness of addressing the specific interview prompt without deflecting, evading, or rambling into unrelated domains.
- **5.0 (Exemplary)**: Addresses the explicit prompt from the opening sentence; maintains tight, relevant focus throughout.
- **4.0 (Proficient)**: Directly answers the prompt with minor contextual elaboration that remains broadly relevant.
- **3.0 (Adequate)**: Partially addresses the prompt; includes tangential anecdotes or takes considerable time to reach the core question.
- **2.0 (Developing)**: Answers an adjacent or easier question than the one asked; noticeable deflection.
- **1.0 (Unsatisfactory)**: Completely off-topic, refuses to answer, or discusses unrelated concepts.

### 2.3 Supporting Detail (Weight: 25%)
Evaluates the presence of concrete evidence: first-person ownership ("I did X"), quantitative metrics, tool ecosystems, architectural diagrams, and verified outcomes.
- **5.0 (Exemplary)**: Specific tools, first-person actions, and quantified before/after outcomes (e.g. "Reduced p99 latency by 32% using Redis cache-aside").
- **4.0 (Proficient)**: Specific technologies and personal responsibilities stated with qualitative outcomes.
- **3.0 (Adequate)**: Generic tools or team actions mentioned ("We used Docker") without concrete personal ownership or quantified metrics.
- **2.0 (Developing)**: Purely theoretical or passive descriptions; zero personal accountability or metrics.
- **1.0 (Unsatisfactory)**: Vague generalities, buzzword stuffing, or zero verifiable examples.

### 2.4 Clarity (Weight: 15%)
Evaluates structural organization (e.g. STAR method for behavioral, problem-approach-solution for technical), active phrasing, and low verbal disfluency.
- **5.0 (Exemplary)**: Structured opening, logical narrative progression, decisive active verbs, low filler word density.
- **4.0 (Proficient)**: Coherent narrative and clear structure with slight hesitation or minor repetition.
- **3.0 (Adequate)**: Comprehensible but disorganized or rambling; candidate circles back to points repeatedly.
- **2.0 (Developing)**: Hard to follow; fragmented sentences, frequent filler words, or abrupt narrative shifts.
- **1.0 (Unsatisfactory)**: Incoherent, highly fragmented, unintelligible, or inaudible.

---

## 3. Disagreement Detection & Dual Annotation Protocol

1. **Dual Review Allocation**: Every candidate answer selected for the gold benchmark must receive independent evaluations from at least **two distinct annotators** ($A_1$ and $A_2$).
2. **Blind Evaluation**: Reviewer $A_2$ cannot view the scores or justification submitted by reviewer $A_1$ until their own review is submitted.
3. **Disagreement Delta Threshold**:
   $$\Delta_{\text{overall}} = | \text{Score}_{A_1} - \text{Score}_{A_2} |$$
   - **Strong Agreement ($\Delta \le 0.5$)**: Accepted automatically into the benchmark. The composite score is the arithmetic mean.
   - **Moderate Agreement ($0.5 < \Delta \le 1.0$)**: Accepted into the benchmark. Dimensional differences are logged.
   - **High Disagreement ($\Delta > 1.0$)**: Flagged for **Senior Adjudication**. Answer lifecycle status transitions to `disagreement_pending_adjudication`.

---

## 4. Senior Adjudication Workflow

When an answer is in `disagreement_pending_adjudication`:
1. **Adjudicator Assignment**: A designated senior reviewer or domain expert reviews the candidate transcript, audio, and both conflicting annotations.
2. **Authoritative Resolution**: The senior adjudicator submits a final set of rubric scores (`POST /api/v1/dataset/candidate-answers/{id}/adjudicate`).
3. **Mandatory Documentation**: The adjudicator must provide detailed notes explaining why one interpretation was favored or establishing the reconciled consensus.
4. **Audit Immutability**: The resolved scores become the definitive target labels for that answer, and the action is logged permanently to `annotation_audit_logs`.

---

## 5. Unsuitable Answer Handling

If an interview recording or transcript is unusable, reviewers MUST NOT invent a low score (e.g. 1.0). Instead, they must flag the answer using `POST /api/v1/dataset/candidate-answers/{id}/flag-unsuitable`:

### Permitted Rejection Categories:
- `unintelligible`: Audio corruption, microphone clipping, inaudible murmuring, or overlapping loud ambient noise.
- `blank_response`: Silence, immediate skip, or empty transcript.
- `off_topic`: Complete refusal to answer prompt or canned irrelevant monologue.
- `corrupted_audio`: Dropped packets, robotic distortion, or missing media file.
- `plagiarism`: Direct verbatim recitation of known online sample templates without personal contribution.

Flagged answers have scores set to `0.0`, status updated to `flagged_unsuitable`, and are automatically excluded from training splits.

---

## 6. Audit Trail & Score Revision Rules

- **Initial Submissions**: Logged as `action="create"` with snapshot of new scores.
- **Revisions**: Reviewers may revise their score only with an explicit `revision_reason` of at least 5 characters (e.g. "Candidate mentioned Redis cluster during replay at 0:34").
- All revisions are logged in `annotation_audit_logs` capturing `previous_scores`, `new_scores`, timestamp, and annotator ID.
- Revisions without audited justifications are strictly rejected with HTTP 400.

