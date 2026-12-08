# Data Collection Instructions & Intake Protocol

## 1. Ethical Guidelines & Informed Consent Protocol

Collecting human speech and video data for machine learning requires adherence to data privacy regulations (GDPR, CCPA) and ethical AI standards.

### Participant Consent Requirements:
1. **Voluntary Participation**: Candidates must opt-in explicitly before any recording begins.
2. **Pseudonymous Ingestion**: Candidate personal identity (full name, email, contact details) must be stored strictly in `dataset_participants` and NEVER propagated into answer records or model training exports.
3. **Right to Withdraw**: Participants may request deletion of their data at any point prior to anonymized model training export.
4. **No Use of Vision Signals as Performance Labels**: Visual metrics (head pose, eye contact, facial expressions) must never be used as surrogate ground truth labels for answer quality. Only content, structure, and verbal delivery are evaluated.

---

## 2. Multi-Role Intake Targets Across 107 Roles

To prevent the future Random Forest model from overfitting to a handful of software engineering roles, data collection must systematically cover the **107 canonical roles** supported in the question catalog.

### Priority Job Families:
1. **Software & Infrastructure**: Software Engineer, Backend Developer, Frontend Developer, DevOps Engineer, Cloud Architect, Site Reliability Engineer.
2. **AI & Data Science**: Machine Learning Engineer, Data Scientist, Data Engineer, AI Research Scientist, NLP Engineer, Computer Vision Engineer.
3. **Cybersecurity**: Security Engineer, Penetration Tester, Information Security Analyst, SOC Analyst.
4. **Product & Project Management**: Product Manager, Technical Program Manager, Scrum Master, Agile Coach.
5. **Business & Domain Specialists**: Quantitative Analyst, Financial Analyst, Marketing Strategist, HR Business Partner.

### Experience Level Balancing:
For each job family, recordings should be stratified:
- **Entry-Level (Junior)**: 30% of target answers.
- **Mid-Level**: 45% of target answers.
- **Senior / Lead**: 25% of target answers.

---

## 3. Recording & Media Specifications

| Parameter | Recommended Specification | Minimum Tolerable Threshold |
|---|---|---|
| **Audio Format** | 16-bit PCM WAV / WebM Opus, 16 kHz or 44.1 kHz | Single-channel 16 kHz, SNR $\ge$ 15 dB |
| **Video Format** | H.264 MP4 / WebM, 720p or 1080p, 30 fps | 480p, 15 fps (for visual telemetry) |
| **Duration** | 45 to 180 seconds per spoken response | $\ge$ 15 seconds (shorter answers typically lack substance) |
| **Transcripts** | Whisper / Whisper-large automatic transcription with human review for technical terms | Verbatim text transcript |

---

## 4. Balanced Quality Tier Representation

An effective scoring model requires training data across the full spectrum of answer quality, not just stellar answers:

```
┌─────────────────────────┬───────────────────────────┬───────────────┐
│ Quality Tier            │ Overall Score Range       │ Target Intake │
├─────────────────────────┼───────────────────────────┼───────────────┤
│ Tier 1: Developing/Low  │ 1.0 – 2.49                │ 25% of dataset│
│ Tier 2: Competent/Mid   │ 2.5 – 3.79                │ 50% of dataset│
│ Tier 3: Exemplary/High  │ 3.8 – 5.00                │ 25% of dataset│
└─────────────────────────┴───────────────────────────┴───────────────┘
```

- Reviewers should encourage mock interviewers to ask difficult follow-up questions to elicit genuine developing-tier responses.
- Synthetic answers or template regurgitations must NOT be passed off as authentic candidate responses.

