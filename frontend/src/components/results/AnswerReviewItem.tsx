import React, { useState, useEffect } from 'react';
import {
  ChevronDown,
  ChevronUp,
  CheckCircle2,
  AlertCircle,
  RotateCcw,
  Camera,
  Play,
  Edit3,
  Check,
  Loader2,
  ShieldCheck,
  ArrowRight,
  HelpCircle,
  Smile,
} from 'lucide-react';
import api from '../../lib/api';
import { GlowingEffect } from '../ui/glowing-effect';

export interface ExpressionAnalysis {
  answer_id?: string | number;
  dominant_expression?: string | null;
  eligible_frame_count?: number;
  analysis_status?: string;
  status?: string;
  analyzed_frames?: number;
  distribution?: Record<string, number>;
  mean_probabilities?: Record<string, number>;
  model_version?: string;
  validation_status?: string;
  message?: string;
  disclaimer?: string;
}

export interface AnswerMetrics {
  word_count?: number;
  duration_seconds?: number | null;
  words_per_minute?: number | null;
  filler_count?: number;
  filler_rate_per_minute?: number | null;
  fillers?: Record<string, number>;
  nlp_scores?: Record<string, number>;
  visual_analysis?: {
    status?: string;
    face_visibility_pct?: number;
    forward_orientation_pct?: number;
    camera_gaze_proxy_pct?: number;
    sampled_frames?: number;
    message?: string;
    dominant_expression?: string | null;
    expression_analysis?: ExpressionAnalysis;
  };
  transcription?: {
    status?: string;
    source?: string;
    server_status?: string;
    message?: string;
  };
  scoring?: {
    status?: string;
    message?: string;
    missing_features?: string[];
  };
  speech_analysis?: {
    status?: string;
    speech_pause_ratio?: number | null;
    speech_pitch_variance?: number | null;
    speech_energy_variance?: number | null;
    message?: string;
  };
  difficulty?: string;
}

export interface FrameworkComponent {
  code: string;
  label: string;
  title: string;
  prompt: string;
  status: 'Evidence found' | 'Needs more detail' | 'Not assessed';
  excerpt?: string | null;
  explanation: string;
  suggestion?: string | null;
}

export interface FrameworkAnalysis {
  framework_type: 'star' | 'technical' | 'situational' | string;
  framework_name: string;
  summary: string;
  components: FrameworkComponent[];
}

export interface RubricDiagnosticItem {
  dimension: string;
  label: string;
  score: number;
  scale: number;
  weight_pct: number;
  rule: string;
  evidence_detected: string[];
  evidence_missing: string[];
  explanation: string;
  limitation: string;
}

export interface AnswerFeedback {
  answer_status?: 'answered' | 'not_answered';
  what_worked?: string[];
  what_to_improve?: string[];
  suggestion?: string;
  structure?: Record<string, boolean>;
  structure_applicable?: boolean;
  structure_assessed?: boolean;
  framework_analysis?: FrameworkAnalysis;
  rubric_diagnostics?: RubricDiagnosticItem[];
  accuracy_assessment?: {
    status?:
      | 'verified'
      | 'inconsistent'
      | 'unverifiable'
      | 'not_applicable'
      | 'unavailable'
      | 'consistent'
      | 'issues_found'
      | 'uncertain'
      | 'not_assessed';
    explanation?: string;
    claims_to_verify?: string[];
  };
  score_breakdown?: {
    relevance: number;
    substance: number;
    supporting_detail: number;
    clarity: number;
  } | null;
  score_basis?: string;
  evaluation_method?: 'gemini' | 'transcript_heuristic' | 'not_evaluated';
  verbal_confidence_score?: number | null;
  verbal_confidence_observations?: string[];
  rubric?: {
    version?: string;
    category?: string;
    criteria?: Array<{ key: string; label: string; description: string }>;
  };
  evidence?: Array<{
    criterion: string;
    status: 'directly_observed' | 'inferred' | 'unavailable';
    excerpt?: string | null;
    finding: string;
    why_it_matters: string;
    confidence?: 'low' | 'medium' | 'high';
    limitation?: string;
  }>;
  assessment_summary?: string;
  practice_task?: string;
  retry_goal?: string;
  answer_outline?: string[];
  improved_example?: {
    label?: string;
    text?: string;
  };
  transcript_quality?: {
    status?: 'good' | 'fair' | 'poor';
    needs_review?: boolean;
    issues?: string[];
    warning?: string | null;
  };
}

export interface InterviewAnswer {
  id?: number;
  question_text: string;
  transcript: string;
  score: number | null;
  evaluation_status?: 'queued' | 'processing' | 'completed' | 'partial' | 'failed';
  transcription_retry_available?: boolean;
  metrics?: AnswerMetrics;
  feedback?: AnswerFeedback;
  recording_urls?: string[];
  recording_available?: boolean;
  dominant_expression?: string | null;
  expression_analysis?: ExpressionAnalysis;
  original_attempt?: {
    transcript: string;
    score: number | null;
    metrics?: AnswerMetrics;
    feedback?: AnswerFeedback;
  } | null;
  retry_comparison?: {
    original_score: number;
    retry_score: number;
    score_change: number;
  } | null;
  follow_ups?: Array<{
    question: string;
    transcript: string;
    duration_seconds?: number | null;
    order?: number;
    source?: string;
  }>;
}

interface AnswerReviewItemProps {
  answer: InterviewAnswer;
  index: number;
  interviewId: number;
  isExpanded: boolean;
  onToggleExpand: () => void;
  onSaveTranscript: (answer: InterviewAnswer, newTranscript: string) => Promise<void>;
  onRetryTranscription: (answer: InterviewAnswer) => Promise<void>;
  onReevaluateAnswer: (answer: InterviewAnswer) => Promise<void>;
  isSavingTranscript: boolean;
  isRetryingTranscription: boolean;
  isReevaluating: boolean;
  runningManualReview: boolean;
}

function AnswerVideoPlayer({ url, label }: { url: string; label: string }) {
  const [objectUrl, setObjectUrl] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [loaded, setLoaded] = useState(false);

  const loadRecording = async () => {
    if (objectUrl) return;
    setLoading(true);
    setError('');
    try {
      const response = await api.get<Blob>(url, { responseType: 'blob' });
      const created = URL.createObjectURL(response.data);
      setObjectUrl(created);
      setLoaded(true);
    } catch {
      setError('Could not load camera recording.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    return () => {
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [objectUrl]);

  return (
    <div className="rounded border border-[#DCE3ED] bg-[#0A1628] p-3 text-slate-100">
      <div className="flex items-center justify-between mb-2 text-xs">
        <span className="flex items-center gap-1.5 font-medium text-slate-300">
          <Camera className="h-3.5 w-3.5 text-blue-400" /> {label}
        </span>
        {!loaded && !loading && (
          <button
            onClick={loadRecording}
            className="inline-flex items-center gap-1 text-[11px] font-semibold text-blue-400 hover:text-blue-300"
          >
            <Play className="h-3 w-3" /> Load playback
          </button>
        )}
      </div>

      {objectUrl ? (
        <video
          src={objectUrl}
          controls
          playsInline
          className="w-full max-h-56 rounded bg-black"
        />
      ) : loading ? (
        <div className="flex h-24 items-center justify-center gap-2 text-xs text-slate-400">
          <Loader2 className="h-4 w-4 animate-spin text-blue-400" />
          <span>Retrieving session recording…</span>
        </div>
      ) : error ? (
        <div className="flex h-16 items-center justify-between px-3 text-xs text-red-400 bg-red-950/20 rounded">
          <span>{error}</span>
          <button
            onClick={loadRecording}
            className="rounded border border-red-700/50 px-2 py-0.5 text-white hover:bg-red-900/30"
          >
            Retry
          </button>
        </div>
      ) : (
        <div
          onClick={loadRecording}
          className="flex h-20 items-center justify-center cursor-pointer rounded bg-slate-800/60 hover:bg-slate-800 transition-colors text-xs text-slate-300 gap-2"
        >
          <Play className="h-4 w-4 text-blue-400" />
          <span>Click to stream webcam recording</span>
        </div>
      )}
    </div>
  );
}

export const AnswerReviewItem: React.FC<AnswerReviewItemProps> = ({
  answer,
  index,
  isExpanded,
  onToggleExpand,
  onSaveTranscript,
  onRetryTranscription,
  isSavingTranscript,
  isRetryingTranscription,
}) => {
  const feedback = answer.feedback || {};
  const metrics = answer.metrics || {};
  const [isEditingTranscript, setIsEditingTranscript] = useState(false);
  const [draftTranscript, setDraftTranscript] = useState(answer.transcript);
  const [editError, setEditError] = useState('');

  const percent = answer.score !== null ? Math.round(answer.score * 20) : null;
  const isAiScored = feedback.evaluation_method === 'gemini';
  const hasUsableText = Boolean(
    answer.transcript?.trim() &&
      !/^no (?:transcript|response) recorded\.?$/i.test(answer.transcript.trim())
  );

  const rubricCategory = feedback.rubric?.category || 'general';
  const framework = feedback.framework_analysis;
  const rubricDiagnostics = feedback.rubric_diagnostics || [];

  const handleSaveTranscript = async () => {
    if (!draftTranscript.trim()) {
      setEditError('Transcript cannot be blank.');
      return;
    }
    setEditError('');
    try {
      await onSaveTranscript(answer, draftTranscript.trim());
      setIsEditingTranscript(false);
    } catch {
      setEditError('Failed to save corrected transcript.');
    }
  };

  const getCategoryLabel = (category: string) => {
    switch (category) {
      case 'behavioral':
        return 'Behavioral (STAR)';
      case 'technical':
        return 'Technical Design';
      case 'conceptual':
        return 'Conceptual Knowledge';
      case 'situational':
      case 'problem_solving':
        return 'Situational Decision';
      case 'project_based':
        return 'Project Case Study';
      default:
        return 'Core Competency';
    }
  };

  const getScoreColor = (pct: number | null) => {
    if (pct === null) return 'text-[#64748B] dark:text-[#8FA1BA]';
    if (pct >= 75) return 'text-[#2563EB] dark:text-[#7DB2FF]';
    if (pct >= 60) return 'text-[#0D9488] dark:text-[#5EEAD4]';
    if (pct >= 50) return 'text-amber-600 dark:text-amber-400';
    return 'text-rose-600 dark:text-rose-400';
  };

  const expressionAnalysis = answer.expression_analysis || metrics.visual_analysis?.expression_analysis;
  const dominantExpression = answer.dominant_expression || expressionAnalysis?.dominant_expression;
  const isClipEligible = Boolean(dominantExpression) && expressionAnalysis?.analysis_status !== 'insufficient_evidence';

  // Use backend transcript_quality when present, with a read-only fallback for pre-5.7 persisted records
  const transcriptQuality = (() => {
    if (feedback.transcript_quality) return feedback.transcript_quality;
    const text = (answer.transcript || '').trim();
    const words = text ? text.split(/\s+/) : [];
    const garbleRe = /\b(?:taste shoot|diffraction rate|multiton|gasing|last in the middle|rubik)\b/i;
    const hasPunct = /[.!?]/.test(text);
    const legacyIssues: string[] = [];
    if (words.length >= 45 && !hasPunct) {
      legacyIssues.push('Long unpunctuated speech-to-text output.');
    }
    if (garbleRe.test(text)) {
      legacyIssues.push('Possible speech-to-text word substitution detected.');
    }
    if (legacyIssues.length > 0) {
      return {
        status: 'poor' as const,
        needs_review: true,
        issues: legacyIssues,
        warning:
          'Your transcript may not accurately represent your spoken answer. Please review it before relying on this assessment.',
      };
    }
    return undefined;
  })();

  return (
    <div
      id={`answer-${index}`}
      className={`relative rounded-xl border transition-colors duration-150 ${
        isExpanded
          ? 'border-[#2563EB]/50 dark:border-[#60A5FA]/50 bg-white/95 dark:bg-[#101722]/85 backdrop-blur-md shadow-xs'
          : 'border-[#DCE3ED] dark:border-[#243247] bg-white/85 dark:bg-[#101722]/85 backdrop-blur-md hover:border-[#BFDBFE] dark:hover:border-[#263B57]'
      }`}
    >
      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
      {/* 1. Header Summary Row */}
      <div
        onClick={onToggleExpand}
        className="flex items-center justify-between p-4 sm:p-5 cursor-pointer select-none gap-3 hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 transition-colors rounded-xl"
      >
        <div className="flex items-start gap-3.5 min-w-0">
          <span className="inline-flex h-6 w-7 shrink-0 items-center justify-center rounded-md border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#1746A2]/20 text-[#172033] dark:text-[#E6F0FF] font-mono font-semibold text-xs">
            Q{index + 1}
          </span>
          <div className="min-w-0">
            <h3 className="text-sm font-semibold text-[#172033] dark:text-[#E6F0FF] leading-snug line-clamp-2">
              {answer.question_text}
            </h3>
            <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[#64748B] dark:text-[#8FA1BA]">
              <span className="inline-flex items-center rounded-md border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#1746A2]/20 px-2 py-0.5 text-[10px] font-medium text-[#334155] dark:text-[#A6B4C8]">
                {getCategoryLabel(rubricCategory)}
              </span>
              {transcriptQuality?.needs_review && (
                <span className="inline-flex items-center gap-1 rounded-md border border-amber-300 dark:border-amber-700/60 bg-amber-50 dark:bg-amber-950/40 px-2 py-0.5 text-[10px] font-semibold text-amber-800 dark:text-amber-300">
                  <AlertCircle className="h-3 w-3" /> Transcript needs review
                </span>
              )}
              <span>{metrics.word_count ?? 0} words</span>
              {metrics.words_per_minute !== null && metrics.words_per_minute !== undefined && (
                <>
                  <span>·</span>
                  <span>{Math.round(metrics.words_per_minute)} WPM</span>
                </>
              )}
              {metrics.filler_count !== undefined && (
                <>
                  <span>·</span>
                  <span>{metrics.filler_count} fillers</span>
                </>
              )}
              {answer.recording_urls && answer.recording_urls.length > 0 && (
                <>
                  <span>·</span>
                  <span className="inline-flex items-center gap-1 text-[#2563EB] dark:text-[#7DB2FF] font-medium">
                    <Camera className="h-3 w-3" /> Video recorded
                  </span>
                </>
              )}
              {expressionAnalysis && (
                <>
                  <span>·</span>
                  <span
                    className={`inline-flex items-center gap-1 font-medium ${
                      isClipEligible ? 'text-[#2563EB] dark:text-[#7DB2FF]' : 'text-[#64748B] dark:text-[#8FA1BA]'
                    }`}
                  >
                    <Smile className="h-3 w-3" />
                    {isClipEligible ? dominantExpression : 'Insufficient visual evidence'}
                  </span>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Right Summary: Method, Score, Expand Icon */}
        <div className="flex items-center gap-3 shrink-0">
          <span
            className={`hidden md:inline-flex items-center rounded-md px-2 py-0.5 text-[10px] font-semibold border ${
              isAiScored
                ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border-[#BFDBFE] dark:border-[#243247]'
                : 'bg-[#EDF2F8] dark:bg-[#172233]/75 text-[#475569] dark:text-[#A6B4C8] border-[#DCE3ED] dark:border-[#243247]'
            }`}
          >
            {isAiScored ? 'Gemini AI Verified' : 'Local NLP Heuristic'}
          </span>

          <div className="text-right pl-2">
            <div className="flex items-baseline justify-end gap-1">
              <span className={`text-base font-bold ${getScoreColor(percent)}`}>
                {percent !== null ? percent : '--'}
              </span>
              <span className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">/ 100</span>
            </div>
            <span className="text-[10px] text-[#64748B] dark:text-[#8FA1BA] block font-mono">
              {answer.score !== null ? `${answer.score.toFixed(1)} / 5.0` : 'Pending'}
            </span>
          </div>

          <div className="text-[#64748B] dark:text-[#8FA1BA] pl-1">
            {isExpanded ? (
              <ChevronUp className="h-4 w-4" />
            ) : (
              <ChevronDown className="h-4 w-4" />
            )}
          </div>
        </div>
      </div>

      {/* 2. Expanded Details Workspace */}
      {isExpanded && (
        <div className="border-t border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8]/70 dark:bg-[#05070C]/60 p-4 sm:p-6 space-y-5 rounded-b-xl">
          {/* Full-width Transcript Quality Warning Banner (Ref Image 2) */}
          {transcriptQuality?.needs_review && (
            <div className="rounded-xl border border-amber-300 dark:border-amber-700/60 bg-amber-50 dark:bg-amber-950/40 p-3.5 text-xs text-amber-900 dark:text-amber-200 flex items-start justify-between gap-3">
              <div className="flex items-start gap-2.5">
                <AlertCircle className="h-4 w-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
                <div className="space-y-0.5">
                  <p className="font-semibold">
                    Transcript Quality Warning:{' '}
                    {transcriptQuality.warning ||
                      'Your transcript may not accurately represent your spoken answer. Please review it before relying on this assessment.'}
                  </p>
                  {transcriptQuality.issues && transcriptQuality.issues.length > 0 && (
                    <p className="text-[11px] opacity-90">
                      Detected: {transcriptQuality.issues.join(' ')}
                    </p>
                  )}
                </div>
              </div>
              {!isEditingTranscript && answer.id && (
                <button
                  type="button"
                  onClick={() => {
                    setDraftTranscript(answer.transcript);
                    setIsEditingTranscript(true);
                    setEditError('');
                  }}
                  className="shrink-0 rounded-lg border border-amber-300 dark:border-amber-700 bg-white/80 dark:bg-[#172233]/75 px-2.5 py-1 text-[11px] font-semibold text-amber-900 dark:text-amber-200 hover:bg-white dark:hover:bg-[#1C293B]/75"
                >
                  Review &amp; Edit
                </button>
              )}
            </div>
          )}

          {/* 2-Column Workspace: Transcript (Left) + Rubric Breakdown (Right) (Ref Image 2) */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* SECTION A: Candidate Transcript & Recordings */}
          <section className="lg:col-span-7 rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-4 sm:p-5">
            <div className="flex items-center justify-between pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
              <h4 className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">
                Your Answer (Transcript)
              </h4>
              {!isEditingTranscript && answer.id && (
                <button
                  onClick={() => {
                    setDraftTranscript(answer.transcript);
                    setIsEditingTranscript(true);
                    setEditError('');
                  }}
                  className="inline-flex items-center gap-1 text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:underline"
                >
                  <Edit3 className="h-3 w-3" /> Edit transcript
                </button>
              )}
            </div>

            <div className="pt-3">

              {isEditingTranscript ? (
                <div className="space-y-3">
                  <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                    Correct speech recognition errors in the transcript. Edited text is preserved and distinguished from the automated transcription.
                  </p>
                  <textarea
                    rows={5}
                    value={draftTranscript}
                    onChange={(e) => setDraftTranscript(e.target.value)}
                    className="w-full rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3 text-xs text-[#172033] dark:text-[#E6F0FF] leading-relaxed focus:border-[#2563EB] dark:focus:border-[#60A5FA] focus:outline-none focus:ring-1 focus:ring-[#2563EB] dark:focus:ring-[#7DB2FF]"
                  />
                  {editError && <p className="text-xs text-rose-600 dark:text-rose-400">{editError}</p>}
                  <div className="flex items-center gap-2">
                    <button
                      disabled={isSavingTranscript}
                      onClick={handleSaveTranscript}
                      className="inline-flex items-center gap-1 rounded-lg bg-[#3B82F6] hover:bg-[#3B82F6] px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
                    >
                      {isSavingTranscript ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Check className="h-3 w-3" />
                      )}
                      Save & Re-evaluate
                    </button>
                    <button
                      onClick={() => {
                        setIsEditingTranscript(false);
                        setEditError('');
                      }}
                      className="rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#172233]/75 px-3 py-1.5 text-xs font-medium text-[#334155] dark:text-[#A6B4C8] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              ) : (
                <div className="space-y-3">
                  <div className="bg-[#EDF2F8] dark:bg-[#172233]/75 border border-[#DCE3ED] dark:border-[#243247] rounded-lg p-3.5 text-xs text-[#172033] dark:text-[#E6F0FF] leading-relaxed font-sans whitespace-pre-wrap">
                    "{answer.transcript || 'No transcript recorded.'}"
                  </div>

                  {!hasUsableText && answer.transcription_retry_available && (
                    <div className="flex items-center gap-2">
                      <button
                        disabled={isRetryingTranscription}
                        onClick={() => onRetryTranscription(answer)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-[#BFDBFE] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md px-3 py-1 text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:bg-[#DCE8FA] dark:hover:bg-[#1C293B]/75 disabled:opacity-50"
                      >
                        {isRetryingTranscription ? (
                          <Loader2 className="h-3 w-3 animate-spin" />
                        ) : (
                          <RotateCcw className="h-3 w-3" />
                        )}
                        Retry Audio Transcription
                      </button>
                    </div>
                  )}

                  {/* WebCam Video Playback if available */}
                  {answer.recording_urls && answer.recording_urls.length > 0 && (
                    <div className="pt-2">
                      {answer.recording_urls.map((url, recIdx) => (
                        <AnswerVideoPlayer
                          key={url}
                          url={url}
                          label={
                            answer.recording_urls!.length > 1
                              ? `Answer Recording ${recIdx + 1}`
                              : 'Session Webcam Playback'
                          }
                        />
                      ))}
                    </div>
                  )}

                  {/* Follow-Up Conversation (when AI Interviewer Mode asked follow-up questions) */}
                  {answer.follow_ups && answer.follow_ups.length > 0 && (
                    <div className="mt-3 rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3.5 space-y-2.5">
                      <div className="text-[11px] font-bold uppercase tracking-wider text-[#2563EB] dark:text-[#7DB2FF]">
                        Interviewer Follow-Up Conversation ({answer.follow_ups.length})
                      </div>
                      <div className="space-y-2">
                        {answer.follow_ups.map((fu, fuIdx) => (
                          <div
                            key={fuIdx}
                            className="rounded-lg bg-white dark:bg-[#101722]/85 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] p-3 text-xs space-y-1.5"
                          >
                            <p className="font-semibold text-[#172033] dark:text-[#E6F0FF]">
                              Follow-up {fu.order || fuIdx + 1}: {fu.question}
                            </p>
                            <p className="text-[#334155] dark:text-[#A6B4C8] leading-relaxed">
                              <span className="font-semibold text-[#2563EB] dark:text-[#7DB2FF]">Your reply: </span>
                              {fu.transcript || 'No reply recorded.'}
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Single Dominant Facial Expression Card */}
                  {(expressionAnalysis || (answer.recording_urls && answer.recording_urls.length > 0)) && (
                    <div className="mt-3 rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3.5 text-xs">
                      <div className="flex items-center justify-between pb-2 border-b border-[#DCE3ED] dark:border-[#243247]">
                        <div className="flex items-center gap-1.5 font-bold uppercase tracking-wider text-[#172033] dark:text-[#E6F0FF] text-[10px]">
                          <Smile className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
                          Facial Expression Analysis (Experimental CNN)
                        </div>
                        <span className="text-[10px] text-[#64748B] dark:text-[#8FA1BA] font-mono">
                          FER-2013 v{expressionAnalysis?.model_version || '1.1.0'}
                        </span>
                      </div>
                      <div className="mt-2.5 flex items-center justify-between">
                        <span className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">Dominant Expression:</span>
                        {isClipEligible ? (
                          <span className="inline-flex items-center gap-1 rounded-md bg-[#DCE8FA] dark:bg-[#1746A2]/20 border border-[#BFDBFE] dark:border-[#243247] px-2.5 py-0.5 text-xs font-bold text-[#2563EB] dark:text-[#7DB2FF]">
                            {dominantExpression}
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded-md bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800/60 px-2.5 py-0.5 text-xs font-semibold text-amber-800 dark:text-amber-300">
                            Insufficient visual evidence
                          </span>
                        )}
                      </div>
                      <p className="mt-1.5 text-[11px] text-[#475569] dark:text-[#A6B4C8]">
                        {isClipEligible
                          ? `Aggregated mean probability vector from ${
                              expressionAnalysis?.eligible_frame_count ?? expressionAnalysis?.analyzed_frames ?? 0
                            } eligible video frame${
                              (expressionAnalysis?.eligible_frame_count ?? expressionAnalysis?.analyzed_frames ?? 0) === 1 ? '' : 's'
                            }. Single dominant detected expression.`
                          : expressionAnalysis?.message || 'Insufficient visual evidence (e.g. face occluded, low lighting, or too few valid frames).'}
                      </p>
                      <div className="mt-2 pt-2 border-t border-[#DCE3ED] dark:border-[#243247] text-[10px] text-[#64748B] dark:text-[#8FA1BA] leading-relaxed">
                        <strong className="text-[#172033] dark:text-[#E6F0FF]">Ethical &amp; Measurement Limitation:</strong> Observable facial surface configurations reflect physical presentation only. They do NOT measure candidate confidence, honesty, competence, personality, or internal emotional/psychological state. Models must not be used as an evaluative hiring filter. Zero evaluative impact on the interview score.
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* SECTION B: NLP Rubric Breakdown (Right Column in Ref Image 2) */}
          <section className="lg:col-span-5 rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-4 sm:p-5">
            <div className="flex items-center justify-between pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
              <div>
                <h4 className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">
                  {isAiScored ? 'Gemini AI Rubric' : 'Rubric Breakdown'}
                </h4>
                <p className="text-[11px] text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                  Weighted 0–5.0 dimensions
                </p>
              </div>
              <span className="text-[11px] font-mono font-semibold text-[#172033] dark:text-[#E6F0FF]">
                0.0 – 5.0
              </span>
            </div>

            {feedback.score_breakdown ? (
              <div className="mt-4 space-y-3.5">
                {[
                  {
                    key: 'substance',
                    label: 'Substance',
                    weight: '35%',
                    value: feedback.score_breakdown.substance,
                  },
                  {
                    key: 'relevance',
                    label: 'Relevance',
                    weight: '25%',
                    value: feedback.score_breakdown.relevance,
                  },
                  {
                    key: 'supporting_detail',
                    label: 'Supporting Detail',
                    weight: '25%',
                    value: feedback.score_breakdown.supporting_detail,
                  },
                  {
                    key: 'clarity',
                    label: 'Clarity',
                    weight: '15%',
                    value: feedback.score_breakdown.clarity,
                  },
                ].map((dim) => {
                  const pct = typeof dim.value === 'number' ? Math.min(100, Math.max(0, Math.round(dim.value * 20))) : 0;
                  return (
                    <div key={dim.key} className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-[#172033] dark:text-[#E6F0FF]">
                          {dim.label}{' '}
                          <span className="font-normal text-[#64748B] dark:text-[#8FA1BA]">({dim.weight})</span>
                        </span>
                        <span className="font-bold text-[#172033] dark:text-[#7DB2FF] font-mono">
                          {dim.value?.toFixed(1) ?? '--'}{' '}
                          <span className="font-normal text-[#64748B] dark:text-[#8FA1BA]">/ 5.0</span>
                        </span>
                      </div>
                      <div className="h-2 w-full rounded-full bg-[#EEF3FA] dark:bg-[#172233]/75 overflow-hidden border border-[#DCE3ED]/60 dark:border-[#243247]">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-[#2563EB] via-[#2563EB] to-[#60A5FA] transition-[width,background-color] duration-500"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="mt-3 text-xs text-[#64748B] dark:text-[#8FA1BA]">
                No rubric breakdown available for this response.
              </p>
            )}

            {/* Rubric Diagnostic Rules & Signal Details */}
            {rubricDiagnostics.length > 0 && (
              <div className="mt-4 pt-3 border-t border-[#DCE3ED] dark:border-[#243247] space-y-2">
                <span className="text-[11px] font-semibold text-[#172033] dark:text-[#E6F0FF] uppercase tracking-wider block">
                  Scoring Signals &amp; Rationale:
                </span>
                <div className="space-y-1.5">
                  {rubricDiagnostics.map((diag) => (
                    <div key={diag.dimension} className="text-[11px] text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
                      <strong className="text-[#2563EB] dark:text-[#7DB2FF]">{diag.label}: </strong>
                      {diag.explanation}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
          </div>

          {/* SECTION C: Restored Framework Analysis (STAR / Technical / Situational) */}
          {framework && framework.components && framework.components.length > 0 && (
            <section className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-4 sm:p-5">
              <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between pb-3 border-b border-[#DCE3ED] dark:border-[#243247] gap-1">
                <div>
                  <h4 className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">
                    {framework.framework_name}
                  </h4>
                  <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                    {framework.summary}
                  </p>
                </div>
                <span className="text-[11px] font-medium text-[#64748B] dark:text-[#8FA1BA]">
                  Question Type: <strong className="capitalize text-[#172033] dark:text-[#E6F0FF]">{rubricCategory.replace('_', ' ')}</strong>
                </span>
              </div>

              <div className="mt-4 divide-y divide-[#DCE3ED] dark:divide-[#243247]">
                {framework.components.map((comp) => {
                  const isFound = comp.status === 'Evidence found';
                  const isNeedsDetail = comp.status === 'Needs more detail';
                  return (
                    <div key={comp.code} className="py-3.5 first:pt-0 last:pb-0">
                      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-1.5">
                        <div className="flex items-center gap-2">
                          <span className="inline-flex h-5 w-5 items-center justify-center rounded bg-[#3B82F6] dark:bg-[#3B82F6] text-white font-mono font-bold text-[10px]">
                            {comp.code}
                          </span>
                          <span className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">
                            {comp.label}: {comp.title}
                          </span>
                        </div>
                        <span
                          className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider border w-fit ${
                            isFound
                              ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border-[#BFDBFE] dark:border-[#243247]'
                              : isNeedsDetail
                              ? 'bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-800/60'
                              : 'bg-[#EDF2F8] dark:bg-[#172233]/75 text-[#64748B] dark:text-[#8FA1BA] border-[#DCE3ED] dark:border-[#243247]'
                          }`}
                        >
                          {isFound ? (
                            <CheckCircle2 className="h-3 w-3 text-[#2563EB] dark:text-[#7DB2FF]" />
                          ) : isNeedsDetail ? (
                            <AlertCircle className="h-3 w-3 text-amber-600 dark:text-amber-400" />
                          ) : (
                            <HelpCircle className="h-3 w-3 text-[#64748B] dark:text-[#8FA1BA]" />
                          )}
                          {comp.status}
                        </span>
                      </div>

                      <p className="text-[11px] text-[#64748B] dark:text-[#8FA1BA] mb-1">
                        {comp.prompt}
                      </p>

                      {comp.excerpt && (
                        <blockquote className="my-1.5 pl-3 border-l-2 border-[#2563EB]/60 dark:border-[#60A5FA]/60 text-xs text-[#172033] dark:text-[#E6F0FF] leading-relaxed bg-[#EDF2F8] dark:bg-[#172233]/75 py-1.5 rounded-r">
                          "{comp.excerpt}"
                        </blockquote>
                      )}

                      <p className="text-xs text-[#334155] dark:text-[#A6B4C8] leading-relaxed mt-1">
                        {comp.explanation}
                      </p>

                      {comp.suggestion && (
                        <p className="text-xs text-[#2563EB] dark:text-[#7DB2FF] font-medium mt-1 flex items-start gap-1">
                          <ArrowRight className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                          <span>Action for next attempt: {comp.suggestion}</span>
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {/* SECTION D: Evidence Detected in Transcript */}
          {feedback.evidence && feedback.evidence.length > 0 && (
            <section className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-4 sm:p-5">
              <h4 className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] mb-3">
                Evidence Detected in Transcript
              </h4>
              <div className="space-y-2">
                {feedback.evidence.map((ev, i) => (
                  <div key={i} className="text-xs rounded-lg bg-[#EDF2F8] dark:bg-[#172233]/75 border border-[#DCE3ED] dark:border-[#243247] p-3 space-y-1">
                    <div className="flex items-center justify-between">
                      <strong className="capitalize text-[#172033] dark:text-[#E6F0FF] font-semibold">
                        Criterion: {ev.criterion.replace('_', ' ')}
                      </strong>
                      <span className="text-[10px] font-medium text-[#64748B] dark:text-[#8FA1BA] uppercase tracking-wider">
                        Signal: {ev.status.replace('_', ' ')}
                      </span>
                    </div>
                    {ev.excerpt && (
                      <p className="italic text-[#334155] dark:text-[#A6B4C8] font-sans">
                        "{ev.excerpt}"
                      </p>
                    )}
                    <p className="text-[#475569] dark:text-[#A6B4C8]">{ev.finding}</p>
                    <p className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">Limitation: {ev.limitation}</p>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* SECTION E: Strengths & Areas to Improve */}
          <div className="grid gap-4 sm:grid-cols-2">
            {/* Strengths */}
            <section className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#BFDBFE] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-4">
              <h4 className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] mb-2.5">
                Satisfied Rubric Elements
              </h4>
              {feedback.what_worked && feedback.what_worked.length > 0 ? (
                <ul className="space-y-2 text-xs text-[#172033] dark:text-[#E6F0FF]">
                  {feedback.what_worked.map((item, i) => (
                    <li key={i} className="flex items-start gap-2 leading-relaxed">
                      <span className="h-1.5 w-1.5 rounded-full bg-[#3B82F6] dark:bg-[#60A5FA] shrink-0 mt-1.5" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                  No verified rubric criteria fully met on this response.
                </p>
              )}
            </section>

            {/* Areas to Improve */}
            <section className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-amber-200 dark:border-amber-800/60 bg-white dark:bg-[#101722]/85 backdrop-blur-md p-4">
              <h4 className="text-xs font-semibold text-amber-700 dark:text-amber-300 mb-2.5">
                Areas for Improvement
              </h4>
              {feedback.what_to_improve && feedback.what_to_improve.length > 0 ? (
                <ul className="space-y-2 text-xs text-[#172033] dark:text-[#E6F0FF]">
                  {feedback.what_to_improve.map((item, i) => (
                    <li key={i} className="flex items-start gap-2 leading-relaxed">
                      <span className="h-1.5 w-1.5 rounded-full bg-amber-600 dark:bg-amber-400 shrink-0 mt-1.5" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                  No critical gaps flagged.
                </p>
              )}
            </section>
          </div>

          {/* SECTION F: Next-Attempt Guidance & Outline */}
          {(feedback.suggestion || feedback.practice_task || feedback.retry_goal || feedback.improved_example?.text) && (
            <section className="rounded-xl border border-[#BFDBFE] dark:border-[#243247] bg-[#DCE8FA]/70 dark:bg-[#1746A2]/20 p-4 space-y-3">
              <div>
                <h4 className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] mb-1">
                  Target Action for Next Attempt
                </h4>
                <p className="text-xs text-[#172033] dark:text-[#E6F0FF] leading-relaxed">
                  {feedback.suggestion || feedback.practice_task || feedback.retry_goal}
                </p>
              </div>

              {feedback.answer_outline && feedback.answer_outline.length > 0 && (
                <div className="pt-3 border-t border-[#BFDBFE]/60 dark:border-[#243247] text-xs">
                  <span className="font-semibold text-[#172033] dark:text-[#E6F0FF] block mb-1">
                    Recommended Response Structure:
                  </span>
                  <ol className="list-decimal list-inside space-y-1 text-[#334155] dark:text-[#A6B4C8]">
                    {feedback.answer_outline.map((step, idx) => (
                      <li key={idx} className="leading-snug">{step}</li>
                    ))}
                  </ol>
                </div>
              )}

              {feedback.improved_example?.text && (
                <div className="pt-3 border-t border-[#BFDBFE]/60 dark:border-[#243247] text-xs">
                  <span className="font-semibold text-[#2563EB] dark:text-[#7DB2FF] block mb-1">
                    {feedback.improved_example.label || 'Illustrative example: not the candidate’s answer'}
                  </span>
                  <p className="text-[#334155] dark:text-[#A6B4C8] leading-relaxed">
                    {feedback.improved_example.text}
                  </p>
                </div>
              )}
            </section>
          )}

          {/* SECTION G: Factuality / Accuracy Assessment */}
          {feedback.accuracy_assessment && (
            <div className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3 text-xs text-[#64748B] dark:text-[#8FA1BA] flex items-start gap-2">
              <ShieldCheck className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF] shrink-0 mt-0.5" />
              <div>
                <strong className="text-[#172033] dark:text-[#E6F0FF] font-semibold">
                  Technical Factuality Review:{' '}
                </strong>
                <span className="capitalize">{feedback.accuracy_assessment.status?.replace('_', ' ')}</span>
                <p className="mt-0.5 text-[#475569] dark:text-[#A6B4C8]">{feedback.accuracy_assessment.explanation}</p>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
