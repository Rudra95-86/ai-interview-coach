import { useEffect, useState } from 'react';
import { Link, useLocation, useParams } from 'react-router-dom';
import { isAxiosError } from 'axios';
import {
  Loader2,
  TrendingUp,
  HelpCircle,
  ChevronDown,
  CheckCircle2,
  PlayCircle,
  History,
  Target,
  LayoutDashboard,
  ArrowRight,
  Lightbulb,
} from 'lucide-react';
import api from '../lib/api';
import './Results.css';
import {
  INTERVIEW_RECORDING_UPLOADS_COMPLETE,
  type InterviewRecordingUploadsComplete,
} from '../lib/interviewEvents';

import { ResultsTopNav } from '../components/results/ResultsTopNav';
import { InterviewHeader } from '../components/results/InterviewHeader';
import { GlowingEffect } from '../components/ui/glowing-effect';
import { OverallPerformance } from '../components/results/OverallPerformance';
import { PriorityRecommendations } from '../components/results/PriorityRecommendations';
import { SkillScoreOverview } from '../components/results/SkillScoreOverview';
import { CommunicationAnalytics } from '../components/results/CommunicationAnalytics';
import { OnCameraObservations } from '../components/results/OnCameraObservations';
import { GeminiReviewBanner } from '../components/results/GeminiReviewBanner';
import { NextPracticeRecommendationCard } from '../components/scheduler/NextPracticeRecommendationCard';
import { AnswerReviewList } from '../components/results/AnswerReviewList';
import { ResultsSkeleton } from '../components/results/ResultsSkeleton';
import { ResultsErrorState } from '../components/results/ResultsErrorState';
import type { InterviewAnswer } from '../components/results/AnswerReviewItem';

export type ScoringStatus = {
  status?: string;
  message?: string;
  missing_features?: string[];
  missing_feature_requirements?: Record<string, string>;
  prediction_uncertainty?: {
    method?: string;
    standard_error?: number;
    prediction_interval_95?: [number, number];
    tree_count?: number;
    note?: string;
  } | null;
  validation_status?: string;
  is_heuristic_imitation?: boolean;
};


export type InterviewResult = {
  id: number;
  overall_score: number | null;
  score_method?: string;
  gemini_review_status?: 'not_requested' | 'processing' | 'completed' | 'partial' | 'failed';
  assessment_coverage?: {
    total_answers: number;
    evaluated_answers: number;
    answers_needing_review: number;
    ai_evaluated_answers: number;
    fallback_evaluated_answers: number;
    coverage_percent: number;
    gemini_review_status?: 'not_requested' | 'processing' | 'completed' | 'partial' | 'failed';
  };
  created_at?: string;
  duration?: string;
  duration_seconds?: number;
  sub_scores?: Record<string, number>;
  limitations?: string[];
  strengths?: string[];
  improvements?: string[];
  next_steps?: string[];
  confidence_analysis?: {
    score?: number | null;
    observations?: string[];
    disclaimer?: string;
  };
  scoring_status?: ScoringStatus;
  overall_dominant_expression?: string | null;
  expression_summary?: Record<string, unknown>;
  answers?: InterviewAnswer[];
  target_role?: string;
  experience_level?: string;
};

export default function Results() {
  const { id } = useParams();
  const location = useLocation();

  const [resultData, setResultData] = useState<InterviewResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [activeAnswerIndex, setActiveAnswerIndex] = useState<number | null>(null);

  // Async action states
  const [savingTranscript, setSavingTranscript] = useState(false);
  const [retryingTranscriptionId, setRetryingTranscriptionId] = useState<number | null>(null);
  const [reevaluatingAnswerId, setReevaluatingAnswerId] = useState<number | null>(null);
  const [runningManualReview, setRunningManualReview] = useState(false);

  const [recordingUploadsPending, setRecordingUploadsPending] = useState(
    () => Boolean(location.state?.recordingUploadsPending)
  );
  const [recordingWarning, setRecordingWarning] = useState<string | undefined>(
    () => location.state?.recordingWarning as string | undefined
  );

  const [manualReviewMessage, setManualReviewMessage] = useState<{
    type: 'success' | 'warning' | 'error' | 'info';
    text: string;
  } | null>(null);
  const [activeSection, setActiveSection] = useState<string>('section-overview');
  const [activeTechTab, setActiveTechTab] = useState<
    'understanding' | 'approach' | 'reasoning' | 'validation' | 'limitations'
  >('understanding');

  // Fetch results and poll if background evaluation is running
  useEffect(() => {
    let active = true;
    let pollTimeout: number | undefined;
    const abortController = new AbortController();

    const fetchResults = async (isPolling = false) => {
      if (!id || Number.isNaN(Number(id))) {
        if (!active) return;
        setError('Invalid interview ID.');
        setLoading(false);
        setResultData(null);
        return;
      }

      if (!isPolling) {
        setLoading(true);
        setError('');
      }

      try {
        const response = await api.get<InterviewResult>(`/interviews/${id}`, {
          signal: abortController.signal,
        });
        if (!active) return;
        setResultData(response.data);
        setError('');

        const hasPendingEvaluation = response.data.answers?.some(
          (ans) => ans.evaluation_status === 'queued' || ans.evaluation_status === 'processing'
        );
        if (hasPendingEvaluation && active) {
          if (pollTimeout) window.clearTimeout(pollTimeout);
          pollTimeout = window.setTimeout(() => {
            void fetchResults(true);
          }, 2500);
        }
      } catch (err) {
        if (!active || abortController.signal.aborted) return;
        if (isAxiosError(err) && (err.name === 'CanceledError' || err.code === 'ERR_CANCELED')) {
          return;
        }
        if (!isPolling) {
          if (isAxiosError(err)) {
            if (err.response?.status === 404) {
              setError('Interview assessment not found.');
            } else if (typeof err.response?.data?.detail === 'string') {
              setError(err.response.data.detail);
            } else {
              setError('Failed to load interview assessment.');
            }
          } else {
            setError('Failed to load interview assessment.');
          }
        }
      } finally {
        if (active && !isPolling && !abortController.signal.aborted) {
          setLoading(false);
        }
      }
    };

    const handleRecordingUploadsComplete = (event: Event) => {
      const { interviewId, warning } = (event as CustomEvent<InterviewRecordingUploadsComplete>).detail;
      if (interviewId !== Number(id)) return;
      setRecordingUploadsPending(false);
      setRecordingWarning(warning || undefined);
      void fetchResults();
    };

    window.addEventListener(INTERVIEW_RECORDING_UPLOADS_COMPLETE, handleRecordingUploadsComplete);
    void fetchResults();

    return () => {
      active = false;
      abortController.abort();
      if (pollTimeout) window.clearTimeout(pollTimeout);
      window.removeEventListener(INTERVIEW_RECORDING_UPLOADS_COMPLETE, handleRecordingUploadsComplete);
    };
  }, [id]);

  if (loading) {
    return <ResultsSkeleton />;
  }

  if (error || !resultData) {
    return (
      <ResultsErrorState
        error={error || 'No interview assessment found.'}
        onRetry={() => window.location.reload()}
      />
    );
  }

  // Computed data models
  const answers = resultData.answers || [];
  const evaluatedAnswers = answers.filter(
    (a) => a.score !== null && a.feedback?.answer_status !== 'not_answered'
  );

  const aiEvaluatedCount =
    resultData.assessment_coverage?.ai_evaluated_answers ??
    evaluatedAnswers.filter((a) => a.feedback?.evaluation_method === 'gemini').length;

  const allEvaluatedAnswersAiScored =
    evaluatedAnswers.length > 0 &&
    evaluatedAnswers.every((a) => a.feedback?.evaluation_method === 'gemini');

  const geminiReviewStatus =
    resultData.gemini_review_status ||
    resultData.assessment_coverage?.gemini_review_status ||
    (allEvaluatedAnswersAiScored ? 'completed' : aiEvaluatedCount > 0 ? 'partial' : 'not_requested');

  const scoreSourceLabel =
    evaluatedAnswers.length === 0
      ? 'No answer evaluated yet'
      : allEvaluatedAnswersAiScored
      ? 'Gemini AI Verified Rubric'
      : aiEvaluatedCount > 0
      ? 'Consolidated AI & Local NLP Analysis'
      : 'Local NLP Heuristic Assessment';

  // Communication metrics
  const speakingRates = answers
    .map((a) => a.metrics?.words_per_minute)
    .filter((rate): rate is number => typeof rate === 'number' && rate > 0);

  const averageSpeakingRate = speakingRates.length
    ? speakingRates.reduce((sum, rate) => sum + rate, 0) / speakingRates.length
    : null;

  const totalFillers = answers.reduce((total, a) => total + (a.metrics?.filler_count || 0), 0);

  const questionsPace = answers.map((a, idx) => ({
    index: idx,
    wpm: a.metrics?.words_per_minute || null,
    duration: a.metrics?.duration_seconds || null,
    fillerCount: a.metrics?.filler_count || 0,
  }));

  // Visual Analysis summary from answers or top level
  const firstAnswerWithVision = answers.find(
    (a) => a.metrics?.visual_analysis?.status && a.metrics.visual_analysis.status !== 'not_requested'
  );
  const visualSummary = firstAnswerWithVision?.metrics?.visual_analysis || null;
  const hasRecordings = answers.some((a) => a.recording_urls && a.recording_urls.length > 0);

  // Sub-scores
  const subScores = resultData.sub_scores || {};

  // Determine Strongest Area and Primary Improvement from subScores or strengths/improvements
  let strongestArea = resultData.strengths?.[0] || null;
  if (!strongestArea && Object.keys(subScores).length > 0) {
    const highestSub = Object.entries(subScores).sort((a, b) => b[1] - a[1])[0];
    if (highestSub) {
      strongestArea = `Strong ${highestSub[0].replaceAll('_', ' ')} competency across responses.`;
    }
  }

  let primaryImprovement = resultData.improvements?.[0] || null;
  if (!primaryImprovement && Object.keys(subScores).length > 0) {
    const lowestSub = Object.entries(subScores).sort((a, b) => a[1] - b[1])[0];
    if (lowestSub) {
      primaryImprovement = `Focus on reinforcing ${lowestSub[0].replaceAll('_', ' ')} with quantifiable examples.`;
    }
  }

  // Audio speech analysis from first measured answer
  const firstAnswerWithSpeech = answers.find(
    (a) => a.metrics?.speech_analysis && a.metrics.speech_analysis.status !== 'not_requested'
  );

  // Retry comparison if coming from single answer retry
  const retryResult = location.state?.retryResult as
    | { original_score: number; retry_score: number; score_change: number }
    | undefined;

  // Handlers
  const handleSaveTranscript = async (answer: InterviewAnswer, newTranscript: string) => {
    if (!answer.id) return;
    setSavingTranscript(true);
    try {
      await api.patch(`/interviews/${resultData.id}/answers/${answer.id}/transcript`, {
        transcript: newTranscript,
      });
      const response = await api.get<InterviewResult>(`/interviews/${resultData.id}`);
      setResultData(response.data);
    } finally {
      setSavingTranscript(false);
    }
  };

  const handleRetryTranscription = async (answer: InterviewAnswer) => {
    if (!answer.id) return;
    setRetryingTranscriptionId(answer.id);
    try {
      await api.post(`/interviews/${resultData.id}/answers/${answer.id}/transcribe`);
      const response = await api.get<InterviewResult>(`/interviews/${resultData.id}`);
      setResultData(response.data);
    } catch (err) {
      const detail = isAxiosError<{ detail?: unknown }>(err)
        ? err.response?.data?.detail
        : undefined;
      alert(
        typeof detail === 'string'
          ? detail
          : 'Could not retry transcription. Check the audio recording and try again.'
      );
    } finally {
      setRetryingTranscriptionId(null);
    }
  };

  const handleReevaluateAnswer = async (answer: InterviewAnswer) => {
    if (!answer.id) return;
    setReevaluatingAnswerId(answer.id);
    try {
      await api.post(`/interviews/${resultData.id}/answers/${answer.id}/reevaluate`);
      const response = await api.get<InterviewResult>(`/interviews/${resultData.id}`);
      setResultData(response.data);
    } catch (err) {
      const detail = isAxiosError<{ detail?: unknown }>(err)
        ? err.response?.data?.detail
        : undefined;
      alert(
        typeof detail === 'string'
          ? detail
          : 'Could not re-evaluate this answer. Please try again shortly.'
      );
    } finally {
      setReevaluatingAnswerId(null);
    }
  };

  // Strictly user-initiated manual Gemini review
  const handleRunManualReview = async () => {
    if (!resultData?.id || runningManualReview) return;
    setRunningManualReview(true);
    setManualReviewMessage(null);
    try {
      const response = await api.post(`/interviews/${resultData.id}/review`);
      const updated = await api.get<InterviewResult>(`/interviews/${resultData.id}`);
      setResultData(updated.data);
      setManualReviewMessage({
        type: 'success',
        text: response.data?.message || 'Gemini AI evaluation completed successfully.',
      });
    } catch (err) {
      if (isAxiosError(err)) {
        const status = err.response?.status;
        const detail = err.response?.data?.detail;
        const msg = typeof detail === 'string' ? detail : err.message;

        if (status === 429) {
          setManualReviewMessage({
            type: 'warning',
            text: msg || 'Gemini quota limit reached (HTTP 429). Your report is intact; please wait a moment before retrying.',
          });
        } else if (status === 503 || status === 504) {
          setManualReviewMessage({
            type: 'warning',
            text: msg || `Gemini service is temporarily unavailable (HTTP ${status}). Your report is intact; please try again shortly.`,
          });
        } else if (status === 409) {
          setManualReviewMessage({
            type: 'info',
            text: 'An AI review is already in progress for this interview session.',
          });
        } else {
          setManualReviewMessage({
            type: 'error',
            text: msg || 'Failed to complete Gemini AI review. Your local assessment remains available.',
          });
        }
      } else {
        setManualReviewMessage({
          type: 'error',
          text: 'An unexpected error occurred during AI review. Your report remains available.',
        });
      }
    } finally {
      setRunningManualReview(false);
    }
  };

  return (
    <div className="relative min-h-screen flex flex-col text-[#172033] dark:text-[#E6F0FF] font-sans antialiased transition-colors duration-200">

      {/* Top Navigation Bar */}
      <div className="relative z-20">
        <ResultsTopNav
          interviewId={resultData.id}
          targetRole={resultData.target_role}
        />
      </div>

      {/* Main Personal Coaching Report: Full-Width Horizontal Dashboard (95% viewport) */}
      <main className="relative z-10 results-workspace flex-1 w-[95%] max-w-[1680px] mx-auto py-5 sm:py-6 space-y-6 results-animate-in">
        {/* Section 1: Results Header */}
        <InterviewHeader
          interviewId={resultData.id}
          targetRole={resultData.target_role}
          experienceLevel={resultData.experience_level}
          createdAt={resultData.created_at}
          duration={resultData.duration}
          durationSeconds={resultData.duration_seconds}
          answersCount={answers.length}
          evaluatedAnswersCount={evaluatedAnswers.length}
          scoreSourceLabel={scoreSourceLabel}
          allEvaluatedAnswersAiScored={allEvaluatedAnswersAiScored}
          aiEvaluatedCount={aiEvaluatedCount}
        />

        {/* Horizontal Section Jump Bar */}
        <nav
          aria-label="Report sections"
          className="flex items-center gap-2 overflow-x-auto rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md px-4 py-2.5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]"
        >
          <span className="text-[11px] font-bold uppercase tracking-wider text-[#64748B] dark:text-[#8FA1BA] shrink-0 mr-1">
            Sections:
          </span>
          {[
            { id: 'section-overview', label: 'Overall Performance' },
            { id: 'section-strengths', label: 'Strengths & Actions' },
            { id: 'section-improvements', label: 'Priority Plan' },
            { id: 'section-questions', label: 'Question Workspace' },
            { id: 'section-star', label: 'STAR Coaching' },
            { id: 'section-technical', label: 'Technical Assessment' },
            { id: 'section-plan', label: 'Training Timeline' },
          ].map((sec) => (
            <button
              key={sec.id}
              type="button"
              onClick={() => {
                setActiveSection(sec.id);
                const el = document.getElementById(sec.id);
                if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
              }}
              className={`shrink-0 rounded-lg border px-3 py-1 text-xs font-medium transition-colors cursor-pointer ${
                activeSection === sec.id
                  ? 'border-[#2563EB] dark:border-[#60A5FA] bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                  : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 text-[#172033] dark:text-[#E6F0FF] hover:bg-[#DCE8FA] dark:hover:bg-[#1C293B]/75'
              }`}
            >
              {sec.label}
            </button>
          ))}
        </nav>

        {/* Live status alert if background evaluation is running */}
        {answers.some(
          (ans) => ans.evaluation_status === 'queued' || ans.evaluation_status === 'processing'
        ) && (
          <div
            className="flex items-center gap-3 rounded-xl border border-[#BFDBFE] dark:border-[#243247] bg-[#DCE8FA] dark:bg-[#1746A2]/20 p-4 text-xs sm:text-sm text-[#1D4ED8] dark:text-[#7DB2FF]"
            role="status"
          >
            <Loader2 className="h-4 w-4 animate-spin text-[#2563EB] dark:text-[#7DB2FF] shrink-0" />
            <div>
              <p className="font-bold text-[#172033] dark:text-[#E6F0FF]">Evaluation in Progress</p>
              <p className="text-[#475569] dark:text-[#A6B4C8]">
                {answers.filter((a) => a.evaluation_status === 'completed').length} of {answers.length} answers scored. Updates appear automatically.
              </p>
            </div>
          </div>
        )}

        {recordingUploadsPending && (
          <div role="status" className="rounded-xl border border-[#BFDBFE] dark:border-[#243247] bg-[#DCE8FA] dark:bg-[#1746A2]/20 p-3.5 text-xs sm:text-sm text-[#1D4ED8] dark:text-[#7DB2FF]">
            Your coaching report is ready. Video recordings are finishing upload in the background.
          </div>
        )}

        {recordingWarning && (
          <div role="status" className="rounded-xl border border-amber-200 dark:border-amber-800/60 bg-amber-50 dark:bg-amber-950/40 p-3.5 text-xs sm:text-sm text-amber-900 dark:text-amber-200">
            {recordingWarning}
          </div>
        )}

        {/* Section 2: Overall Performance: 3-Column Horizontal Layout */}
        <div className="grid gap-5 lg:grid-cols-12 items-stretch">
          <div id="section-overview" className="lg:col-span-4 scroll-mt-20">
            <OverallPerformance
              overallScore={resultData.overall_score}
              scoreMethod={resultData.score_method}
              strongestArea={strongestArea}
              primaryImprovement={primaryImprovement}
              scoreSourceLabel={scoreSourceLabel}
              evaluatedCount={evaluatedAnswers.length}
              totalCount={answers.length}
              scoringStatus={resultData.scoring_status || (answers[0]?.metrics?.scoring as ScoringStatus | undefined)}
            />
          </div>

          <div id="section-breakdown" className="lg:col-span-4 scroll-mt-20">
            <SkillScoreOverview subScores={subScores} answers={answers} />
          </div>

          {/* Column C: Coach's Key Insights */}
          <div className="relative lg:col-span-4 rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-6 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div>
              <div className="flex items-center justify-between gap-2 pb-3 border-b border-[#DCE3ED] dark:border-[#243247] mb-4">
                <div>
                  <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                    Coach&apos;s Key Insights
                  </h2>
                </div>
                <span className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                  Session Synthesis
                </span>
              </div>

              {(() => {
                const dimTotals: Record<string, number[]> = {
                  substance: [],
                  relevance: [],
                  supporting_detail: [],
                  clarity: [],
                };
                evaluatedAnswers.forEach((a) => {
                  const sb = a.feedback?.score_breakdown;
                  if (!sb) return;
                  if (typeof sb.substance === 'number') dimTotals.substance.push(sb.substance);
                  if (typeof sb.relevance === 'number') dimTotals.relevance.push(sb.relevance);
                  if (typeof sb.supporting_detail === 'number') dimTotals.supporting_detail.push(sb.supporting_detail);
                  if (typeof sb.clarity === 'number') dimTotals.clarity.push(sb.clarity);
                });
                const dimAvgs = Object.entries(dimTotals)
                  .filter(([, vals]) => vals.length > 0)
                  .map(([k, vals]) => ({
                    key: k,
                    label: k.replace('_', ' '),
                    avg: vals.reduce((s, v) => s + v, 0) / vals.length,
                  }))
                  .sort((a, b) => b.avg - a.avg);

                const topDim = dimAvgs[0];
                const lowDim = dimAvgs[dimAvgs.length - 1];
                const noisyCount = answers.filter(
                  (a) =>
                    a.feedback?.transcript_quality?.needs_review ||
                    ((a.transcript || '').split(/\s+/).length >= 45 && !/[.!?]/.test(a.transcript || ''))
                ).length;

                const insights = [
                  topDim
                    ? {
                        title: 'Strongest Dimension',
                        body: `${topDim.label} averaged ${topDim.avg.toFixed(1)}/5.0 across ${evaluatedAnswers.length} evaluated answers.`,
                      }
                    : null,
                  lowDim
                    ? {
                        title: 'Biggest Opportunity',
                        body: `${lowDim.label} averaged ${lowDim.avg.toFixed(1)}/5.0: adding concrete examples and explicit reasoning will lift overall readiness.`,
                      }
                    : null,
                  noisyCount > 0
                    ? {
                        title: 'Transcript Reliability Check',
                        body: `${noisyCount} answer${noisyCount > 1 ? 's' : ''} show speech-to-text noise or missing punctuation; review transcripts before relying on low scores.`,
                      }
                    : {
                        title: 'Assessment Scope',
                        body: allEvaluatedAnswersAiScored
                          ? 'Gemini AI reviewed technical and behavioral responses.'
                          : 'Local NLP rubric evaluated relevance, substance, detail, and clarity; technical factual correctness was not independently verified.',
                      },
                ].filter(Boolean) as Array<{ title: string; body: string }>;

                return (
                  <div className="space-y-3">
                    {insights.map((ins, i) => (
                      <div
                        key={i}
                        className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3"
                      >
                        <div className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] capitalize">
                          {ins.title}
                        </div>
                        <p className="mt-0.5 text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
                          {ins.body}
                        </p>
                      </div>
                    ))}
                  </div>
                );
              })()}
            </div>

            <button
              type="button"
              onClick={() => {
                setActiveSection('section-questions');
                document.getElementById('section-questions')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
              }}
              className="mt-4 inline-flex items-center gap-1.5 text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:underline cursor-pointer"
            >
              <span>Inspect question-by-question breakdown</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Section 3: Strengths, Improvement Areas & Next Actions (3 Balanced Horizontal Columns) */}
        <div id="section-strengths" className="scroll-mt-20 grid gap-5 lg:grid-cols-12 items-stretch">
          {/* Column 1: Strengths */}
          <section className="relative lg:col-span-4 rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div>
              <div className="pb-3 border-b border-[#DCE3ED] dark:border-[#243247] mb-3.5">
                <h2 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                  Strengths
                </h2>
              </div>
              {(() => {
                const items: Array<{ text: string; qRef?: string }> = [];
                const seen = new Set<string>();
                evaluatedAnswers.forEach((a, idx) => {
                  (a.feedback?.what_worked || []).forEach((w) => {
                    const key = w.trim().toLowerCase().slice(0, 40);
                    if (w.trim() && !seen.has(key)) {
                      seen.add(key);
                      items.push({ text: w.trim(), qRef: `Q${idx + 1}` });
                    }
                  });
                });
                (resultData.strengths || []).forEach((s) => {
                  const key = s.trim().toLowerCase().slice(0, 40);
                  if (s.trim() && !seen.has(key)) {
                    seen.add(key);
                    items.push({ text: s.trim() });
                  }
                });
                const shown = items.slice(0, 4);
                if (shown.length === 0) {
                  return (
                    <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                      No verified strengths detected yet. Review transcripts or run AI review for deeper feedback.
                    </p>
                  );
                }
                return (
                  <ul className="space-y-2.5">
                    {shown.map((item, idx) => (
                      <li
                        key={idx}
                        className="flex items-start gap-2.5 rounded-xl bg-[#DCE8FA]/70 dark:bg-[#1746A2]/20 border border-[#BFDBFE]/70 dark:border-[#243247] p-3 text-xs text-[#172033] dark:text-[#E6F0FF] leading-relaxed"
                      >
                        <CheckCircle2 className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF] shrink-0 mt-0.5" />
                        <div className="min-w-0 flex-1">
                          <span className="line-clamp-3">{item.text}</span>
                          {item.qRef && (
                            <span className="mt-1 inline-block text-[10px] font-mono font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
                              Observed in {item.qRef}
                            </span>
                          )}
                        </div>
                      </li>
                    ))}
                  </ul>
                );
              })()}
            </div>
          </section>

          {/* Column 2: Improvement Areas */}
          <section className="relative lg:col-span-4 rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div>
              <div className="pb-3 border-b border-[#DCE3ED] dark:border-[#243247] mb-3.5">
                <h2 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                  Improvement Areas
                </h2>
              </div>
              {(() => {
                const impItems = Array.from(
                  new Set(
                    (resultData.improvements || []).filter(
                      (s) => typeof s === 'string' && s.trim().length > 0
                    )
                  )
                ).slice(0, 3);
                if (impItems.length === 0) {
                  return (
                    <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                      No major recurring weaknesses flagged across this session.
                    </p>
                  );
                }
                return (
                  <div className="space-y-2.5">
                    {impItems.map((imp, idx) => (
                      <div
                        key={idx}
                        className="rounded-xl bg-amber-50/70 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/50 p-3 text-xs text-amber-950 dark:text-amber-200 space-y-1"
                      >
                        <div className="font-semibold line-clamp-2">{imp}</div>
                        <p className="text-[11px] text-amber-900/80 dark:text-amber-200/80">
                          Why it matters: Clear evidence and direct reasoning help interviewers trust your depth.
                        </p>
                      </div>
                    ))}
                  </div>
                );
              })()}
            </div>
          </section>

          {/* Column 3: Next Actions */}
          <section className="relative lg:col-span-4 rounded-2xl border border-[#BFDBFE] dark:border-[#243247] bg-[#DCE8FA]/70 dark:bg-[#101722]/85 backdrop-blur-md p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div>
              <div className="pb-3 border-b border-[#BFDBFE]/60 dark:border-[#243247] mb-3.5">
                <h2 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                  Next Actions
                </h2>
              </div>
              <ul className="space-y-2.5">
                {(resultData.next_steps && resultData.next_steps.length > 0
                  ? resultData.next_steps
                  : [
                      primaryImprovement || 'Review your lowest-scoring responses and add concrete examples.',
                      'Re-record or edit any garbled transcripts before re-running evaluation.',
                      'Practise a targeted follow-up session on your weakest competency.',
                    ]
                )
                  .slice(0, 3)
                  .map((step, i) => (
                    <li
                      key={i}
                      className="flex items-start gap-2 rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] bg-white/80 dark:bg-[#101722]/85 backdrop-blur-md border border-[#BFDBFE]/60 dark:border-[#243247] p-3 text-xs text-[#172033] dark:text-[#E6F0FF] leading-relaxed"
                    >
                      <ArrowRight className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF] shrink-0 mt-0.5" />
                      <span className="line-clamp-3">{step}</span>
                    </li>
                  ))}
              </ul>
            </div>

            <div className="mt-4 pt-3 border-t border-[#BFDBFE]/60 dark:border-[#243247] flex flex-wrap gap-2">
              <Link
                to="/practice"
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#3B82F6] hover:bg-[#3B82F6] text-white px-3 py-1.5 text-xs font-semibold transition-colors"
              >
                <PlayCircle className="h-3.5 w-3.5" />
                Practice Again
              </Link>
              <Link
                to="/weakness"
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#BFDBFE] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 text-[#172033] dark:text-[#E6F0FF] px-3 py-1.5 text-xs font-semibold transition-colors"
              >
                <Target className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
                Weakness Map
              </Link>
            </div>
          </section>
        </div>

        {/* Section E: Priority Improvement Areas */}
        <div id="section-improvements" className="scroll-mt-20">
          <PriorityRecommendations
            improvements={resultData.improvements}
            nextSteps={resultData.next_steps}
            answers={answers}
            onSelectAnswer={(idx) => setActiveAnswerIndex(idx)}
          />
        </div>

        {/* Section E2: Smart Interview Scheduler Recommendation (Approval-Based) */}
        <NextPracticeRecommendationCard interviewId={resultData.id} />

        {/* Retry Comparison Banner (if navigating directly from a single-question retry) */}
        {retryResult && (
          <div className="rounded-2xl border border-[#BFDBFE] dark:border-[#243247] bg-[#DCE8FA] dark:bg-[#1746A2]/20 p-5 shadow-xs">
            <div className="flex items-center gap-2 font-bold text-[#172033] dark:text-[#E6F0FF] text-sm">
              <TrendingUp className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF]" />
              <span>Retry Practice Comparison</span>
            </div>
            <div className="mt-3 grid grid-cols-3 gap-3 text-center">
              <div className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-3 border border-[#DCE3ED] dark:border-[#243247]">
                <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">Original Attempt</div>
                <strong className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                  {retryResult.original_score.toFixed(1)} / 5.0
                </strong>
              </div>
              <div className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-3 border border-[#DCE3ED] dark:border-[#243247]">
                <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">Updated Attempt</div>
                <strong className="text-base font-bold text-[#2563EB] dark:text-[#7DB2FF]">
                  {retryResult.retry_score.toFixed(1)} / 5.0
                </strong>
              </div>
              <div className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-3 border border-[#DCE3ED] dark:border-[#243247]">
                <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">Change</div>
                <strong className="text-base font-bold text-[#2563EB] dark:text-[#7DB2FF]">
                  {retryResult.score_change > 0 ? '+' : ''}
                  {retryResult.score_change.toFixed(1)}
                </strong>
              </div>
            </div>
          </div>
        )}

        {/* Section F: Question-by-Question Coaching */}
        <div id="section-questions" className="scroll-mt-20">
          <AnswerReviewList
            answers={answers}
            interviewId={resultData.id}
            onSaveTranscript={handleSaveTranscript}
            onRetryTranscription={handleRetryTranscription}
            onReevaluateAnswer={handleReevaluateAnswer}
            isSavingTranscript={savingTranscript}
            isRetryingTranscription={retryingTranscriptionId !== null}
            isReevaluating={reevaluatingAnswerId !== null}
            runningManualReview={runningManualReview}
            activeAnswerIndex={activeAnswerIndex}
            onSelectAnswerIndex={setActiveAnswerIndex}
          />
        </div>

        {/* Section 6: STAR Method Coaching (only when STAR applies to answers) */}
        {(() => {
          const starAnswers = answers
            .map((a, idx) => ({ answer: a, idx }))
            .filter(
              ({ answer }) =>
                answer.feedback?.structure_applicable !== false &&
                answer.feedback?.framework_analysis?.framework_type === 'star' &&
                Array.isArray(answer.feedback?.framework_analysis?.components)
            );
          if (starAnswers.length === 0) return null;
          return (
            <section id="section-star" className="relative scroll-mt-20 rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/85 dark:bg-[#101722]/85 backdrop-blur-md p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
              <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
                <div>
                  <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                    STAR Method Coaching
                  </h2>
                </div>
                <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                  Behavioral answers evaluated for Situation, Task, Action &amp; Result
                </span>
              </div>

              <div className="grid gap-4 md:grid-cols-2">
                {starAnswers.slice(0, 4).map(({ answer, idx }) => {
                  const comps = answer.feedback?.framework_analysis?.components || [];
                  const missing = comps.filter((c) => c.status === 'Needs more detail');
                  return (
                    <div
                      key={answer.id ?? idx}
                      className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-4 space-y-2.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">
                          Question {idx + 1}
                        </span>
                        <button
                          type="button"
                          onClick={() => setActiveAnswerIndex(idx)}
                          className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:underline"
                        >
                          Inspect Answer →
                        </button>
                      </div>
                      <div className="grid grid-cols-4 gap-1.5">
                        {comps.slice(0, 4).map((c) => (
                          <div
                            key={c.code}
                            className={`rounded-lg px-2 py-1.5 text-center text-[11px] font-semibold border ${
                              c.status === 'Evidence found'
                                ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border-[#BFDBFE] dark:border-[#243247]'
                                : 'bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-800/50'
                            }`}
                          >
                            {c.label}
                          </div>
                        ))}
                      </div>
                      <p className="text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
                        {missing.length > 0
                          ? `Strengthen ${missing.map((m) => m.label).join(' & ')} by stating the specific action you took and a measurable outcome.`
                          : 'All four STAR components are evidenced in your response.'}
                      </p>
                    </div>
                  );
                })}
              </div>
            </section>
          );
        })()}

        {/* Section H: Tabbed Technical Assessment (Ref Image 2) */}
        {(() => {
          const techAnswers = answers
            .map((a, idx) => ({ answer: a, idx }))
            .filter(({ answer }) => {
              const cat = answer.feedback?.rubric?.category || '';
              return (
                answer.feedback?.framework_analysis?.framework_type === 'technical' ||
                ['technical', 'conceptual', 'problem_solving', 'situational'].includes(cat)
              );
            });
          if (techAnswers.length === 0) return null;

          const tabs: Array<{
            id: 'understanding' | 'approach' | 'reasoning' | 'validation' | 'limitations';
            label: string;
          }> = [
            { id: 'understanding', label: 'Understanding' },
            { id: 'approach', label: 'Approach' },
            { id: 'reasoning', label: 'Reasoning' },
            { id: 'validation', label: 'Validation' },
            { id: 'limitations', label: 'Limitations' },
          ];

          const tabIndexMap = { understanding: 0, approach: 1, reasoning: 2, validation: 3 };
          const avgTechPct = (() => {
            if (activeTechTab === 'limitations') {
              const aiCnt = techAnswers.filter(({ answer }) => answer.feedback?.evaluation_method === 'gemini').length;
              return Math.round((aiCnt / techAnswers.length) * 100);
            }
            const compIdx = tabIndexMap[activeTechTab];
            const hits = techAnswers.filter(({ answer }) => {
              const c = answer.feedback?.framework_analysis?.components?.[compIdx];
              return c?.status === 'Evidence found';
            }).length;
            return Math.round((hits / techAnswers.length) * 100);
          })();

          const tabInsights = (() => {
            if (activeTechTab === 'limitations') {
              return techAnswers.slice(0, 3).map(({ answer, idx }) => ({
                qIdx: idx,
                found: answer.feedback?.evaluation_method === 'gemini',
                text: `Q${idx + 1}: ${
                  answer.feedback?.accuracy_assessment?.explanation ||
                  'Local heuristics detect structure and terminology; run Gemini AI review for factual verification.'
                }`,
              }));
            }
            const compIdx = tabIndexMap[activeTechTab];
            return techAnswers.slice(0, 4).map(({ answer, idx }) => {
              const comp = answer.feedback?.framework_analysis?.components?.[compIdx];
              return {
                qIdx: idx,
                found: comp?.status === 'Evidence found',
                text: `Q${idx + 1}: ${comp?.explanation || 'Evaluated against technical rubric.'}`,
              };
            });
          })();

          const radius = 44;
          const circ = 2 * Math.PI * radius;
          const dashOffset = circ - (avgTechPct / 100) * circ;

          return (
            <section
              id="section-technical"
              className="relative scroll-mt-20 rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/90 dark:bg-[#101722]/85 backdrop-blur-md p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-5"
            >
              <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
                <div>
                  <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                    Technical Assessment
                  </h2>
                  <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                    Transcript evidence across {techAnswers.length} technical responses: factual correctness requires AI review
                  </p>
                </div>
                <span className="text-[11px] font-mono text-[#64748B] dark:text-[#8FA1BA]">
                  {techAnswers.length} technical questions
                </span>
              </div>

              {/* 5-Tab Bar */}
              <div className="flex items-center gap-2 overflow-x-auto border-b border-[#DCE3ED] dark:border-[#243247] pb-2">
                {tabs.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setActiveTechTab(t.id)}
                    className={`px-3 py-1.5 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap cursor-pointer ${
                      activeTechTab === t.id
                        ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border border-[#BFDBFE] dark:border-[#243247]'
                        : 'text-[#64748B] dark:text-[#8FA1BA] hover:text-[#172033] dark:hover:text-white'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
                <div className="md:col-span-4 flex flex-col items-center justify-center p-4 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/75 border border-[#DCE3ED] dark:border-[#243247]">
                  <div className="relative h-28 w-28 flex items-center justify-center">
                    <svg className="h-28 w-28 -rotate-90" viewBox="0 0 104 104">
                      <circle
                        cx="52"
                        cy="52"
                        r={radius}
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="8"
                        className="text-[#DCE4EF] dark:text-[#263B57]"
                      />
                      <circle
                        cx="52"
                        cy="52"
                        r={radius}
                        fill="none"
                        stroke="#2563EB"
                        strokeWidth="8"
                        strokeLinecap="round"
                        strokeDasharray={circ}
                        strokeDashoffset={dashOffset}
                        className="transition-colors duration-500"
                      />
                    </svg>
                    <div className="absolute inset-0 flex flex-col items-center justify-center">
                      <span className="text-2xl font-extrabold text-[#172033] dark:text-[#E6F0FF]">
                        {avgTechPct}%
                      </span>
                      <span className="text-[10px] text-[#64748B] dark:text-[#8FA1BA]">
                        {activeTechTab === 'limitations' ? 'AI Verified' : 'Evidenced'}
                      </span>
                    </div>
                  </div>
                  <p className="mt-2 text-[11px] text-center text-[#64748B] dark:text-[#8FA1BA]">
                    Transcript evidence for <strong className="capitalize text-[#172033] dark:text-[#E6F0FF]">{activeTechTab}</strong>
                  </p>
                </div>

                <div className="md:col-span-8 space-y-3">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[#172033] dark:text-[#E6F0FF]">
                    Key Insights
                  </h3>
                  <ul className="space-y-2">
                    {tabInsights.map((ins) => (
                      <li
                        key={ins.qIdx}
                        className="flex items-start justify-between gap-2 text-xs text-[#334155] dark:text-[#A6B4C8] leading-relaxed"
                      >
                        <div className="flex items-start gap-2">
                          <CheckCircle2
                            className={`h-4 w-4 shrink-0 mt-0.5 ${
                              ins.found ? 'text-[#2563EB] dark:text-[#7DB2FF]' : 'text-amber-600 dark:text-amber-400'
                            }`}
                          />
                          <span>{ins.text}</span>
                        </div>
                        <button
                          type="button"
                          onClick={() => setActiveAnswerIndex(ins.qIdx)}
                          className="shrink-0 text-[11px] font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:underline"
                        >
                          Inspect
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              <div className="rounded-xl bg-[#DCE8FA]/80 dark:bg-[#1746A2]/20 border border-[#BFDBFE] dark:border-[#243247] p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                <div className="flex items-start gap-3">
                  <Lightbulb className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF] shrink-0 mt-0.5" />
                  <div className="text-xs text-[#1D4ED8] dark:text-[#A6B4C8] leading-relaxed">
                    <strong className="block text-[#172033] dark:text-[#E6F0FF] mb-0.5">
                      {allEvaluatedAnswersAiScored
                        ? 'AI Verification & Coaching Note'
                        : 'Technical factual correctness was not independently verified.'}
                    </strong>
                    Define the core mechanism first, state explicit trade-offs, and review any garbled transcripts before re-running evaluation.
                  </div>
                </div>
              </div>
            </section>
          );
        })()}

        {/* Section 9: Personal Training Plan: Horizontal Timeline (Day 1 → Day 2 → Day 3 → Day 4) */}
        {(() => {
          const fallbackSteps = [
            primaryImprovement || 'Review your lowest-scoring answers and tighten the core concept definition.',
            'Practice concise, structured explanations covering why a mechanism works and one concrete trade-off.',
            'Re-record any responses with transcript quality warnings or missing supporting detail.',
            'Complete a targeted follow-up session in Practice mode focusing on your top weakness area.',
          ];
          const planSteps = (resultData.next_steps && resultData.next_steps.length > 0
            ? resultData.next_steps
            : fallbackSteps
          ).slice(0, 4);

          const dayMeta = [
            { objective: 'Core Clarity & Definitions', skill: 'Relevance & Direct Framing', outcome: 'Open every answer with a crisp 1-sentence core definition.' },
            { objective: 'Causal Reasoning & Trade-offs', skill: 'Substance & Mechanism Depth', outcome: 'Explain why each approach works and compare alternatives.' },
            { objective: 'Concrete Supporting Evidence', skill: 'Tools, Metrics & Examples', outcome: 'Back claims with specific libraries, architectures, or outcomes.' },
            { objective: 'Timed Mock Validation', skill: 'End-to-End Delivery', outcome: 'Complete a full practice interview and track rubric gains.' },
          ];

          return (
            <section
              id="section-plan"
              className="relative scroll-mt-20 rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-6 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-5"
            >
              <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
                <div>
                  <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                    Personal Training Plan (Day 1 → Day 4)
                  </h2>
                  <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                    Structured 4-day progression grounded in your session&apos;s rubric gaps.
                  </p>
                </div>
                <Link
                  to="/practice"
                  className="inline-flex items-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#3B82F6] text-white px-4 py-2 text-xs font-semibold transition-colors"
                >
                  <span>Start Practice Plan</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
                {planSteps.map((step, idx) => {
                  const meta = dayMeta[idx] || dayMeta[0];
                  return (
                    <div
                      key={idx}
                      className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/75 border border-[#DCE3ED] dark:border-[#243247] p-4 flex flex-col justify-between space-y-3"
                    >
                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="inline-flex items-center justify-center rounded-md bg-[#DCE8FA] dark:bg-[#1746A2]/20 border border-[#BFDBFE] dark:border-[#243247] px-2.5 py-0.5 text-[11px] font-bold text-[#2563EB] dark:text-[#7DB2FF]">
                            Day {idx + 1}
                          </span>
                          <span className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">30 min</span>
                        </div>
                        <h3 className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">
                          {meta.objective}
                        </h3>
                        <p className="text-xs text-[#334155] dark:text-[#A6B4C8] leading-relaxed">
                          {step}
                        </p>
                      </div>

                      <div className="pt-2.5 border-t border-[#DCE3ED] dark:border-[#243247] space-y-1 text-[11px]">
                        <div className="text-[#64748B] dark:text-[#8FA1BA]">
                          <strong className="text-[#172033] dark:text-[#E6F0FF]">Focus skill: </strong>
                          {meta.skill}
                        </div>
                        <div className="text-[#2563EB] dark:text-[#7DB2FF]">
                          <strong>Outcome: </strong>
                          {meta.outcome}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>
          );
        })()}

        {/* Section 8: Next Actions */}
        <section className="relative rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/85 dark:bg-[#101722]/85 backdrop-blur-md p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
            <div>
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                Ready for Your Next Step?
              </h2>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                Apply this coaching immediately in a new session or review your long-term skill progression.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <Link
                to="/practice"
                className="inline-flex items-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#3B82F6] text-white px-4 py-2.5 text-xs sm:text-sm font-semibold transition-colors shadow-xs"
              >
                <PlayCircle className="h-4 w-4" />
                <span>Practice Again</span>
              </Link>
              <Link
                to="/weakness"
                className="inline-flex items-center gap-2 rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 hover:bg-[#EEF3FA] dark:hover:bg-[#1C293B]/75 text-[#172033] dark:text-[#E6F0FF] px-4 py-2.5 text-xs sm:text-sm font-semibold transition-colors"
              >
                <Target className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                <span>View Weakness Map</span>
              </Link>
              <Link
                to="/history"
                className="inline-flex items-center gap-2 rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 hover:bg-[#EEF3FA] dark:hover:bg-[#1C293B]/75 text-[#172033] dark:text-[#E6F0FF] px-4 py-2.5 text-xs sm:text-sm font-semibold transition-colors"
              >
                <History className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                <span>View Interview History</span>
              </Link>
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-2 rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 hover:bg-[#EEF3FA] dark:hover:bg-[#1C293B]/75 text-[#172033] dark:text-[#E6F0FF] px-4 py-2.5 text-xs sm:text-sm font-semibold transition-colors"
              >
                <LayoutDashboard className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                <span>Return to Dashboard</span>
              </Link>
            </div>
          </div>
        </section>

        {/* Optional Detailed AI Review & Delivery Observations */}
        <GeminiReviewBanner
          reviewStatus={geminiReviewStatus}
          isRunning={runningManualReview}
          onRunReview={handleRunManualReview}
          allEvaluatedAnswersAiScored={allEvaluatedAnswersAiScored}
          message={manualReviewMessage}
          onDismissMessage={() => setManualReviewMessage(null)}
        />

        <div className="grid gap-6 lg:grid-cols-12 items-stretch">
          <div className="lg:col-span-7">
            <CommunicationAnalytics
              averageWpm={averageSpeakingRate}
              totalFillers={totalFillers}
              totalDurationSeconds={resultData.duration_seconds || 0}
              questionsPace={questionsPace}
              confidenceScore={resultData.confidence_analysis?.score}
              speechAnalysis={firstAnswerWithSpeech?.metrics?.speech_analysis}
            />
          </div>

          <div className="lg:col-span-5">
            <OnCameraObservations
              visualData={visualSummary}
              hasRecordings={hasRecordings}
            />
          </div>
        </div>

        {/* Evaluation Limitations & Transparency Notes */}
        {resultData.limitations && resultData.limitations.length > 0 && (
          <details className="rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/85 dark:bg-[#101722]/85 backdrop-blur-md p-5 text-xs text-[#64748B] dark:text-[#8FA1BA] shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] group">
            <summary className="font-semibold text-[#172033] dark:text-[#E6F0FF] cursor-pointer flex items-center justify-between select-none">
              <span className="flex items-center gap-2">
                <HelpCircle className="h-4 w-4" />
                Assessment Scope &amp; Limitations ({resultData.limitations.length})
              </span>
              <ChevronDown className="h-4 w-4 group-open:rotate-180 transition-transform" />
            </summary>
            <ul className="mt-3 space-y-1.5 pl-6 list-disc text-[#475569] dark:text-[#A6B4C8]">
              {resultData.limitations.map((lim, idx) => (
                <li key={idx} className="leading-relaxed">{lim}</li>
              ))}
            </ul>
          </details>
        )}
      </main>
    </div>
  );
}
