import { useState, useEffect, type FormEvent } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import {
  PlayCircle,
  ArrowRight,
  FileText,
  Briefcase,
  CheckCircle2,
  AlertCircle,
  Calendar,
  Upload,
  X,
  Loader2,
  RotateCcw,
  ChevronRight,
} from 'lucide-react';
import api from '../lib/api';
import { useAuth } from '../context/AuthContext';
import type { ScheduledSessionItem } from '../components/scheduler/NextPracticeRecommendationCard';
import DashboardIntroOverlay from '../components/dashboard/DashboardIntroOverlay';
import { GlowingEffect } from '../components/ui/glowing-effect';
import { LearningProgressChart, type DashboardAnswerItem } from '../components/dashboard/LearningProgressChart';
import { CanvasText } from '../components/ui/canvas-text';

type BaseInterviewItem = {
  id: number;
  created_at?: string;
  duration?: string;
  overall_score?: number | null;
};

type DetailedInterview = {
  id: number;
  created_at?: string;
  duration?: string;
  overall_score?: number | null;
  target_role?: string;
  experience_level?: string;
  sub_scores?: Record<string, number>;
  strengths?: string[];
  improvements?: string[];
  next_steps?: string[];
  assessment_coverage?: {
    total_answers?: number;
    evaluated_answers?: number;
  };
  answers?: DashboardAnswerItem[];
};

const DIMENSION_LABELS: Record<string, string> = {
  technical_depth: 'Substance & Technical Depth',
  nlp_relevance: 'Question Relevance',
  nlp_clarity: 'Clarity & Structure',
  speech_pacing: 'Speech Pacing',
};

export default function Dashboard() {
  const navigate = useNavigate();
  const { user } = useAuth();
  const [error, setError] = useState('');

  // Real session state
  const [sessions, setSessions] = useState<DetailedInterview[]>([]);
  const [loadingSessions, setLoadingSessions] = useState(true);
  const [nextScheduled, setNextScheduled] = useState<ScheduledSessionItem | null>(null);
  const [countdownText, setCountdownText] = useState('');

  // Resume & JD preparation modals
  const [activeModal, setActiveModal] = useState<'resume' | 'role' | null>(null);
  const [resumeFile, setResumeFile] = useState<File | null>(null);
  const [resumeText, setResumeText] = useState(() => localStorage.getItem('resumeText') || '');
  const [jobDescription, setJobDescription] = useState(() => localStorage.getItem('jobDescription') || '');
  const [targetRole] = useState(() => localStorage.getItem('targetRole') || '');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisSuccess, setAnalysisSuccess] = useState('');

  const [hasInProgressSession] = useState(() => {
    try {
      const sid = localStorage.getItem('interview_session_id');
      const qs = JSON.parse(localStorage.getItem('interview_questions') || 'null');
      return Boolean(sid && Array.isArray(qs) && qs.length === 10);
    } catch {
      return false;
    }
  });

  useEffect(() => {
    let active = true;
    const loadDashboardData = async () => {
      try {
        const res = await api.get<BaseInterviewItem[] | { interviews: BaseInterviewItem[] }>('/interviews/');
        const baseList = Array.isArray(res.data) ? res.data : res.data?.interviews || [];

        const detailResults = await Promise.allSettled(
          baseList.slice(0, 12).map((item) => api.get<DetailedInterview>(`/interviews/${item.id}`))
        );

        if (!active) return;

        const detailMap = new Map<number, DetailedInterview>();
        detailResults.forEach((result) => {
          if (result.status === 'fulfilled' && result.value.data?.id) {
            detailMap.set(result.value.data.id, result.value.data);
          }
        });

        const merged: DetailedInterview[] = baseList.map((item) => {
          const detail = detailMap.get(item.id);
          const rawScore =
            detail?.overall_score !== undefined ? detail.overall_score : item.overall_score ?? null;
          const evaluated = detail?.assessment_coverage?.evaluated_answers ?? null;
          const validScore =
            rawScore !== null && rawScore > 0 && (evaluated === null || evaluated > 0)
              ? rawScore
              : null;

          return {
            id: item.id,
            created_at: detail?.created_at || item.created_at,
            duration: detail?.duration || item.duration,
            overall_score: validScore,
            target_role: detail?.target_role,
            experience_level: detail?.experience_level,
            sub_scores: detail?.sub_scores,
            strengths: detail?.strengths,
            improvements: detail?.improvements,
            next_steps: detail?.next_steps,
            assessment_coverage: detail?.assessment_coverage,
            answers: detail?.answers,
          };
        });

        setSessions(merged);

        try {
          const schedRes = await api.get<{ next_session: ScheduledSessionItem | null }>('/scheduler/sessions');
          if (active && schedRes.data?.next_session) {
            setNextScheduled(schedRes.data.next_session);
          }
        } catch {
          // Non-blocking if scheduler unavailable
        }
      } catch {
        // Non-blocking if user has no sessions yet or API fails
      } finally {
        if (active) setLoadingSessions(false);
      }
    };

    void loadDashboardData();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!nextScheduled?.scheduled_at) {
      setCountdownText('');
      return;
    }
    const updateCountdown = () => {
      const diffMs = new Date(nextScheduled.scheduled_at).getTime() - Date.now();
      if (diffMs <= 0) {
        setCountdownText('Ready to start');
        return;
      }
      const totalMins = Math.floor(diffMs / 60000);
      const days = Math.floor(totalMins / (60 * 24));
      const hours = Math.floor((totalMins % (60 * 24)) / 60);
      const mins = totalMins % 60;
      const parts = [];
      if (days > 0) parts.push(`${days}d`);
      if (hours > 0 || days > 0) parts.push(`${hours}h`);
      parts.push(`${mins}m`);
      setCountdownText(`Starts in ${parts.join(' ')}`);
    };
    updateCountdown();
    const timer = window.setInterval(updateCountdown, 30000);
    return () => window.clearInterval(timer);
  }, [nextScheduled]);

  const displayName = user?.email ? user.email.split('@')[0] : 'Candidate';
  const scoredSessions = sessions.filter((s) => s.overall_score !== null);
  const completedCount = sessions.filter((s) => {
    const cov = s.assessment_coverage;
    if (cov && cov.total_answers && cov.evaluated_answers !== undefined) {
      return cov.evaluated_answers >= cov.total_answers && cov.total_answers > 0;
    }
    return s.overall_score !== null;
  }).length;

  const avgScore =
    scoredSessions.length > 0
      ? scoredSessions.reduce((acc, s) => acc + (s.overall_score || 0), 0) / scoredSessions.length
      : null;
  const bestScore =
    scoredSessions.length > 0
      ? Math.max(...scoredSessions.map((s) => s.overall_score || 0))
      : null;

  // Aggregate real sub_scores across evaluated sessions
  const subScoreTotals: Record<string, number[]> = {};
  scoredSessions.forEach((s) => {
    if (s.sub_scores) {
      Object.entries(s.sub_scores).forEach(([k, v]) => {
        if (typeof v === 'number' && v > 0) {
          subScoreTotals[k] = subScoreTotals[k] || [];
          subScoreTotals[k].push(v);
        }
      });
    }
  });

  const rankedDimensions = Object.entries(subScoreTotals)
    .map(([key, vals]) => ({
      key,
      label: DIMENSION_LABELS[key] || key.replaceAll('_', ' '),
      avg: Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(1)),
    }))
    .sort((a, b) => b.avg - a.avg);

  const strongestAreas = rankedDimensions.filter((d) => d.avg >= 3.5);
  const focusAreas = rankedDimensions.filter((d) => d.avg < 3.5).reverse();
  const currentFocusDimension =
    focusAreas[0] ||
    (rankedDimensions.length > 0 ? rankedDimensions[rankedDimensions.length - 1] : null);

  const realStrengthText = Array.from(
    new Set(sessions.flatMap((s) => s.strengths || []).filter(Boolean))
  ).slice(0, 3);
  const realImprovementText = Array.from(
    new Set(sessions.flatMap((s) => s.improvements || []).filter(Boolean))
  ).slice(0, 3);

  const hasResume = Boolean(resumeText.trim());
  const hasJobDescription = Boolean(jobDescription.trim());

  const handleSaveResume = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError('');
    setIsAnalyzing(true);
    try {
      let extractedText = resumeText.trim();
      if (resumeFile) {
        const formData = new FormData();
        formData.append('file', resumeFile);
        const response = await api.post<{ raw_text: string }>('/resume/upload', formData, {
          headers: { 'Content-Type': 'multipart/form-data' },
        });
        extractedText = response.data.raw_text.trim();
      }
      if (!extractedText) {
        throw new Error('Upload a resume file or paste your resume text before saving.');
      }
      localStorage.setItem('resumeText', extractedText);
      setResumeText(extractedText);
      setAnalysisSuccess('Resume saved for tailored question generation.');
      window.setTimeout(() => {
        setActiveModal(null);
        setAnalysisSuccess('');
      }, 1200);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to process resume.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleSaveRole = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError('');
    try {
      const savedDescription = jobDescription.trim();
      if (!savedDescription) {
        throw new Error('Paste a job description before saving.');
      }
      localStorage.setItem('jobDescription', savedDescription);
      setJobDescription(savedDescription);
      setAnalysisSuccess('Job description saved for tailored question generation.');
      window.setTimeout(() => {
        setActiveModal(null);
        setAnalysisSuccess('');
      }, 1200);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save job description.');
    }
  };

  return (
    <>
      <DashboardIntroOverlay />
      <div className="space-y-6">
      {/* 1. Personalized Welcome Hero Banner */}
      <section className="relative overflow-hidden rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md p-6 sm:p-8 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
          <div className="lg:col-span-7 space-y-3">
            <h1 className="text-2xl sm:text-3xl font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight break-words">
              Welcome back, <CanvasText text={displayName} className="max-w-full break-words" />
            </h1>
            <p className="text-sm sm:text-base text-[#475569] dark:text-[#A6B4C8] leading-relaxed max-w-xl">
              {targetRole
                ? `Sharpen your ${targetRole} interview skills with personalized practice sessions, transcript evidence, and structured coaching.`
                : 'Sharpen your interview skills with personalized practice sessions, rubric-grounded feedback, and targeted skill development.'}
            </p>
            <div className="pt-1 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => navigate('/practice')}
                className="inline-flex items-center gap-2 rounded-xl bg-[#2563EB] dark:bg-[#3B82F6] hover:bg-[#1D4ED8] dark:hover:bg-[#2563EB] text-white px-5 py-3 text-sm font-semibold transition-colors shadow-xs"
              >
                <span>Start a Practice Session</span>
                <ArrowRight className="w-4 h-4" />
              </button>
              {hasInProgressSession && (
                <button
                  type="button"
                  onClick={() => navigate('/interview')}
                  className="inline-flex items-center gap-2 rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 hover:bg-[#EEF3FA] dark:hover:bg-[#1C293B] text-[#172033] dark:text-[#E6F0FF] px-4 py-3 text-sm font-semibold transition-colors"
                >
                  <RotateCcw className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                  <span>Continue Session</span>
                </button>
              )}
            </div>
          </div>

          {/* Right: Compact Current Focus / Quick Actions Panel */}
          <div className="lg:col-span-5">
            {currentFocusDimension ? (
              <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/75 border border-[#DCE3ED] dark:border-[#243247] p-4 sm:p-5 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#64748B] dark:text-[#A6B4C8]">
                    Your Current Focus
                  </span>
                  <span className="inline-flex items-center rounded-md bg-[#DCE8FA] dark:bg-[#1746A2]/25 border border-[#2563EB]/20 dark:border-[#3B82F6]/35 px-2 py-0.5 text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
                    {currentFocusDimension.avg.toFixed(1)} / 5.0
                  </span>
                </div>
                <p className="text-sm font-semibold text-[#172033] dark:text-[#E6F0FF]">
                  {currentFocusDimension.label}
                </p>
                <p className="text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed line-clamp-2">
                  {realImprovementText[0] ||
                    `Your lowest average rubric dimension across evaluated sessions is ${currentFocusDimension.label.toLowerCase()}. Target it in your next practice set.`}
                </p>
                <div className="pt-0.5">
                  <Link
                    to="/weakness"
                    className="inline-flex items-center gap-1 text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:text-[#1D4ED8]"
                  >
                    <span>Explore Weakness Map</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </Link>
                </div>
              </div>
            ) : (
              <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/75 border border-[#DCE3ED] dark:border-[#243247] p-4 sm:p-5 space-y-2.5">
                <span className="block text-xs font-semibold text-[#64748B] dark:text-[#A6B4C8]">
                  Quick Actions
                </span>
                <div className="flex flex-col gap-1.5">
                  <Link
                    to="/practice"
                    className="flex items-center justify-between rounded-lg bg-white dark:bg-[#101722]/80 border border-[#DCE3ED] dark:border-[#243247] px-3 py-2 text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] hover:border-[#2563EB] dark:hover:border-[#3B82F6] transition-colors"
                  >
                    <span>Start a new interview</span>
                    <ArrowRight className="w-3.5 h-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
                  </Link>
                  {hasInProgressSession && (
                    <Link
                      to="/interview"
                      className="flex items-center justify-between rounded-lg bg-white dark:bg-[#101722]/80 border border-[#DCE3ED] dark:border-[#243247] px-3 py-2 text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] hover:border-[#2563EB] dark:hover:border-[#3B82F6] transition-colors"
                    >
                      <span>Continue previous practice</span>
                      <RotateCcw className="w-3.5 h-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
                    </Link>
                  )}
                  <Link
                    to="/history"
                    className="flex items-center justify-between rounded-lg bg-white dark:bg-[#101722]/80 border border-[#DCE3ED] dark:border-[#243247] px-3 py-2 text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] hover:border-[#2563EB] dark:hover:border-[#3B82F6] transition-colors"
                  >
                    <span>Review interview history</span>
                    <ChevronRight className="w-3.5 h-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
                  </Link>
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="p-4 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-500/35 text-red-700 dark:text-red-300 text-sm flex justify-between items-center"
        >
          <span>{error}</span>
          <button type="button" onClick={() => setError('')} aria-label="Dismiss error">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* 1.5 Your Next Practice (Approved Scheduled Session) */}
      <section aria-label="Your Next Practice" className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold text-[#172033] dark:text-[#E6F0FF]">Your Next Practice</h2>
              {nextScheduled && countdownText && (
                <span className="text-xs font-medium text-[#2563EB] dark:text-[#7DB2FF]">
                  · {countdownText}
                </span>
              )}
            </div>
            {nextScheduled ? (
              <>
                <p className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">
                  {nextScheduled.interview_category} · {nextScheduled.target_role} ({nextScheduled.difficulty}) ·{' '}
                  {new Date(nextScheduled.scheduled_at).toLocaleString(undefined, {
                    dateStyle: 'medium',
                    timeStyle: 'short',
                    timeZone: nextScheduled.timezone || undefined,
                  })}{' '}
                  ({nextScheduled.timezone})
                </p>
                {nextScheduled.focus_areas?.length > 0 && (
                  <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                    Focus: {nextScheduled.focus_areas.join(' · ')}
                  </p>
                )}
              </>
            ) : (
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                No upcoming session scheduled. Complete an interview to receive an adaptive recommendation, or manage your plan in Training Schedule.
              </p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <Link to="/schedule" className="btn-secondary text-xs px-3.5 py-2">
              <span>Training Schedule</span>
            </Link>
            {nextScheduled && (
              <button
                type="button"
                onClick={() =>
                  navigate('/practice', {
                    state: {
                      scheduledSessionId: nextScheduled.id,
                      targetRole: nextScheduled.target_role,
                      interviewType: nextScheduled.interview_category,
                      difficulty: nextScheduled.difficulty,
                      experienceLevel: nextScheduled.experience_level,
                    },
                  })
                }
                className="btn-primary text-xs px-4 py-2"
              >
                <span>Start Session</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>
      </section>

      {/* 2. KPI Metrics Strip (Real Backend Data Only) */}
      <section aria-label="Performance Overview" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="relative bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
            Average Score
          </div>
          <div className="mt-2.5 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#172033] dark:text-[#E6F0FF]">
              {avgScore !== null ? `${Math.round(avgScore * 20)}%` : '--'}
            </span>
            {avgScore !== null && (
              <span className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
                ({avgScore.toFixed(1)} / 5.0)
              </span>
            )}
          </div>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-1.5">
            {scoredSessions.length > 0
              ? `Across ${scoredSessions.length} scored ${scoredSessions.length === 1 ? 'session' : 'sessions'}`
              : 'Complete a session to calculate'}
          </p>
        </div>

        <div className="relative bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
            Completed Sessions
          </div>
          <div className="mt-2.5 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#172033] dark:text-[#E6F0FF]">
              {loadingSessions ? '--' : completedCount}
            </span>
            {sessions.length > completedCount && (
              <span className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
                of {sessions.length} started
              </span>
            )}
          </div>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-1.5">
            {sessions.length > 0 ? 'Saved in your History' : 'No sessions recorded yet'}
          </p>
        </div>

        <div className="relative bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
            Best Recorded Score
          </div>
          <div className="mt-2.5 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#2563EB] dark:text-[#7DB2FF]">
              {bestScore !== null ? `${Math.round(bestScore * 20)}%` : '--'}
            </span>
            {bestScore !== null && (
              <span className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
                ({bestScore.toFixed(1)} / 5.0)
              </span>
            )}
          </div>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-1.5">
            {bestScore !== null ? 'Personal best rubric mean' : 'Awaiting first evaluated session'}
          </p>
        </div>

        <div className="relative bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
            Top Focus Area
          </div>
          <div className="mt-2.5">
            <span className="text-base font-bold text-[#172033] dark:text-[#E6F0FF] block truncate">
              {focusAreas.length > 0
                ? focusAreas[0].label
                : rankedDimensions.length > 0
                ? 'All dimensions >= 3.5'
                : 'Setup & Practice'}
            </span>
          </div>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-1.5">
            {focusAreas.length > 0
              ? `Current average: ${focusAreas[0].avg.toFixed(1)} / 5.0`
              : rankedDimensions.length > 0
              ? 'Keep challenging yourself'
              : 'Run a session to identify gaps'}
          </p>
        </div>
      </section>

      {/* 3. Main 2-Column Workspace: Learning Progress + Strengths & Next Practice */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left 7 Cols: Learning Progress Visualization */}
        <section className="relative lg:col-span-7 bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <LearningProgressChart sessions={sessions} />
        </section>

        {/* Right 5 Cols: Strengths, Areas to Improve & Recommended Practice */}
        <section className="relative lg:col-span-5 bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between space-y-5">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="space-y-4">
            <div className="flex items-center justify-between pb-3.5 border-b border-[#DCE3ED] dark:border-[#243247]">
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                Strengths &amp; Focus Areas
              </h2>
              <Link to="/weakness" className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:underline">
                Weakness Map →
              </Link>
            </div>

            {/* Strengths */}
            <div className="space-y-2">
              <span className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5" /> Strongest Skill Areas
              </span>
              {strongestAreas.length > 0 ? (
                <div className="flex flex-wrap gap-2">
                  {strongestAreas.map((s) => (
                    <span
                      key={s.key}
                      className="inline-flex items-center gap-1.5 rounded-full bg-[#DCE8FA] dark:bg-[#1746A2]/20 border border-[#BFDBFE] px-3 py-1 text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF]"
                    >
                      {s.label} · {s.avg.toFixed(1)}
                    </span>
                  ))}
                </div>
              ) : realStrengthText.length > 0 ? (
                <p className="text-xs text-[#334155] dark:text-[#A6B4C8] leading-relaxed bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] rounded-xl p-3">
                  {realStrengthText[0]}
                </p>
              ) : (
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                  Complete a session to highlight your strongest competencies.
                </p>
              )}
            </div>

            {/* Areas needing improvement */}
            <div className="space-y-2">
              <span className="text-xs font-semibold text-amber-800 flex items-center gap-1.5">
                <AlertCircle className="w-3.5 h-3.5 text-amber-700" /> Areas to Improve
              </span>
              {focusAreas.length > 0 ? (
                <div className="flex flex-wrap gap-2">
                  {focusAreas.map((s) => (
                    <span
                      key={s.key}
                      className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 border border-amber-200 px-3 py-1 text-xs font-semibold text-amber-900"
                    >
                      {s.label} · {s.avg.toFixed(1)}
                    </span>
                  ))}
                </div>
              ) : realImprovementText.length > 0 ? (
                <p className="text-xs text-[#334155] dark:text-[#A6B4C8] leading-relaxed bg-amber-50/60 dark:bg-amber-950/35 border border-amber-200 dark:border-amber-500/30 rounded-xl p-3">
                  {realImprovementText[0]}
                </p>
              ) : (
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                  Improvement priorities will appear after your answers are evaluated.
                </p>
              )}
            </div>
          </div>

          {/* Recommended Next Step */}
          <div className="pt-4 border-t border-[#DCE3ED] dark:border-[#243247] space-y-2">
            <span className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] block">
              Recommended Next Practice
            </span>
            <p className="text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
              {focusAreas.length > 0
                ? `Focus your next session on ${focusAreas[0].label}. Review your Weakness Map or start a new practice session.`
                : !hasResume || !hasJobDescription
                ? 'Save your resume and target job description below to enable tailored practice sessions.'
                : 'Your preparation profile is ready. Launch a mock interview to build momentum.'}
            </p>
            <div className="flex flex-wrap gap-2 pt-0.5">
              <button
                type="button"
                onClick={() => navigate(focusAreas.length > 0 ? '/weakness' : '/practice')}
                className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:text-[#1D4ED8] inline-flex items-center gap-1"
              >
                <span>{focusAreas.length > 0 ? 'Inspect Weakness Map' : 'Go to Practice Setup'}</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </section>
      </div>

      {/* 4. Preparation Context Cards + Recent Interview Activity */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Recent Interview Activity */}
        <section className="relative lg:col-span-7 bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center justify-between pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">Recent Interview Activity</h2>
            {sessions.length > 0 && (
              <Link
                to="/history"
                className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:text-[#1D4ED8] inline-flex items-center gap-1"
              >
                View all <ChevronRight className="w-3.5 h-3.5" />
              </Link>
            )}
          </div>

          {loadingSessions ? (
            <p className="text-sm text-[#64748B] dark:text-[#8FA1BA] py-6 text-center">Loading recent sessions...</p>
          ) : sessions.length === 0 ? (
            <div className="py-6 text-center space-y-3">
              <PlayCircle className="w-8 h-8 text-[#2563EB] dark:text-[#7DB2FF] mx-auto opacity-80" />
              <p className="text-sm font-semibold text-[#172033] dark:text-[#E6F0FF]">No recent sessions yet</p>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] max-w-sm mx-auto">
                Start your first practice interview to receive personalized coaching feedback.
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-[#DCE3ED] dark:divide-[#243247]">
              {sessions.slice(0, 4).map((session) => (
                <li key={session.id}>
                  <Link
                    to={`/results/${session.id}`}
                    className="py-3.5 flex items-center justify-between gap-4 hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 -mx-3 px-3 rounded-xl transition-colors group"
                  >
                    <div className="min-w-0">
                      <p className="text-sm font-semibold text-[#172033] dark:text-[#E6F0FF] group-hover:text-[#2563EB] dark:text-[#7DB2FF] truncate">
                        {session.target_role || `Mock Interview #${session.id}`}
                      </p>
                      <div className="flex items-center gap-3 text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                        <span className="inline-flex items-center gap-1">
                          <Calendar className="w-3 h-3" />
                          {session.created_at
                            ? new Date(session.created_at).toLocaleDateString()
                            : 'Recent'}
                        </span>
                        {session.experience_level && (
                          <span className="capitalize">{session.experience_level}</span>
                        )}
                      </div>
                    </div>

                    <div className="flex items-center gap-3 shrink-0">
                      <span
                        className={`px-2.5 py-1 rounded-full text-xs font-semibold ${
                          session.overall_score != null
                            ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                            : 'bg-amber-50 text-amber-800'
                        }`}
                      >
                        {session.overall_score != null
                          ? `${Math.round(session.overall_score * 20)}%`
                          : 'In Progress'}
                      </span>
                      <ChevronRight className="w-4 h-4 text-[#94A3B8] group-hover:text-[#2563EB] dark:text-[#7DB2FF]" />
                    </div>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </section>

        {/* Preparation Profile Materials (Resume & JD) */}
        <section className="relative lg:col-span-5 bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center justify-between pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">Preparation Profile</h2>
            <span
              className={`text-xs font-semibold px-2.5 py-0.5 rounded-full ${
                hasResume && hasJobDescription
                  ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                  : 'bg-amber-50 dark:bg-amber-950/45 text-amber-800 dark:text-amber-300 border border-amber-200 dark:border-amber-500/30'
              }`}
            >
              {hasResume && hasJobDescription ? 'Ready' : 'Incomplete'}
            </span>
          </div>

          <div className="space-y-3">
            <button
              type="button"
              onClick={() => setActiveModal('resume')}
              className="w-full text-left rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 hover:border-[#2563EB] p-4 flex items-center justify-between gap-3 transition-colors group"
            >
              <div className="flex items-center gap-3 min-w-0">
                <div className="p-2 rounded-lg bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] text-[#2563EB] dark:text-[#7DB2FF]">
                  <FileText className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <p className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF] group-hover:text-[#2563EB] dark:text-[#7DB2FF]">
                    Resume Context
                  </p>
                  <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] truncate">
                    {hasResume ? 'Saved: click to update PDF/text' : 'Upload PDF/DOCX or paste resume'}
                  </p>
                </div>
              </div>
              <span className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] shrink-0">
                {hasResume ? 'Edit' : 'Add'}
              </span>
            </button>

            <button
              type="button"
              onClick={() => setActiveModal('role')}
              className="w-full text-left rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 hover:border-[#2563EB] p-4 flex items-center justify-between gap-3 transition-colors group"
            >
              <div className="flex items-center gap-3 min-w-0">
                <div className="p-2 rounded-lg bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] text-[#2563EB] dark:text-[#7DB2FF]">
                  <Briefcase className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <p className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF] group-hover:text-[#2563EB] dark:text-[#7DB2FF]">
                    Job Description
                  </p>
                  <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] truncate">
                    {hasJobDescription ? 'Saved: click to edit posting' : 'Paste target job description'}
                  </p>
                </div>
              </div>
              <span className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] shrink-0">
                {hasJobDescription ? 'Edit' : 'Add'}
              </span>
            </button>
          </div>
        </section>
      </div>

      {/* Modals for Resume & Job Description */}
      {activeModal && (
        <div className="fixed inset-0 bg-[#172B4D]/40 backdrop-blur-[1px] flex items-center justify-center p-4 z-50">
          <div className="bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl max-w-lg w-full p-6 shadow-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247]">
            <div className="flex justify-between items-center mb-4">
              <h3 className="text-lg font-bold text-[#172033] dark:text-[#E6F0FF]">
                {activeModal === 'resume' ? 'Update Your Resume' : 'Target Job Description'}
              </h3>
              <button
                type="button"
                onClick={() => setActiveModal(null)}
                aria-label="Close modal"
                className="text-[#64748B] dark:text-[#8FA1BA] hover:text-[#172033] dark:text-[#E6F0FF] p-1 rounded-lg"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {analysisSuccess ? (
              <div className="py-8 text-center">
                <CheckCircle2 className="w-12 h-12 text-[#2563EB] dark:text-[#7DB2FF] mx-auto mb-3" />
                <p className="font-semibold text-[#172033] dark:text-[#E6F0FF]">{analysisSuccess}</p>
              </div>
            ) : activeModal === 'resume' ? (
              <form onSubmit={handleSaveResume} className="space-y-4">
                <div>
                  <label className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-1.5">
                    Upload PDF or DOCX
                  </label>
                  <label className="flex flex-col items-center justify-center w-full h-28 border-2 border-dashed border-[#CBD5E1] dark:border-[#243247] rounded-xl cursor-pointer bg-[#EDF2F8] dark:bg-[#172233]/65 hover:bg-[#EEF3FA] transition-colors">
                    <div className="flex flex-col items-center justify-center px-4 text-center">
                      <Upload className="w-6 h-6 text-[#2563EB] dark:text-[#7DB2FF] mb-1.5" />
                      <p className="text-xs font-medium text-[#475569] dark:text-[#A6B4C8]">
                        {resumeFile ? resumeFile.name : 'Click to select PDF or DOCX file'}
                      </p>
                    </div>
                    <input
                      type="file"
                      className="hidden"
                      accept=".pdf,.doc,.docx"
                      onChange={(e) => setResumeFile(e.target.files?.[0] || null)}
                    />
                  </label>
                </div>
                <div>
                  <label className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-1.5">
                    Or paste resume text
                  </label>
                  <textarea
                    rows={5}
                    placeholder="Paste your experience, projects, and technical skills..."
                    value={resumeText}
                    onChange={(e) => setResumeText(e.target.value)}
                    className="w-full px-3.5 py-2.5 border border-[#CBD5E1] dark:border-[#243247] rounded-lg text-sm text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
                  />
                </div>
                <div className="flex justify-end gap-3 pt-2">
                  <button
                    type="button"
                    onClick={() => setActiveModal(null)}
                    className="btn-secondary"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={(!resumeFile && !resumeText.trim()) || isAnalyzing}
                    className="btn-primary"
                  >
                    {isAnalyzing && <Loader2 className="w-4 h-4 animate-spin" />}
                    <span>Save Resume</span>
                  </button>
                </div>
              </form>
            ) : (
              <form onSubmit={handleSaveRole} className="space-y-4">
                <div>
                  <label className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-1.5">
                    Paste Job Description
                  </label>
                  <textarea
                    required
                    rows={6}
                    placeholder="Paste the responsibilities and qualifications from the job posting..."
                    value={jobDescription}
                    onChange={(e) => setJobDescription(e.target.value)}
                    className="w-full px-3.5 py-2.5 border border-[#CBD5E1] dark:border-[#243247] rounded-lg text-sm text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
                  />
                </div>
                <div className="flex justify-end gap-3 pt-2">
                  <button
                    type="button"
                    onClick={() => setActiveModal(null)}
                    className="btn-secondary"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={!jobDescription.trim()}
                    className="btn-primary"
                  >
                    Save Description
                  </button>
                </div>
              </form>
            )}
          </div>
        </div>
      )}
      </div>
    </>
  );
}
