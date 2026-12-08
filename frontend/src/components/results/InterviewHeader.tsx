import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Calendar,
  Clock,
  CheckCircle2,
  FileCheck2,
  ShieldCheck,
  BookOpen,
  Briefcase,
  Award,
  History,
  PlayCircle,
  LayoutDashboard,
  Printer,
  Share2,
  Check,
} from 'lucide-react';
import { GlowingEffect } from '../ui/glowing-effect';
import { CanvasText } from '../ui/canvas-text';

interface InterviewHeaderProps {
  interviewId: number | string;
  targetRole?: string | null;
  experienceLevel?: string | null;
  createdAt?: string;
  duration?: string;
  durationSeconds?: number;
  answersCount: number;
  evaluatedAnswersCount: number;
  scoreSourceLabel: string;
  allEvaluatedAnswersAiScored: boolean;
  aiEvaluatedCount: number;
}

function formatDuration(seconds?: number, fallbackText?: string): string {
  if (seconds && seconds > 0) {
    const mins = Math.floor(seconds / 60);
    const remainder = Math.round(seconds % 60);
    return mins > 0 ? `${mins}m ${remainder}s` : `${remainder}s`;
  }
  return fallbackText || 'Duration not measured';
}

export const InterviewHeader: React.FC<InterviewHeaderProps> = ({
  interviewId,
  targetRole,
  experienceLevel,
  createdAt,
  duration,
  durationSeconds,
  answersCount,
  evaluatedAnswersCount,
  allEvaluatedAnswersAiScored,
  aiEvaluatedCount,
}) => {
  const [copied, setCopied] = useState(false);

  const formattedDate = createdAt
    ? new Date(createdAt).toLocaleDateString('en-US', {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      })
    : 'Completed Session';

  const durationStr = formatDuration(durationSeconds, duration);
  const coveragePct = answersCount > 0 ? Math.round((evaluatedAnswersCount / answersCount) * 100) : 0;
  const completionLabel =
    answersCount > 0 && evaluatedAnswersCount >= answersCount
      ? 'Completed'
      : evaluatedAnswersCount > 0
      ? 'Partially Evaluated'
      : 'In Progress';

  const assessmentLabel = allEvaluatedAnswersAiScored
    ? 'Gemini AI Verified Rubric'
    : aiEvaluatedCount > 0
    ? 'Combined AI & Local Rubric'
    : 'Local Deterministic NLP Rubric';

  const handleShare = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard may be unavailable
    }
  };

  return (
    <section className="relative bg-white dark:bg-[#101722]/85 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-5 sm:p-6 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
      <div className="flex flex-col xl:flex-row xl:items-center xl:justify-between gap-5">
        {/* Left: Assessment Identity */}
        <div className="flex items-start gap-4 min-w-0">
          <div className="h-11 w-11 shrink-0 rounded-xl bg-[#DCE8FA] dark:bg-[#1746A2]/20 border border-[#BFDBFE] dark:border-[#243247] flex items-center justify-center">
            <Award className="h-5 w-5 text-[#2563EB] dark:text-[#7DB2FF]" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[#64748B] dark:text-[#8FA1BA]">
              <span className="font-semibold text-[#2563EB] dark:text-[#7DB2FF] bg-[#DCE8FA] dark:bg-[#1746A2]/20 px-2.5 py-0.5 rounded-full">
                Session #{interviewId}
              </span>
              {experienceLevel && (
                <span className="inline-flex items-center gap-1 capitalize font-medium text-[#334155] dark:text-[#A6B4C8]">
                  <Briefcase className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
                  {experienceLevel}
                </span>
              )}
              <span className="inline-flex items-center gap-1">
                <Calendar className="h-3.5 w-3.5" />
                {formattedDate}
              </span>
            </div>
            <h1 className="mt-1.5 text-xl sm:text-2xl font-bold tracking-tight text-[#172033] dark:text-[#E6F0FF] break-words">
              {targetRole ? (
                <>
                  {targetRole}: <CanvasText text="Interview Assessment" />
                </>
              ) : (
                <>
                  Interview <CanvasText text="Coaching Report" />
                </>
              )}
            </h1>
            <p className="mt-0.5 text-xs sm:text-sm text-[#475569] dark:text-[#A6B4C8]">
              Structured coaching evaluation grounded in your session transcripts and weighted rubric criteria.
            </p>
          </div>
        </div>

        {/* Right: Session Information & Primary Actions */}
        <div className="flex flex-col items-start xl:items-end gap-3 shrink-0">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 px-2.5 py-1 font-medium text-[#172033] dark:text-[#E6F0FF]">
              <CheckCircle2 className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
              {completionLabel} ({evaluatedAnswersCount}/{answersCount} · {coveragePct}%)
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 px-2.5 py-1 font-medium text-[#475569] dark:text-[#A6B4C8]">
              <Clock className="h-3.5 w-3.5 text-[#64748B] dark:text-[#8FA1BA]" />
              {durationStr}
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-semibold ${
                allEvaluatedAnswersAiScored
                  ? 'border-[#BFDBFE] dark:border-[#243247] bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                  : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 text-[#172033] dark:text-[#E6F0FF]'
              }`}
            >
              {allEvaluatedAnswersAiScored ? (
                <ShieldCheck className="h-3.5 w-3.5" />
              ) : aiEvaluatedCount > 0 ? (
                <FileCheck2 className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
              ) : (
                <BookOpen className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
              )}
              {assessmentLabel}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2 print:hidden">
            <Link
              to="/practice"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#3B82F6] hover:bg-[#3B82F6] text-white px-3 py-1.5 text-xs font-semibold transition-colors"
            >
              <PlayCircle className="h-3.5 w-3.5" />
              Practice Again
            </Link>
            <Link
              to="/history"
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#172233]/75 hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 px-3 py-1.5 text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] transition-colors"
            >
              <History className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
              View History
            </Link>
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#172233]/75 hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 px-3 py-1.5 text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] transition-colors"
            >
              <LayoutDashboard className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
              Return to Dashboard
            </Link>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#172233]/75 hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 px-2.5 py-1.5 text-xs font-medium text-[#475569] dark:text-[#A6B4C8] transition-colors cursor-pointer"
            >
              <Printer className="h-3.5 w-3.5" />
              Print
            </button>
            <button
              type="button"
              onClick={handleShare}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#172233]/75 hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 px-2.5 py-1.5 text-xs font-medium text-[#475569] dark:text-[#A6B4C8] transition-colors cursor-pointer"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" /> : <Share2 className="h-3.5 w-3.5" />}
              {copied ? 'Copied' : 'Share'}
            </button>
          </div>
        </div>
      </div>
    </section>
  );
};
