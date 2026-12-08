import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { GlowingEffect } from '../ui/glowing-effect';

export interface ScoringStatus {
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
}

interface OverallPerformanceProps {
  overallScore: number | null; // out of 5.0
  scoreMethod?: string;
  strongestArea?: string | null;
  primaryImprovement?: string | null;
  scoreSourceLabel: string;
  evaluatedCount: number;
  totalCount: number;
  scoringStatus?: ScoringStatus;
}

export const OverallPerformance: React.FC<OverallPerformanceProps> = ({
  overallScore,
  strongestArea,
  primaryImprovement,
  scoreSourceLabel,
  evaluatedCount,
  totalCount,
}) => {
  const percent =
    overallScore !== null && !isNaN(overallScore)
      ? Math.min(100, Math.max(0, Math.round(overallScore * 20)))
      : null;

  const getInterpretation = (pct: number | null) => {
    if (pct === null) {
      return {
        badge: 'Evaluation Pending',
        badgeBg: 'bg-[#EDF2F8] dark:bg-[#172233]/75 text-[#475569] dark:text-[#A6B4C8] border-[#DCE3ED] dark:border-[#243247]',
        summary:
          'Your answers are being processed. Once evaluated, your overall score and coaching summary will appear here.',
        color: 'text-[#64748B] dark:text-[#8FA1BA]',
        stroke: '#94A3B8',
      };
    }
    if (pct >= 80) {
      return {
        badge: 'Strong Readiness',
        badgeBg: 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border-[#BFDBFE] dark:border-[#243247]',
        summary:
          'Your answers show clear structure, direct reasoning, and strong supporting details across the evaluated questions.',
        color: 'text-[#2563EB] dark:text-[#7DB2FF]',
        stroke: '#2563EB',
      };
    }
    if (pct >= 65) {
      return {
        badge: 'Solid Foundation',
        badgeBg: 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border-[#BFDBFE] dark:border-[#243247]',
        summary:
          'You addressed the questions with relevant concepts. Adding explicit trade-offs and measurable results will elevate your answers.',
        color: 'text-[#2563EB] dark:text-[#7DB2FF]',
        stroke: '#2563EB',
      };
    }
    if (pct >= 50) {
      return {
        badge: 'Developing',
        badgeBg: 'bg-amber-50 dark:bg-amber-950/50 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-800/60',
        summary:
          'Key concepts are present, but answers need clearer structure (such as STAR), causal reasoning, and concrete examples.',
        color: 'text-amber-800 dark:text-amber-300',
        stroke: '#D97706',
      };
    }
    return {
      badge: 'Needs Focused Practice',
      badgeBg: 'bg-amber-50 dark:bg-amber-950/50 text-amber-900 dark:text-amber-300 border-amber-300 dark:border-amber-800/60',
      summary:
        'Responses were brief or lacked direct evidence. Focus on answering the core question directly with one concrete example.',
      color: 'text-amber-900 dark:text-amber-300',
      stroke: '#D97706',
    };
  };

  const interpretation = getInterpretation(percent);
  const radius = 56;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset =
    percent !== null ? circumference - (percent / 100) * circumference : circumference;

  const headline =
    percent === null
      ? 'Processing Report'
      : percent >= 80
      ? 'Strong Readiness'
      : percent >= 65
      ? 'Solid Progress'
      : 'Good Effort';

  return (
    <div className="relative bg-white/90 dark:bg-[#101722]/85 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col h-full">
      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE3ED] dark:border-[#243247] mb-5">
          <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
            Overall Coaching Score
          </h2>
          <span className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
            {scoreSourceLabel}
          </span>
        </div>

        <div className="flex flex-col sm:flex-row items-center gap-6">
          {/* Circular Score Ring */}
          <div className="relative h-32 w-32 shrink-0 flex items-center justify-center">
            <svg className="h-32 w-32 -rotate-90" viewBox="0 0 128 128" aria-hidden="true">
              <circle
                cx="64"
                cy="64"
                r={radius}
                fill="none"
                stroke="currentColor"
                strokeWidth="10"
                className="text-[#DCE4EF] dark:text-[#263B57]"
              />
              <circle
                cx="64"
                cy="64"
                r={radius}
                fill="none"
                stroke={interpretation.stroke}
                strokeWidth="10"
                strokeLinecap="round"
                strokeDasharray={circumference}
                strokeDashoffset={strokeDashoffset}
                className="transition-colors duration-700"
              />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <span className="text-3xl font-extrabold tracking-tight text-[#172033] dark:text-[#E6F0FF]">
                {percent !== null ? `${percent}%` : '--'}
              </span>
              <span className="text-xs font-semibold text-[#64748B] dark:text-[#8FA1BA]">
                {overallScore !== null ? `${overallScore.toFixed(1)} / 5.0` : 'Pending'}
              </span>
            </div>
          </div>

          <div className="space-y-2.5 text-center sm:text-left flex-1">
            <div className="flex flex-wrap items-center justify-center sm:justify-start gap-2">
              <span
                className={`inline-flex items-center rounded-full border px-3 py-0.5 text-xs font-semibold ${interpretation.badgeBg}`}
              >
                {interpretation.badge}
              </span>
              <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                {evaluatedCount}/{totalCount} scored
              </span>
            </div>
            <h3 className="text-lg font-bold text-[#172033] dark:text-[#E6F0FF]">
              {headline}
            </h3>
            <p className="text-xs sm:text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
              {interpretation.summary}
            </p>
            <div className="pt-1">
              <Link
                to="/practice"
                className="inline-flex items-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#3B82F6] text-white px-4 py-2 text-xs font-semibold transition-colors shadow-xs"
              >
                <span>Practice Again</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>
        </div>
      </div>

      {(strongestArea || primaryImprovement) && (
        <div className="mt-5 pt-4 border-t border-[#DCE3ED] dark:border-[#243247] grid grid-cols-1 sm:grid-cols-2 items-stretch gap-3 text-xs leading-relaxed">
          {strongestArea && (
            <div className="rounded-xl bg-[#DCE8FA]/70 dark:bg-[#1746A2]/20 border border-[#BFDBFE]/70 dark:border-[#243247] px-3.5 py-2.5 text-[#1D4ED8] dark:text-[#A6B4C8] break-words">
              <strong className="text-[#2563EB] dark:text-[#7DB2FF]">Strongest: </strong>
              <span>{strongestArea}</span>
            </div>
          )}
          {primaryImprovement && (
            <div className="rounded-xl bg-amber-50/70 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/50 px-3.5 py-2.5 text-amber-900 dark:text-amber-200 break-words">
              <strong className="text-amber-800 dark:text-amber-300">Focus: </strong>
              <span>{primaryImprovement}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
