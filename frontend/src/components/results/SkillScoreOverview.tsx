import React from 'react';
import { HelpCircle } from 'lucide-react';
import type { InterviewAnswer } from './AnswerReviewItem';
import { GlowingEffect } from '../ui/glowing-effect';

interface SkillScoreOverviewProps {
  subScores?: Record<string, number>;
  answers?: InterviewAnswer[];
}

interface RubricDimensionSpec {
  key: 'substance' | 'relevance' | 'supporting_detail' | 'clarity';
  fallbackSubScoreKey?: string;
  label: string;
  weightPct: number;
  description: string;
}

const RUBRIC_DIMENSIONS: RubricDimensionSpec[] = [
  {
    key: 'substance',
    fallbackSubScoreKey: 'technical_depth',
    label: 'Substance',
    weightPct: 35,
    description: 'Reasoning depth, technical trade-offs, and personal ownership.',
  },
  {
    key: 'relevance',
    fallbackSubScoreKey: 'nlp_relevance',
    label: 'Relevance',
    weightPct: 25,
    description: 'Directly answering the exact question and role context.',
  },
  {
    key: 'supporting_detail',
    label: 'Supporting Detail',
    weightPct: 25,
    description: 'Concrete examples, tools, metrics, and verifiable outcomes.',
  },
  {
    key: 'clarity',
    fallbackSubScoreKey: 'nlp_clarity',
    label: 'Clarity',
    weightPct: 15,
    description: 'Logical answer flow, conciseness, and clean structure.',
  },
];

function scorePercent(score: number): number {
  return Math.min(100, Math.max(0, Math.round(score * 20)));
}

function getProgressColor(percent: number): string {
  if (percent >= 65) return 'bg-[#3B82F6]';
  if (percent >= 50) return 'bg-[#3B82F6]/85 dark:bg-[#7DB2FF]';
  return 'bg-[#3B82F6] dark:bg-[#3B82F6]';
}

export const SkillScoreOverview: React.FC<SkillScoreOverviewProps> = ({
  subScores = {},
  answers = [],
}) => {
  // Compute real averages across evaluated answers for all 4 rubric dimensions
  const dimensionAverages: Record<string, number> = {};
  RUBRIC_DIMENSIONS.forEach((dim) => {
    const vals = answers
      .map((a) => a.feedback?.score_breakdown?.[dim.key])
      .filter((v): v is number => typeof v === 'number' && !isNaN(v) && v > 0);
    if (vals.length > 0) {
      dimensionAverages[dim.key] = vals.reduce((acc, v) => acc + v, 0) / vals.length;
    } else if (dim.fallbackSubScoreKey && typeof subScores[dim.fallbackSubScoreKey] === 'number') {
      dimensionAverages[dim.key] = subScores[dim.fallbackSubScoreKey];
    }
  });

  const items = RUBRIC_DIMENSIONS.filter((d) => dimensionAverages[d.key] !== undefined).map((d) => {
    const score = dimensionAverages[d.key];
    return {
      ...d,
      score,
      percent: scorePercent(score),
    };
  });

  if (items.length === 0) {
    return null;
  }

  const sorted = [...items].sort((a, b) => b.score - a.score);
  const strongest = sorted[0];
  const weakest = sorted[sorted.length - 1];

  return (
    <div className="relative bg-white/85 dark:bg-[#101722]/85 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between h-full">
      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
      <div>
        <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3.5 border-b border-[#DCE3ED] dark:border-[#243247] mb-4">
          <div>
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Your Performance at a Glance
            </h2>
          </div>
          <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">Weighted Rubric (0–5.0)</span>
        </div>

        <div className="space-y-3">
          {items.map((item) => {
            const barColor = getProgressColor(item.percent);
            return (
              <div
                key={item.key}
                className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3.5"
              >
                <div className="flex items-baseline justify-between gap-2 mb-1">
                  <div className="min-w-0 flex items-center gap-2">
                    <h3 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                      {item.label}
                    </h3>
                    <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]">
                      {item.weightPct}% weight
                    </span>
                  </div>

                  <div className="flex items-baseline gap-1 shrink-0">
                    <span className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                      {item.score.toFixed(1)}
                    </span>
                    <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">/ 5.0</span>
                  </div>
                </div>

                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] leading-snug mb-2">
                  {item.description}
                </p>

                <div
                  className="h-2 w-full rounded-full bg-white dark:bg-[#101722]/85 border border-[#DCE3ED] dark:border-[#243247] overflow-hidden"
                  role="progressbar"
                  aria-valuenow={item.percent}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-label={`${item.label}: ${item.score.toFixed(1)} out of 5`}
                >
                  <div
                    className={`h-full transition-[width,background-color] duration-500 ${barColor}`}
                    style={{ width: `${item.percent}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="mt-4 pt-3 border-t border-[#DCE3ED] dark:border-[#243247] text-xs text-[#64748B] dark:text-[#8FA1BA] flex items-start gap-1.5">
        <HelpCircle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
        <span>
          Strongest dimension: <strong className="text-[#172033] dark:text-[#E6F0FF]">{strongest.label}</strong> ({strongest.score.toFixed(1)}/5.0).{' '}
          {weakest.key !== strongest.key && (
            <>
              Biggest gain opportunity: <strong className="text-[#172033] dark:text-[#E6F0FF]">{weakest.label}</strong> ({weakest.score.toFixed(1)}/5.0).
            </>
          )}
        </span>
      </div>
    </div>
  );
};
