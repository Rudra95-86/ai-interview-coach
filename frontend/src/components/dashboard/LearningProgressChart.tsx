import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ChevronRight, TrendingUp, TrendingDown, Minus } from 'lucide-react';

export interface DashboardAnswerItem {
  score_breakdown?: {
    substance?: number | null;
    relevance?: number | null;
    supporting_detail?: number | null;
    clarity?: number | null;
  } | null;
}

export interface DashboardChartSession {
  id: number;
  created_at?: string;
  duration?: string;
  overall_score?: number | null;
  target_role?: string;
  sub_scores?: Record<string, number>;
  assessment_coverage?: {
    total_answers?: number;
    evaluated_answers?: number;
  };
  answers?: DashboardAnswerItem[];
}

export type ChartMetricKey =
  | 'overall'
  | 'substance'
  | 'relevance'
  | 'supporting_detail'
  | 'clarity';

const METRIC_OPTIONS: Array<{ key: ChartMetricKey; label: string }> = [
  { key: 'overall', label: 'Overall Score' },
  { key: 'substance', label: 'Substance' },
  { key: 'relevance', label: 'Relevance' },
  { key: 'supporting_detail', label: 'Supporting Detail' },
  { key: 'clarity', label: 'Clarity' },
];

function extractMetricFiveScale(
  session: DashboardChartSession,
  metric: ChartMetricKey
): number | null {
  if (metric === 'overall') {
    return typeof session.overall_score === 'number' && session.overall_score > 0
      ? session.overall_score
      : null;
  }

  const answers = Array.isArray(session.answers) ? session.answers : [];
  const breakdownValues = answers
    .map((ans) => ans.score_breakdown?.[metric])
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0);

  if (breakdownValues.length > 0) {
    return breakdownValues.reduce((sum, v) => sum + v, 0) / breakdownValues.length;
  }

  const sub = session.sub_scores;
  if (!sub) return null;
  if (metric === 'substance' && typeof sub.technical_depth === 'number' && sub.technical_depth > 0) {
    return sub.technical_depth;
  }
  if (metric === 'relevance' && typeof sub.nlp_relevance === 'number' && sub.nlp_relevance > 0) {
    return sub.nlp_relevance;
  }
  if (metric === 'clarity' && typeof sub.nlp_clarity === 'number' && sub.nlp_clarity > 0) {
    return sub.nlp_clarity;
  }
  return null;
}

function formatShortDate(iso?: string, fallback?: string): string {
  if (!iso) return fallback || 'Session';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return fallback || 'Session';
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

function formatFullDate(iso?: string): string {
  if (!iso) return 'Date unavailable';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return 'Date unavailable';
  return d.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  });
}

interface LearningProgressChartProps {
  sessions: DashboardChartSession[];
}

export function LearningProgressChart({ sessions }: LearningProgressChartProps) {
  const [selectedMetric, setSelectedMetric] = useState<ChartMetricKey>('overall');
  const [activePointIndex, setActivePointIndex] = useState<number | null>(null);

  const chronologicalSessions = useMemo(() => {
    return [...sessions]
      .filter((s) => s.overall_score !== null && s.overall_score !== undefined)
      .sort((a, b) => {
        const ta = a.created_at ? new Date(a.created_at).getTime() : 0;
        const tb = b.created_at ? new Date(b.created_at).getTime() : 0;
        if (ta !== tb) return ta - tb;
        return a.id - b.id;
      });
  }, [sessions]);

  const availableMetrics = useMemo(() => {
    return METRIC_OPTIONS.filter((opt) =>
      chronologicalSessions.some((s) => extractMetricFiveScale(s, opt.key) !== null)
    );
  }, [chronologicalSessions]);

  const activeMetric: ChartMetricKey = availableMetrics.some((m) => m.key === selectedMetric)
    ? selectedMetric
    : availableMetrics[0]?.key || 'overall';

  const seriesPoints = useMemo(() => {
    const withMetric = chronologicalSessions
      .map((s, idx) => {
        const score5 = extractMetricFiveScale(s, activeMetric);
        if (score5 === null) return null;
        const pct = Math.min(100, Math.max(0, Math.round(score5 * 20)));
        const overallPct =
          typeof s.overall_score === 'number'
            ? Math.min(100, Math.max(0, Math.round(s.overall_score * 20)))
            : null;
        return {
          id: s.id,
          score5,
          pct,
          overallPct,
          overall5: s.overall_score ?? null,
          shortLabel: formatShortDate(s.created_at, `S${idx + 1}`),
          fullDate: formatFullDate(s.created_at),
          role: s.target_role || `Mock Interview #${s.id}`,
          evaluated: s.assessment_coverage?.evaluated_answers,
          total: s.assessment_coverage?.total_answers,
        };
      })
      .filter((p): p is NonNullable<typeof p> => p !== null);

    return withMetric.slice(-10);
  }, [chronologicalSessions, activeMetric]);

  const summary = useMemo(() => {
    if (seriesPoints.length === 0) {
      return { avgPct: null, recentPct: null, deltaPct: null, trend: 'insufficient' as const };
    }
    const avgPct = Math.round(
      seriesPoints.reduce((sum, p) => sum + p.pct, 0) / seriesPoints.length
    );
    const recentPct = seriesPoints[seriesPoints.length - 1].pct;

    if (seriesPoints.length < 2) {
      return { avgPct, recentPct, deltaPct: null, trend: 'insufficient' as const };
    }

    const splitIdx = Math.floor(seriesPoints.length / 2);
    const previousSlice = seriesPoints.slice(0, splitIdx);
    const recentSlice = seriesPoints.slice(splitIdx);
    const prevAvg =
      previousSlice.reduce((sum, p) => sum + p.pct, 0) / previousSlice.length;
    const recentAvg =
      recentSlice.reduce((sum, p) => sum + p.pct, 0) / recentSlice.length;
    const deltaPct = Math.round(recentAvg - prevAvg);

    const trend =
      deltaPct >= 2 ? ('improving' as const) : deltaPct <= -2 ? ('declining' as const) : ('stable' as const);

    return { avgPct, recentPct, deltaPct, trend };
  }, [seriesPoints]);

  const activeMetricLabel =
    METRIC_OPTIONS.find((m) => m.key === activeMetric)?.label || 'Overall Score';

  // SVG coordinate system
  const svgWidth = 560;
  const svgHeight = 220;
  const padLeft = 40;
  const padRight = 22;
  const padTop = 18;
  const padBottom = 34;
  const plotWidth = svgWidth - padLeft - padRight;
  const plotHeight = svgHeight - padTop - padBottom;

  const plotted = seriesPoints.map((p, idx) => {
    const x =
      seriesPoints.length === 1
        ? padLeft + plotWidth / 2
        : padLeft + (idx / (seriesPoints.length - 1)) * plotWidth;
    const y = padTop + plotHeight - (p.pct / 100) * plotHeight;
    return { ...p, x, y, idx };
  });

  const activePoint =
    activePointIndex !== null && plotted[activePointIndex] ? plotted[activePointIndex] : null;

  return (
    <div className="flex flex-col justify-between h-full">
      <div>
        {/* Header & Metric Filters */}
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-3.5 border-b border-[#DCE3ED] dark:border-[#243247] mb-4">
          <div>
            <h2 className="text-base font-semibold text-[#172033] dark:text-[#E6F0FF]">
              Your Learning Progress
            </h2>
            <p className="text-xs text-[#64748B] dark:text-[#A6B4C8] mt-0.5">
              Evaluated session {activeMetricLabel.toLowerCase()} over time (0–100% scale)
            </p>
          </div>

          {availableMetrics.length > 1 && (
            <div
              role="group"
              aria-label="Chart metric filter"
              className="flex flex-wrap items-center gap-1.5"
            >
              {availableMetrics.map((m) => {
                const isSelected = m.key === activeMetric;
                return (
                  <button
                    key={m.key}
                    type="button"
                    onClick={() => {
                      setSelectedMetric(m.key);
                      setActivePointIndex(null);
                    }}
                    aria-pressed={isSelected}
                    className={`px-2.5 py-1 rounded-lg text-xs font-medium transition-colors border ${
                      isSelected
                        ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/25 border-[#2563EB]/40 dark:border-[#3B82F6]/50 text-[#172033] dark:text-[#E6F0FF]'
                        : 'bg-transparent border-[#DCE3ED] dark:border-[#243247] text-[#64748B] dark:text-[#A6B4C8] hover:bg-[#EDF2F8] dark:hover:bg-[#172233]/70'
                    }`}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Performance Summary Strip */}
        {seriesPoints.length > 0 && (
          <div className="grid grid-cols-3 gap-3 mb-4 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] px-3.5 py-2.5">
            <div>
              <span className="block text-[11px] font-medium text-[#64748B] dark:text-[#A6B4C8]">
                Average ({activeMetricLabel})
              </span>
              <span className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                {summary.avgPct !== null ? `${summary.avgPct}%` : '--'}
              </span>
            </div>
            <div>
              <span className="block text-[11px] font-medium text-[#64748B] dark:text-[#A6B4C8]">
                Most Recent
              </span>
              <span className="text-sm font-bold text-[#2563EB] dark:text-[#7DB2FF]">
                {summary.recentPct !== null ? `${summary.recentPct}%` : '--'}
              </span>
            </div>
            <div>
              <span className="block text-[11px] font-medium text-[#64748B] dark:text-[#A6B4C8]">
                Recent vs Prior
              </span>
              {summary.trend === 'insufficient' ? (
                <span className="text-xs font-medium text-[#64748B] dark:text-[#A6B4C8]">
                  Need 2+ sessions
                </span>
              ) : summary.trend === 'improving' ? (
                <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-700 dark:text-emerald-400">
                  <TrendingUp className="w-3.5 h-3.5" />
                  Improving (+{summary.deltaPct} pts)
                </span>
              ) : summary.trend === 'declining' ? (
                <span className="inline-flex items-center gap-1 text-xs font-semibold text-amber-700 dark:text-amber-300">
                  <TrendingDown className="w-3.5 h-3.5" />
                  Declining ({summary.deltaPct} pts)
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">
                  <Minus className="w-3.5 h-3.5 text-[#64748B] dark:text-[#A6B4C8]" />
                  Stable ({summary.deltaPct !== null && summary.deltaPct >= 0 ? `+${summary.deltaPct}` : summary.deltaPct} pts)
                </span>
              )}
            </div>
          </div>
        )}

        {/* Chart Area */}
        {plotted.length >= 2 ? (
          <div className="relative w-full pt-1">
            {activePoint && (
              <div
                role="status"
                className="pointer-events-none absolute z-20 rounded-xl border border-[#DCE3ED] dark:border-[#3B82F6]/40 bg-white dark:bg-[#1C293B] px-3 py-2 text-xs shadow-md"
                style={{
                  left: `${Math.min(72, Math.max(6, (activePoint.x / svgWidth) * 100 - 12))}%`,
                  top: '0px',
                }}
              >
                <div className="font-semibold text-[#172033] dark:text-[#E6F0FF]">
                  {activePoint.fullDate} · {activePoint.pct}% ({activePoint.score5.toFixed(1)}/5.0)
                </div>
                <div className="text-[11px] text-[#64748B] dark:text-[#A6B4C8] truncate max-w-[220px]">
                  {activePoint.role}
                  {activeMetric !== 'overall' && activePoint.overallPct !== null
                    ? ` · Overall ${activePoint.overallPct}%`
                    : ''}
                  {activePoint.evaluated !== undefined && activePoint.total !== undefined
                    ? ` · ${activePoint.evaluated}/${activePoint.total} scored`
                    : ''}
                </div>
              </div>
            )}

            <svg
              viewBox={`0 0 ${svgWidth} ${svgHeight}`}
              className="w-full h-56 overflow-visible select-none"
              role="img"
              aria-label={`Interview ${activeMetricLabel} progression chart`}
              onMouseLeave={() => setActivePointIndex(null)}
            >
              <defs>
                <linearGradient id="progressAreaGradient" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#3B82F6" stopOpacity="0.18" />
                  <stop offset="100%" stopColor="#3B82F6" stopOpacity="0.0" />
                </linearGradient>
              </defs>

              {/* Horizontal Gridlines & Y-Axis Labels */}
              {[0, 25, 50, 75, 100].map((val) => {
                const y = padTop + plotHeight - (val / 100) * plotHeight;
                return (
                  <g key={val}>
                    <line
                      x1={padLeft}
                      y1={y}
                      x2={svgWidth - padRight}
                      y2={y}
                      className="stroke-[#DCE3ED] dark:stroke-[#243247]"
                      strokeDasharray="3 3"
                    />
                    <text
                      x={padLeft - 8}
                      y={y + 3.5}
                      textAnchor="end"
                      fontSize="10"
                      className="fill-[#64748B] dark:fill-[#A6B4C8]"
                    >
                      {val}%
                    </text>
                  </g>
                );
              })}

              {/* Area + Main Line */}
              {(() => {
                const polyline = plotted.map((p) => `${p.x},${p.y}`).join(' ');
                const baselineY = padTop + plotHeight;
                const area = `${plotted[0].x},${baselineY} ${polyline} ${plotted[plotted.length - 1].x},${baselineY}`;
                return (
                  <>
                    <polygon points={area} fill="url(#progressAreaGradient)" />
                    <polyline
                      fill="none"
                      className="stroke-[#2563EB] dark:stroke-[#3B82F6]"
                      strokeWidth="2.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      points={polyline}
                    />
                  </>
                );
              })()}

              {/* Interactive Data Points */}
              {plotted.map((p) => {
                const isActive = activePointIndex === p.idx;
                return (
                  <g
                    key={p.id}
                    className="cursor-pointer"
                    onMouseEnter={() => setActivePointIndex(p.idx)}
                    onClick={() =>
                      setActivePointIndex((prev) => (prev === p.idx ? null : p.idx))
                    }
                  >
                    {/* Generous invisible hit target for touch/mouse */}
                    <circle cx={p.x} cy={p.y} r="14" fill="transparent" />
                    {isActive && (
                      <circle
                        cx={p.x}
                        cy={p.y}
                        r="8"
                        className="fill-[#3B82F6]/20 dark:fill-[#7DB2FF]/20"
                      />
                    )}
                    <circle
                      cx={p.x}
                      cy={p.y}
                      r={isActive ? '5.5' : '4.5'}
                      className="fill-white dark:fill-[#101722] stroke-[#2563EB] dark:stroke-[#7DB2FF]"
                      strokeWidth="2.5"
                    />
                    <text
                      x={p.x}
                      y={svgHeight - 10}
                      textAnchor="middle"
                      fontSize="10"
                      className={
                        isActive
                          ? 'fill-[#172033] dark:fill-[#E6F0FF] font-semibold'
                          : 'fill-[#64748B] dark:fill-[#A6B4C8]'
                      }
                    >
                      {p.shortLabel}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        ) : (
          <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-6 text-center space-y-2 my-3">
            <TrendingUp className="w-7 h-7 text-[#2563EB] dark:text-[#7DB2FF] mx-auto opacity-80" />
            <h3 className="text-sm font-semibold text-[#172033] dark:text-[#E6F0FF]">
              {plotted.length === 1
                ? `1 evaluated session recorded (${plotted[0].shortLabel})`
                : `No ${activeMetricLabel.toLowerCase()} trend yet`}
            </h3>
            <p className="text-xs text-[#64748B] dark:text-[#A6B4C8] max-w-md mx-auto leading-relaxed">
              {plotted.length === 1
                ? `Your recorded ${activeMetricLabel.toLowerCase()} is ${plotted[0].pct}% (${plotted[0].score5.toFixed(1)} / 5.0). Complete one more evaluated session to plot your progress over time.`
                : 'Your learning progress curve will appear here automatically once you complete at least two evaluated interview sessions.'}
            </p>
          </div>
        )}
      </div>

      <div className="pt-4 mt-2 border-t border-[#DCE3ED] dark:border-[#243247] flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="text-[#64748B] dark:text-[#A6B4C8]">
          Based on {seriesPoints.length} evaluated {seriesPoints.length === 1 ? 'session' : 'sessions'}.
        </span>
        <Link
          to="/history"
          className="font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:text-[#1D4ED8] inline-flex items-center gap-1"
        >
          Full History <ChevronRight className="w-3.5 h-3.5" />
        </Link>
      </div>
    </div>
  );
}

