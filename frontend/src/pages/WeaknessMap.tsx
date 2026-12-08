import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  ArrowRight,
  PlayCircle,
  CheckCircle2,
  HelpCircle,
} from 'lucide-react';
import api from '../lib/api';
import { LoaderOne } from '../components/ui/loader-one';
import { GlowingEffect } from '../components/ui/glowing-effect';
import { CanvasText } from '../components/ui/canvas-text';

type BaseInterviewItem = {
  id: number;
  created_at?: string;
  overall_score?: number | null;
};

type AnswerItem = {
  id?: number;
  question_text?: string;
  score?: number | null;
  feedback?: {
    score_breakdown?: Record<string, number>;
    rubric_breakdown?: Record<string, number>;
    what_worked?: string[];
    what_to_improve?: string[];
    suggestion?: string;
  };
};

type DetailedInterview = {
  id: number;
  created_at?: string;
  overall_score?: number | null;
  target_role?: string;
  sub_scores?: Record<string, number>;
  strengths?: string[];
  improvements?: string[];
  next_steps?: string[];
  answers?: AnswerItem[];
};

type SkillAggregate = {
  key: string;
  label: string;
  weightLabel: string;
  description: string;
  scores: number[];
  average: number | null;
};

const SKILL_CONFIG = [
  {
    key: 'substance',
    fallbackKey: 'technical_depth',
    label: 'Substance & Technical Reasoning',
    weightLabel: '35% rubric weight',
    description: 'Explaining why approaches work, trade-offs, and personal technical ownership.',
  },
  {
    key: 'relevance',
    fallbackKey: 'nlp_relevance',
    label: 'Question Relevance',
    weightLabel: '25% rubric weight',
    description: 'Directly addressing the exact question asked with appropriate domain concepts.',
  },
  {
    key: 'supporting_detail',
    fallbackKey: '',
    label: 'Supporting Evidence & Outcomes',
    weightLabel: '25% rubric weight',
    description: 'Backing claims with concrete tools, examples, and measurable results.',
  },
  {
    key: 'clarity',
    fallbackKey: 'nlp_clarity',
    label: 'Clarity & Answer Structure',
    weightLabel: '15% rubric weight',
    description: 'Logical structure (such as STAR), concise delivery, and minimal filler.',
  },
];

export default function WeaknessMap() {
  const navigate = useNavigate();
  const [sessions, setSessions] = useState<DetailedInterview[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    const loadData = async () => {
      try {
        const res = await api.get<BaseInterviewItem[] | { interviews: BaseInterviewItem[] }>('/interviews/');
        const list = Array.isArray(res.data) ? res.data : res.data?.interviews || [];

        const detailResults = await Promise.allSettled(
          list.slice(0, 10).map((item) => api.get<DetailedInterview>(`/interviews/${item.id}`))
        );

        if (!active) return;

        const loaded: DetailedInterview[] = [];
        detailResults.forEach((result) => {
          if (result.status === 'fulfilled' && result.value.data) {
            loaded.push(result.value.data);
          }
        });
        setSessions(loaded);
      } catch {
        if (active) setError('Unable to load interview data for Weakness Map.');
      } finally {
        if (active) setLoading(false);
      }
    };

    void loadData();
    return () => {
      active = false;
    };
  }, []);

  // Aggregate real skill dimension scores across evaluated answers
  const skillAggregates: SkillAggregate[] = SKILL_CONFIG.map((cfg) => {
    const scores: number[] = [];

    sessions.forEach((session) => {
      let foundInAnswers = false;
      (session.answers || []).forEach((ans) => {
        const breakdown = ans.feedback?.score_breakdown || ans.feedback?.rubric_breakdown;
        if (breakdown && typeof breakdown[cfg.key] === 'number') {
          scores.push(breakdown[cfg.key]);
          foundInAnswers = true;
        }
      });

      if (!foundInAnswers && cfg.fallbackKey && session.sub_scores) {
        const sub = session.sub_scores[cfg.fallbackKey];
        if (typeof sub === 'number' && sub > 0) {
          scores.push(sub);
        }
      }
    });

    const average =
      scores.length > 0
        ? Number((scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1))
        : null;

    return {
      key: cfg.key,
      label: cfg.label,
      weightLabel: cfg.weightLabel,
      description: cfg.description,
      scores,
      average,
    };
  });

  const measuredSkills = skillAggregates.filter((s) => s.average !== null);
  const strongerSkills = measuredSkills
    .filter((s) => (s.average ?? 0) >= 3.5)
    .sort((a, b) => (b.average ?? 0) - (a.average ?? 0));
  const weakerSkills = measuredSkills
    .filter((s) => (s.average ?? 0) < 3.5)
    .sort((a, b) => (a.average ?? 0) - (b.average ?? 0));

  // Collect real unique strengths and improvement suggestions from sessions
  const observedStrengths = Array.from(
    new Set(
      sessions.flatMap((s) => s.strengths || []).filter((t) => typeof t === 'string' && t.trim())
    )
  ).slice(0, 4);

  const observedImprovements: Array<{ text: string; sessionId: number; role: string }> = [];
  const seenImp = new Set<string>();
  sessions.forEach((s) => {
    (s.improvements || []).forEach((imp) => {
      const clean = typeof imp === 'string' ? imp.trim() : '';
      if (clean && !seenImp.has(clean.toLowerCase())) {
        seenImp.add(clean.toLowerCase());
        observedImprovements.push({
          text: clean,
          sessionId: s.id,
          role: s.target_role || `Session #${s.id}`,
        });
      }
    });
  });

  if (loading) {
    return (
      <div className="py-16 flex items-center justify-center">
        <LoaderOne size="md" label="Analyzing your skill performance across sessions..." />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 border-b border-[#DCE3ED] dark:border-[#243247] pb-5">
        <div>
          <p className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
            Skill development
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight mt-1">
            Weakness Map &amp; <CanvasText text="Growth" />
          </h1>
          <p className="text-sm text-[#475569] dark:text-[#A6B4C8] mt-1 max-w-2xl">
            Identify your strongest competencies and focus areas based on evaluated rubric scores across your recorded sessions.
          </p>
        </div>
        <button
          type="button"
          onClick={() => navigate('/practice')}
          className="btn-primary shrink-0"
        >
          <PlayCircle className="w-4 h-4" />
          <span>Practise Weak Areas</span>
        </button>
      </div>

      {error && (
        <div role="alert" className="p-4 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-500/35 text-red-700 dark:text-red-300 text-sm">
          {error}
        </div>
      )}

      {/* Stronger vs Weaker Summary Banner */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <section className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">Stronger Skill Areas</h2>
          </div>

          {strongerSkills.length > 0 ? (
            <ul className="space-y-3">
              {strongerSkills.map((skill) => (
                <li
                  key={skill.key}
                  className="rounded-xl bg-[#DCE8FA] dark:bg-[#1746A2]/20 border border-[#BFDBFE] dark:border-[#3B82F6]/35 p-3.5 flex items-center justify-between gap-3"
                >
                  <div>
                    <p className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">{skill.label}</p>
                    <p className="text-xs text-[#475569] dark:text-[#A6B4C8] mt-0.5">
                      Based on {skill.scores.length} evaluated {skill.scores.length === 1 ? 'response' : 'responses'}
                    </p>
                  </div>
                  <span className="text-sm font-bold text-[#2563EB] dark:text-[#7DB2FF] shrink-0">
                    {skill.average?.toFixed(1)} / 5.0
                  </span>
                </li>
              ))}
            </ul>
          ) : observedStrengths.length > 0 ? (
            <ul className="space-y-2 text-xs sm:text-sm text-[#334155] dark:text-[#A6B4C8]">
              {observedStrengths.map((str, idx) => (
                <li key={idx} className="flex items-start gap-2 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3">
                  <CheckCircle2 className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF] shrink-0 mt-0.5" />
                  <span>{str}</span>
                </li>
              ))}
            </ul>
          ) : (
            <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 text-xs text-[#64748B] dark:text-[#8FA1BA] leading-relaxed">
              No strengths measured above 3.5 yet, or no evaluated sessions recorded. Complete a mock interview to populate your strengths.
            </div>
          )}
        </section>

        <section className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">Priority Skill Gaps</h2>
          </div>

          {weakerSkills.length > 0 ? (
            <ul className="space-y-3">
              {weakerSkills.map((skill) => (
                <li
                  key={skill.key}
                  className="rounded-xl bg-amber-50/70 dark:bg-amber-950/35 border border-amber-200 dark:border-amber-500/30 p-3.5 flex items-center justify-between gap-3"
                >
                  <div>
                    <p className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">{skill.label}</p>
                    <p className="text-xs text-[#475569] dark:text-[#A6B4C8] mt-0.5">
                      Measured below 3.5 across {skill.scores.length} evaluated {skill.scores.length === 1 ? 'response' : 'responses'}
                    </p>
                  </div>
                  <span className="text-sm font-bold text-amber-900 dark:text-amber-300 shrink-0">
                    {skill.average?.toFixed(1)} / 5.0
                  </span>
                </li>
              ))}
            </ul>
          ) : measuredSkills.length === 0 ? (
            <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 text-xs text-[#64748B] dark:text-[#8FA1BA] leading-relaxed">
              <strong>Not yet measured:</strong> Complete and evaluate at least one interview answer so we can distinguish genuine skill gaps from missing data.
            </div>
          ) : (
            <div className="rounded-xl bg-[#DCE8FA] dark:bg-[#1746A2]/20 border border-[#BFDBFE] dark:border-[#3B82F6]/35 p-4 text-xs text-[#1D4ED8] dark:text-[#7DB2FF] leading-relaxed">
              All measured rubric dimensions currently average 3.5 or higher. Continue practising harder difficulty prompts to challenge yourself.
            </div>
          )}
        </section>
      </div>

      {/* Complete 4-Dimension Skill Breakdown (Distinguishing Missing Data from Weak Scores) */}
      <section className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-5">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
          <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
            Competency Breakdown Across Rubric Dimensions
          </h2>
          <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
            {sessions.length > 0
              ? `Aggregated from ${sessions.length} recent ${sessions.length === 1 ? 'session' : 'sessions'}`
              : 'No recorded sessions yet'}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {skillAggregates.map((skill) => {
            const isMeasured = skill.average !== null;
            const isWeak = isMeasured && (skill.average ?? 0) < 3.5;
            const pct = isMeasured ? Math.min(100, Math.round((skill.average ?? 0) * 20)) : 0;

            return (
              <div
                key={skill.key}
                className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 p-4 flex flex-col justify-between gap-3"
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">{skill.label}</h3>
                      <span className="text-[11px] font-medium text-[#64748B] dark:text-[#8FA1BA]">{skill.weightLabel}</span>
                    </div>

                    {isMeasured ? (
                      <span
                        className={`text-xs font-bold px-2.5 py-0.5 rounded-full ${
                          isWeak
                            ? 'bg-amber-100 text-amber-900'
                            : 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                        }`}
                      >
                        {skill.average?.toFixed(1)} / 5.0
                      </span>
                    ) : (
                      <span className="text-xs font-medium px-2.5 py-0.5 rounded-full bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] text-[#64748B] dark:text-[#8FA1BA]">
                        Not Yet Measured
                      </span>
                    )}
                  </div>

                  <p className="text-xs text-[#475569] dark:text-[#A6B4C8] mt-2 leading-relaxed">{skill.description}</p>
                </div>

                <div className="space-y-1.5">
                  <div className="h-2 w-full rounded-full bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] overflow-hidden">
                    <div
                      className={`h-full transition-[width,background-color] duration-300 ${
                        !isMeasured ? 'bg-transparent' : isWeak ? 'bg-amber-600' : 'bg-[#3B82F6]'
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <p className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                    {isMeasured
                      ? `Measured across ${skill.scores.length} evaluated ${skill.scores.length === 1 ? 'answer' : 'answers'}`
                      : 'Missing data: complete an answer evaluation to measure this skill'}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Actionable Practice Suggestions from Real Session Feedback */}
      <section className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <div className="pb-3 border-b border-[#DCE3ED] dark:border-[#243247]">
          <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
            Actionable Practice Recommendations
          </h2>
        </div>

        {observedImprovements.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            {observedImprovements.slice(0, 6).map((item, idx) => (
              <div
                key={idx}
                className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 p-4 flex flex-col justify-between gap-3"
              >
                <p className="text-xs sm:text-sm text-[#172033] dark:text-[#E6F0FF] leading-relaxed">{item.text}</p>
                <div className="flex items-center justify-between pt-2 border-t border-[#DCE3ED] dark:border-[#243247] text-xs">
                  <span className="text-[#64748B] dark:text-[#8FA1BA] truncate max-w-[60%]">From: {item.role}</span>
                  <Link
                    to={`/results/${item.sessionId}`}
                    className="inline-flex items-center gap-1 font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:text-[#1D4ED8]"
                  >
                    <span>Review &amp; Retry</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </Link>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-6 text-center space-y-3">
            <p className="text-sm text-[#475569] dark:text-[#A6B4C8]">
              No recurring feedback items recorded yet. Complete a practice interview to receive personalized recommendations.
            </p>
            <button
              type="button"
              onClick={() => navigate('/practice')}
              className="btn-primary"
            >
              Start Practice Interview
            </button>
          </div>
        )}

        <div className="pt-3 border-t border-[#DCE3ED] dark:border-[#243247] text-xs text-[#64748B] dark:text-[#8FA1BA] flex items-start gap-2">
          <HelpCircle className="w-4 h-4 text-[#94A3B8] shrink-0 mt-0.5" />
          <span>
            Weakness Map aggregates your evaluated transcript rubric scores and coaching feedback. Camera framing and facial-expression outputs are never treated as skill deficits or competence measurements.
          </span>
        </div>
      </section>
    </div>
  );
}
