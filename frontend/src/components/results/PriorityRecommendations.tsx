import React from 'react';
import { ArrowRight } from 'lucide-react';
import type { InterviewAnswer } from './AnswerReviewItem';
import { GlowingEffect } from '../ui/glowing-effect';

interface PriorityItem {
  id: number;
  weakness: string;
  relatesTo: string;
  targetQuestionIndex?: number;
  whyItMatters: string;
  nextStep: string;
}

interface PriorityRecommendationsProps {
  improvements?: string[];
  nextSteps?: string[];
  answers?: InterviewAnswer[];
  onSelectAnswer?: (index: number) => void;
}

export const PriorityRecommendations: React.FC<PriorityRecommendationsProps> = ({
  improvements = [],
  nextSteps = [],
  answers = [],
  onSelectAnswer,
}) => {
  const validImprovements = Array.from(
    new Set(improvements.filter((item) => typeof item === 'string' && item.trim().length > 0))
  );

  if (validImprovements.length === 0) {
    return null;
  }

  const priorities: PriorityItem[] = [];

  validImprovements.slice(0, 3).forEach((item, index) => {
    let matchedAnswerIndex: number | undefined;
    let relatesTo = 'Core Rubric';

    if (answers && answers.length > 0) {
      const foundIdx = answers.findIndex((a) =>
        a.feedback?.what_to_improve?.some((imp) =>
          imp.toLowerCase().includes(item.slice(0, 25).toLowerCase())
        )
      );

      if (foundIdx !== -1) {
        matchedAnswerIndex = foundIdx;
        const cat = answers[foundIdx].feedback?.rubric?.category || 'general';
        relatesTo = `Question ${foundIdx + 1} · ${cat.replace('_', ' ')}`;
      } else {
        const lowestScored = [...answers.map((a, i) => ({ a, i }))]
          .filter((x) => x.a.score !== null)
          .sort((x, y) => (x.a.score || 0) - (y.a.score || 0))[index];
        if (lowestScored) {
          matchedAnswerIndex = lowestScored.i;
          relatesTo = `Question ${lowestScored.i + 1}`;
        }
      }
    }

    let weakness = item;
    let whyItMatters =
      'Interviewers look for direct ownership, clear reasoning, and concrete examples or outcomes.';
    let nextStep =
      nextSteps[index] ||
      'In your next attempt, state your personal contribution and support it with one specific outcome.';

    if (item.toLowerCase().includes('personal contribution') || item.toLowerCase().includes('what did you do')) {
      weakness = 'Clarify Your Personal Contribution';
      whyItMatters =
        'Hiring managers need to understand what you personally decided and executed rather than overall team activities.';
      nextStep =
        'Use active first-person phrasing (e.g., "I designed", "I debugged", "I benchmarked") to highlight your role.';
    } else if (item.toLowerCase().includes('result') || item.toLowerCase().includes('outcome') || item.toLowerCase().includes('measured')) {
      weakness = 'Support Claims with Measurable Outcomes';
      whyItMatters =
        'Statements about improvement are far more convincing when backed by before-and-after metrics or observable impact.';
      nextStep =
        'Close your answer with a specific result (for example, latency reduction, reliability gain, or time saved).';
    } else if (item.toLowerCase().includes('relevance') || item.toLowerCase().includes('overlap')) {
      weakness = 'Address the Core Question Directly';
      whyItMatters =
        'Opening with background context before answering the specific prompt can make your response seem unfocused.';
      nextStep =
        'Answer the exact question in your opening sentence, then expand with supporting reasoning and examples.';
    } else if (item.toLowerCase().includes('reasoning') || item.toLowerCase().includes('why')) {
      weakness = 'Explain Technical Reasoning & Trade-offs';
      whyItMatters =
        'Strong technical answers articulate why an approach works and what trade-offs were considered against alternatives.';
      nextStep =
        'Add explicit reasoning ("because", "which reduces", "the trade-off is") and compare two viable options.';
    } else if (item.toLowerCase().includes('filler')) {
      weakness = 'Reduce Filler Words in Transitions';
      whyItMatters =
        'Frequent filler words can break your flow during complex explanations.';
      nextStep =
        'Pause briefly for one beat when organizing your next thought instead of using filler phrases.';
    }

    priorities.push({
      id: index,
      weakness,
      relatesTo,
      targetQuestionIndex: matchedAnswerIndex,
      whyItMatters,
      nextStep,
    });
  });

  return (
    <section className="relative bg-white dark:bg-[#101722]/85 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
      <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3.5 border-b border-[#DCE3ED] dark:border-[#243247] mb-5">
        <div>
          <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
            Priority Improvement Areas &amp; Coaching Plan
          </h2>
        </div>
        <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
          {priorities.length} {priorities.length === 1 ? 'focus area' : 'focus areas'} from this session
        </span>
      </div>

      <div className="grid gap-4 md:grid-cols-3">
        {priorities.map((item, idx) => (
          <div
            key={item.id}
            className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-4 flex flex-col justify-between"
          >
            <div>
              <div className="flex items-center justify-between gap-2 mb-2.5">
                <span className="inline-flex items-center px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-900 text-xs font-semibold">
                  Focus #{idx + 1}
                </span>
                <span className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA] capitalize truncate">
                  {item.relatesTo}
                </span>
              </div>

              <h3 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF] leading-snug mb-2">
                {item.weakness}
              </h3>

              <p className="text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed mb-3">
                {item.whyItMatters}
              </p>

              <div className="text-xs text-[#172033] dark:text-[#E6F0FF] leading-relaxed bg-white dark:bg-[#101722]/85 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] rounded-lg p-3">
                <strong className="text-[#2563EB] dark:text-[#7DB2FF] font-semibold block mb-1">
                  Action to practise:
                </strong>
                {item.nextStep}
              </div>
            </div>

            {item.targetQuestionIndex !== undefined && onSelectAnswer && (
              <div className="mt-3.5 pt-3 border-t border-[#DCE3ED] dark:border-[#243247]">
                <button
                  type="button"
                  onClick={() => onSelectAnswer(item.targetQuestionIndex!)}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:text-[#1D4ED8] transition-colors cursor-pointer"
                >
                  <span>Practise Question {item.targetQuestionIndex + 1}</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  );
};
