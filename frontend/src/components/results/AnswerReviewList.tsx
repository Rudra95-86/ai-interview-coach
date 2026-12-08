import React, { useState } from 'react';
import {
  AnswerReviewItem,
  type InterviewAnswer,
} from './AnswerReviewItem';
import {
  ListFilter,
  CheckCircle2,
  AlertCircle,
} from 'lucide-react';

interface AnswerReviewListProps {
  answers: InterviewAnswer[];
  interviewId: number;
  onSaveTranscript: (answer: InterviewAnswer, newTranscript: string) => Promise<void>;
  onRetryTranscription: (answer: InterviewAnswer) => Promise<void>;
  onReevaluateAnswer: (answer: InterviewAnswer) => Promise<void>;
  isSavingTranscript: boolean;
  isRetryingTranscription: boolean;
  isReevaluating: boolean;
  runningManualReview: boolean;
  activeAnswerIndex?: number | null;
  onSelectAnswerIndex?: (index: number) => void;
}

type FilterType = 'all' | 'strong' | 'needs_review';

export const AnswerReviewList: React.FC<AnswerReviewListProps> = ({
  answers,
  interviewId,
  onSaveTranscript,
  onRetryTranscription,
  onReevaluateAnswer,
  isSavingTranscript,
  isRetryingTranscription,
  isReevaluating,
  runningManualReview,
  activeAnswerIndex,
  onSelectAnswerIndex,
}) => {
  const [filter, setFilter] = useState<FilterType>('all');
  const [viewMode, setViewMode] = useState<'focused' | 'all'>('focused');
  const [selectedIndex, setSelectedIndex] = useState<number>(0);
  const [expandedIndices, setExpandedIndices] = useState<Record<number, boolean>>({
    0: true,
  });

  // When activeAnswerIndex changes from outside (e.g. Priority Recommendation click)
  React.useEffect(() => {
    if (activeAnswerIndex !== undefined && activeAnswerIndex !== null) {
      setSelectedIndex(activeAnswerIndex);
      setExpandedIndices((prev) => ({
        ...prev,
        [activeAnswerIndex]: true,
      }));
      const el = document.getElementById(
        viewMode === 'focused' ? 'answer-review-section' : `answer-${activeAnswerIndex}`
      );
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }
  }, [activeAnswerIndex, viewMode]);

  const isStrong = (a: InterviewAnswer) => {
    return a.score !== null && a.score * 20 >= 70;
  };

  const needsReview = (a: InterviewAnswer) => {
    return (
      a.score === null ||
      a.score * 20 < 70 ||
      a.evaluation_status === 'failed' ||
      !a.transcript?.trim() ||
      /^no (?:transcript|response) recorded/i.test(a.transcript.trim())
    );
  };

  const strongCount = answers.filter(isStrong).length;
  const needsReviewCount = answers.filter(needsReview).length;
  const allCount = answers.length;

  const filteredAnswers = answers
    .map((answer, originalIndex) => ({ answer, originalIndex }))
    .filter(({ answer }) => {
      if (filter === 'strong') return isStrong(answer);
      if (filter === 'needs_review') return needsReview(answer);
      return true;
    });

  const toggleExpand = (index: number) => {
    setExpandedIndices((prev) => ({
      ...prev,
      [index]: !prev[index],
    }));
  };

  const handleExpandAll = () => {
    setViewMode('all');
    const allExpanded: Record<number, boolean> = {};
    answers.forEach((_, idx) => {
      allExpanded[idx] = true;
    });
    setExpandedIndices(allExpanded);
  };

  const handleCollapseAll = () => {
    setViewMode('all');
    setExpandedIndices({});
  };

  const handleJumpToQuestion = (index: number) => {
    setSelectedIndex(index);
    setExpandedIndices((prev) => ({
      ...prev,
      [index]: true,
    }));
    onSelectAnswerIndex?.(index);
    if (viewMode === 'all') {
      const el = document.getElementById(`answer-${index}`);
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  };

  const getQuestionTypeBadge = (answer: InterviewAnswer) => {
    const cat = answer.feedback?.rubric?.category;
    if (cat === 'behavioral') return 'STAR';
    if (cat === 'technical' || cat === 'conceptual') return 'TECH';
    if (cat === 'situational' || cat === 'problem_solving') return 'SIT';
    return 'EVAL';
  };

  return (
    <div id="answer-review-section" className="space-y-4">
      {/* Section Header */}
      <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-2 border-b border-[#DCE3ED] dark:border-[#243247] pb-3">
        <div>
          <h2 className="text-lg font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight">
            Question-by-Question Coaching
          </h2>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
            Full transcripts, weighted rubric breakdowns, STAR &amp; technical framework analyses, and question-specific practice goals.
          </p>
        </div>

        {/* Workspace Mode & Expand / Collapse All Controls */}
        <div className="flex flex-wrap items-center gap-2 text-xs self-end sm:self-auto">
          <button
            type="button"
            onClick={() => setViewMode(viewMode === 'focused' ? 'all' : 'focused')}
            className="rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 px-2.5 py-1 text-[#172033] dark:text-[#E6F0FF] hover:bg-[#DCE8FA] dark:hover:bg-[#1C293B]/75 font-semibold transition-colors cursor-pointer"
          >
            {viewMode === 'focused' ? 'Show All Questions' : 'Focused Workspace'}
          </button>
          <span className="text-[#CBD5E1] dark:text-[#263B57]">·</span>
          <button
            onClick={handleExpandAll}
            className="text-[#64748B] dark:text-[#8FA1BA] hover:text-[#2563EB] dark:hover:text-[#60A5FA] font-medium transition-colors cursor-pointer"
          >
            Expand all answers
          </button>
          <span className="text-[#CBD5E1] dark:text-[#263B57]">·</span>
          <button
            onClick={handleCollapseAll}
            className="text-[#64748B] dark:text-[#8FA1BA] hover:text-[#2563EB] dark:hover:text-[#60A5FA] font-medium transition-colors cursor-pointer"
          >
            Collapse all
          </button>
        </div>
      </div>

      {/* Horizontal Question Navigator */}
      <div className="bg-white dark:bg-[#101722]/85 backdrop-blur-md rounded-xl border border-[#DCE3ED] dark:border-[#243247] p-3 sm:p-4 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
          <span className="text-[11px] font-bold uppercase tracking-wider text-[#172033] dark:text-[#E6F0FF]">
            Question Navigator ({answers.length} Questions)
          </span>
          <div className="flex items-center gap-3 text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
            <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-[#3B82F6] dark:bg-[#60A5FA]" /> Strong (≥70%)</span>
            <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-amber-500" /> Developing</span>
            <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-rose-500" /> Needs Focus</span>
          </div>
        </div>

        <div className="flex items-stretch gap-2 overflow-x-auto pb-1">
          {answers.map((ans, idx) => {
            const isSelected = viewMode === 'focused' ? selectedIndex === idx : Boolean(expandedIndices[idx]);
            const scorePct = ans.score !== null ? Math.round(ans.score * 20) : null;
            const typeBadge = getQuestionTypeBadge(ans);

            const statusDot =
              scorePct === null
                ? 'bg-slate-400'
                : scorePct >= 70
                ? 'bg-[#3B82F6] dark:bg-[#60A5FA]'
                : scorePct >= 50
                ? 'bg-amber-500'
                : 'bg-rose-500';

            const scoreColor =
              scorePct === null
                ? 'bg-[#EDF2F8] dark:bg-[#172233]/75 text-[#64748B] dark:text-[#8FA1BA] border-[#DCE3ED] dark:border-[#243247]'
                : scorePct >= 70
                ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border-[#BFDBFE] dark:border-[#243247]'
                : scorePct >= 50
                ? 'bg-amber-50 dark:bg-amber-950/40 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-800/60'
                : 'bg-rose-50 dark:bg-rose-950/40 text-rose-700 dark:text-rose-300 border-rose-200 dark:border-rose-800/60';

            return (
              <button
                key={idx}
                type="button"
                onClick={() => handleJumpToQuestion(idx)}
                className={`flex flex-col gap-1 rounded-xl px-3 py-2 text-xs border transition-colors cursor-pointer shrink-0 min-w-[104px] text-left ${
                  isSelected
                    ? 'border-[#2563EB] dark:border-[#60A5FA] bg-[#DCE8FA]/80 dark:bg-[#1746A2]/20 text-[#172033] dark:text-[#E6F0FF] ring-1 ring-[#2563EB]/20 dark:ring-[#60A5FA]/20'
                    : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 text-[#334155] dark:text-[#A6B4C8] hover:border-[#BFDBFE] dark:hover:border-[#263B57]'
                }`}
                title={`Question ${idx + 1}: ${ans.question_text}`}
              >
                <div className="flex items-center justify-between gap-2 w-full">
                  <span className="font-mono font-bold inline-flex items-center gap-1.5">
                    <span className={`h-2 w-2 rounded-full ${statusDot}`} />
                    Q{idx + 1}
                  </span>
                  <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded border font-semibold ${scoreColor}`}>
                    {ans.score !== null ? ans.score.toFixed(1) : '--'}
                  </span>
                </div>
                <span className="text-[10px] uppercase tracking-wider text-[#64748B] dark:text-[#8FA1BA] font-semibold">
                  {typeBadge}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Filter Tabs */}
      <div className="flex items-center gap-2 overflow-x-auto pb-2 border-b border-[#DCE3ED] dark:border-[#243247]">
        <button
          onClick={() => setFilter('all')}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
            filter === 'all'
              ? 'bg-[#3B82F6] dark:bg-[#3B82F6] text-white'
              : 'text-[#64748B] dark:text-[#8FA1BA] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75'
          }`}
        >
          <ListFilter className="h-3.5 w-3.5" />
          <span>All Questions</span>
          <span
            className={`rounded px-1.5 py-0.2 text-[10px] font-semibold ${
              filter === 'all' ? 'bg-white/20 text-white' : 'bg-[#EEF3FA] dark:bg-[#1746A2]/20 text-[#334155] dark:text-[#A6B4C8]'
            }`}
          >
            {allCount}
          </span>
        </button>

        <button
          onClick={() => setFilter('needs_review')}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
            filter === 'needs_review'
              ? 'bg-amber-600 text-white'
              : 'text-[#64748B] dark:text-[#8FA1BA] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75'
          }`}
        >
          <AlertCircle className="h-3.5 w-3.5 text-amber-500" />
          <span>Needs Focus (&lt;70)</span>
          <span
            className={`rounded px-1.5 py-0.2 text-[10px] font-semibold ${
              filter === 'needs_review' ? 'bg-white/20 text-white' : 'bg-amber-100 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300'
            }`}
          >
            {needsReviewCount}
          </span>
        </button>

        <button
          onClick={() => setFilter('strong')}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
            filter === 'strong'
              ? 'bg-[#3B82F6] text-white'
              : 'text-[#64748B] dark:text-[#8FA1BA] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75'
          }`}
        >
          <CheckCircle2 className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
          <span>Strong Responses (≥70)</span>
          <span
            className={`rounded px-1.5 py-0.2 text-[10px] font-semibold ${
              filter === 'strong' ? 'bg-white/20 text-white' : 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
            }`}
          >
            {strongCount}
          </span>
        </button>
      </div>

      {/* Answers Workspace */}
      <div className="space-y-3.5">
        {viewMode === 'focused' ? (
          answers[selectedIndex] ? (
            <AnswerReviewItem
              key={answers[selectedIndex].id ?? selectedIndex}
              answer={answers[selectedIndex]}
              index={selectedIndex}
              interviewId={interviewId}
              isExpanded={true}
              onToggleExpand={() => toggleExpand(selectedIndex)}
              onSaveTranscript={onSaveTranscript}
              onRetryTranscription={onRetryTranscription}
              onReevaluateAnswer={onReevaluateAnswer}
              isSavingTranscript={isSavingTranscript}
              isRetryingTranscription={isRetryingTranscription}
              isReevaluating={isReevaluating}
              runningManualReview={runningManualReview}
            />
          ) : null
        ) : filteredAnswers.length > 0 ? (
          filteredAnswers.map(({ answer, originalIndex }) => (
            <AnswerReviewItem
              key={answer.id ?? originalIndex}
              answer={answer}
              index={originalIndex}
              interviewId={interviewId}
              isExpanded={Boolean(expandedIndices[originalIndex])}
              onToggleExpand={() => toggleExpand(originalIndex)}
              onSaveTranscript={onSaveTranscript}
              onRetryTranscription={onRetryTranscription}
              onReevaluateAnswer={onReevaluateAnswer}
              isSavingTranscript={isSavingTranscript}
              isRetryingTranscription={isRetryingTranscription}
              isReevaluating={isReevaluating}
              runningManualReview={runningManualReview}
            />
          ))
        ) : (
          <div className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white/85 dark:bg-[#101722]/85 backdrop-blur-md p-8 text-center text-xs text-[#64748B] dark:text-[#8FA1BA]">
            No answers matched the selected filter.
          </div>
        )}
      </div>
    </div>
  );
};
