import React from 'react';
import {
  RotateCcw,
  Loader2,
  CheckCircle2,
  AlertCircle,
  X,
  Sparkles,
} from 'lucide-react';
import { GlowingEffect } from '../ui/glowing-effect';

interface GeminiReviewBannerProps {
  reviewStatus: 'not_requested' | 'processing' | 'completed' | 'partial' | 'failed';
  isRunning: boolean;
  onRunReview: () => void;
  allEvaluatedAnswersAiScored: boolean;
  message: {
    type: 'success' | 'warning' | 'error' | 'info';
    text: string;
  } | null;
  onDismissMessage: () => void;
}

export const GeminiReviewBanner: React.FC<GeminiReviewBannerProps> = ({
  reviewStatus,
  isRunning,
  onRunReview,
  allEvaluatedAnswersAiScored,
  message,
  onDismissMessage,
}) => {
  const isCompleted = reviewStatus === 'completed' || allEvaluatedAnswersAiScored;
  const isProcessing = isRunning || reviewStatus === 'processing';

  return (
    <div className="space-y-3">
      <div className="relative rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-5 sm:p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2.5">
              <h3 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                Optional Detailed AI Review
              </h3>
              <span
                className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold border ${
                  isCompleted
                    ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border-[#BFDBFE] dark:border-[#243247]'
                    : isProcessing
                    ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] border-[#BFDBFE] dark:border-[#243247]'
                    : reviewStatus === 'partial'
                    ? 'bg-amber-50 dark:bg-amber-950/45 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-500/30'
                    : reviewStatus === 'failed'
                    ? 'bg-red-50 dark:bg-red-950/40 text-red-700 dark:text-red-300 border-red-200 dark:border-red-500/35'
                    : 'bg-[#EDF2F8] dark:bg-[#172233]/75 text-[#64748B] dark:text-[#8FA1BA] border-[#DCE3ED] dark:border-[#243247]'
                }`}
              >
                {isProcessing
                  ? 'Review Running…'
                  : isCompleted
                  ? 'AI Verified'
                  : reviewStatus === 'partial'
                  ? 'Partially Verified'
                  : reviewStatus === 'failed'
                  ? 'Review Unavailable'
                  : 'Not Requested'}
              </span>
            </div>

            <p className="text-xs sm:text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed max-w-2xl">
              {isCompleted
                ? 'Your answers have received detailed Gemini semantic verification, technical accuracy review, and individualized coaching notes.'
                : 'Your instant rubric coaching report is ready. You can optionally request a deeper Gemini AI review to verify technical claims and receive expanded answer coaching.'}
            </p>
          </div>

          <button
            id="run-gemini-review-btn"
            type="button"
            disabled={isProcessing}
            onClick={onRunReview}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#172B4D] px-4 py-2.5 text-xs sm:text-sm font-semibold text-white shadow-xs hover:bg-[#172B4D] disabled:opacity-50 disabled:cursor-not-allowed transition-colors shrink-0 cursor-pointer"
          >
            {isProcessing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin text-white" />
                <span>Running AI Review…</span>
              </>
            ) : isCompleted ? (
              <>
                <RotateCcw className="h-4 w-4 text-white" />
                <span>Re-run AI Review</span>
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4 text-white" />
                <span>Request Detailed AI Review</span>
              </>
            )}
          </button>
        </div>
      </div>

      {message && (
        <div
          className={`flex items-start justify-between rounded-xl border p-3.5 text-xs sm:text-sm leading-relaxed ${
            message.type === 'success'
              ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 border-[#BFDBFE] dark:border-[#243247] text-[#2563EB] dark:text-[#7DB2FF]'
              : message.type === 'warning'
              ? 'bg-amber-50 dark:bg-amber-950/45 border-amber-200 dark:border-amber-500/30 text-amber-900 dark:text-amber-200'
              : message.type === 'error'
              ? 'bg-red-50 dark:bg-red-950/40 border-red-200 dark:border-red-500/35 text-red-700 dark:text-red-300'
              : 'bg-[#EDF2F8] dark:bg-[#172233]/75 border-[#DCE3ED] dark:border-[#243247] text-[#172033] dark:text-[#E6F0FF]'
          }`}
          role="alert"
        >
          <div className="flex items-start gap-2">
            {message.type === 'success' ? (
              <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5" />
            ) : (
              <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
            )}
            <span>{message.text}</span>
          </div>
          <button
            type="button"
            onClick={onDismissMessage}
            className="text-current opacity-60 hover:opacity-100 p-0.5 cursor-pointer"
            aria-label="Dismiss notification"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}
    </div>
  );
};
