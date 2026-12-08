import React from 'react';
import { Link } from 'react-router-dom';
import { AlertCircle, ArrowLeft, RefreshCw } from 'lucide-react';

interface ResultsErrorStateProps {
  error: string;
  onRetry?: () => void;
}

export const ResultsErrorState: React.FC<ResultsErrorStateProps> = ({
  error,
  onRetry,
}) => {
  return (
    <div className="min-h-screen bg-[#EDF2F8] dark:bg-[#05070C] flex items-center justify-center p-6">
      <div className="w-full max-w-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/85 backdrop-blur-md p-8 text-center shadow-sm dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-rose-100 dark:bg-rose-950/50 text-rose-600 dark:text-rose-400 mb-4">
          <AlertCircle className="h-6 w-6" />
        </div>

        <h2 className="text-lg font-bold text-[#172033] dark:text-[#E6F0FF]">
          Interview Feedback Unavailable
        </h2>

        <p className="mt-2 text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
          {error || 'We were unable to load the evaluation report for this interview session.'}
        </p>

        <div className="mt-6 flex flex-col sm:flex-row items-center justify-center gap-3">
          {onRetry && (
            <button
              onClick={onRetry}
              className="inline-flex w-full sm:w-auto items-center justify-center gap-2 rounded-lg bg-[#3B82F6] hover:bg-[#3B82F6] px-4 py-2 text-xs font-semibold text-white shadow-xs transition-colors"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Try Again</span>
            </button>
          )}

          <Link
            to="/dashboard"
            className="inline-flex w-full sm:w-auto items-center justify-center gap-2 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#172233]/75 px-4 py-2 text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 transition-colors"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Return to Dashboard</span>
          </Link>
        </div>
      </div>
    </div>
  );
};
