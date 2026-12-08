import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ChevronRight,
  Printer,
  Share2,
  Check,
  PlayCircle,
  Sun,
  Moon,
} from 'lucide-react';
import { useTheme } from '../../context/ThemeContext';

interface ResultsTopNavProps {
  interviewId?: number | string;
  targetRole?: string | null;
  onPrint?: () => void;
}

export const ResultsTopNav: React.FC<ResultsTopNavProps> = ({
  interviewId,
  targetRole,
  onPrint,
}) => {
  const { isDark, toggleTheme } = useTheme();
  const [copied, setCopied] = useState(false);

  const handlePrint = () => {
    if (onPrint) {
      onPrint();
    } else {
      window.print();
    }
  };

  const handleShare = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback
    }
  };

  return (
    <header className="sticky top-0 z-30 flex h-16 w-full items-center justify-between border-b border-[#DCE3ED] dark:border-[#243247] bg-white/95 dark:bg-[#05070C]/85 backdrop-blur-md px-4 sm:px-6 lg:px-8 print:hidden shadow-xs">
      <div className="flex items-center gap-3 min-w-0">
        <nav aria-label="Breadcrumb" className="flex items-center gap-1.5 text-xs text-[#64748B] dark:text-[#8FA1BA] min-w-0">
          <Link to="/dashboard" className="hover:text-[#2563EB] dark:hover:text-[#60A5FA] transition-colors hidden sm:inline">
            Dashboard
          </Link>
          <ChevronRight className="h-3 w-3 text-[#94A3B8] hidden sm:inline" />
          <Link to="/history" className="hover:text-[#2563EB] dark:hover:text-[#60A5FA] transition-colors">
            History
          </Link>
          <ChevronRight className="h-3 w-3 text-[#94A3B8]" />
          <span className="font-semibold text-[#172033] dark:text-[#E6F0FF] truncate">
            Coaching Report #{interviewId || '--'}
          </span>
        </nav>

        {targetRole && (
          <span className="hidden lg:inline-flex items-center rounded-full border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-2.5 py-0.5 text-xs font-medium text-[#172033] dark:text-[#E6F0FF] truncate max-w-xs">
            {targetRole}
          </span>
        )}
      </div>

      <div className="flex items-center gap-2 sm:gap-3 shrink-0">
        <button
          type="button"
          onClick={toggleTheme}
          aria-label={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          title={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 px-2.5 py-1.5 text-xs font-medium text-[#172033] dark:text-[#E6F0FF] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 transition-colors cursor-pointer"
        >
          {isDark ? <Sun className="h-3.5 w-3.5 text-[#60A5FA]" /> : <Moon className="h-3.5 w-3.5 text-[#64748B] dark:text-[#8FA1BA]" />}
          <span className="hidden md:inline">{isDark ? 'Light' : 'Dark'}</span>
        </button>

        <button
          type="button"
          onClick={handleShare}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md px-3 py-1.5 text-xs font-medium text-[#172033] dark:text-[#E6F0FF] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 transition-colors cursor-pointer"
          title="Copy report link"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
              <span className="text-[#2563EB] dark:text-[#7DB2FF] font-semibold">Copied</span>
            </>
          ) : (
            <>
              <Share2 className="h-3.5 w-3.5 text-[#64748B] dark:text-[#8FA1BA]" />
              <span className="hidden sm:inline">Share</span>
            </>
          )}
        </button>

        <button
          type="button"
          onClick={handlePrint}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md px-3 py-1.5 text-xs font-medium text-[#172033] dark:text-[#E6F0FF] hover:bg-[#EDF2F8] dark:hover:bg-[#1C293B]/75 transition-colors cursor-pointer"
          title="Print or export as PDF"
        >
          <Printer className="h-3.5 w-3.5 text-[#64748B] dark:text-[#8FA1BA]" />
          <span className="hidden sm:inline">Print</span>
        </button>

        <Link
          to="/practice"
          className="inline-flex items-center gap-1.5 rounded-lg bg-[#3B82F6] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1D4ED8] transition-colors"
        >
          <PlayCircle className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">New Practice</span>
        </Link>
      </div>
    </header>
  );
};
