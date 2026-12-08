import React from 'react';
import { LoaderOne } from '../ui/loader-one';

export const ResultsSkeleton: React.FC = () => {
  return (
    <div className="min-h-screen bg-[#EDF2F8] dark:bg-[#05070C] flex flex-col items-center justify-center px-4" aria-label="Loading interview results" aria-busy="true">
      <div className="rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/90 dark:bg-[#101722]/85 backdrop-blur-md p-8 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] max-w-sm w-full">
        <LoaderOne
          size="lg"
          label="Loading interview results"
          sublabel="Preparing your coaching breakdown and transcript analysis..."
        />
      </div>
    </div>
  );
};
